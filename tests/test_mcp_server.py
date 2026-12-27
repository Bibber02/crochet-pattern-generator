"""The MCP server: an LLM opens a model, the generator makes the pattern on a background thread,
then the LLM reads, looks, edits and saves through the tools."""
import asyncio
import json

import pytest

pytest.importorskip("mcp")
trimesh = pytest.importorskip("trimesh")

from mcp import Client  # noqa: E402

from crochetgen import mcp_server  # noqa: E402

TOOLS = {"open_model", "wait_for_pattern", "stop_generating", "overview", "show_rounds", "show_pattern", "history",
         "look", "edit_piece", "undo", "use_version", "save", "check_pattern"}


def _run(coro):
    return asyncio.run(coro)


def _text(result) -> str:
    return "\n".join(c.text for c in result.content if c.type == "text")


def _images(result) -> list:
    return [c for c in result.content if c.type == "image"]


@pytest.fixture(scope="module")
def egg(tmp_path_factory):
    m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    m.vertices[:, 2] *= 1.4
    p = tmp_path_factory.mktemp("mcp") / "egg.stl"
    m.export(p)
    return p


def test_tools_are_listed_with_their_documentation():
    async def go():
        async with Client(mcp_server.server) as c:
            return (await c.list_tools()).tools

    tools = {t.name: t for t in _run(go())}
    assert TOOLS <= set(tools)
    edit = json.dumps(tools["edit_piece"].input_schema)
    for op in ("replace", "insert", "delete", "count", "note", "stuffing", "mark", "unmark", "sew_at"):
        assert op in edit
    assert '"copy"' in edit  # the field is called copy, as the docs say
    assert all(t.description for t in tools.values())
    assert "judgement" in mcp_server.INSTRUCTIONS


def test_check_pattern_and_errors_before_a_model_is_open(monkeypatch):
    monkeypatch.setattr(mcp_server, "STATE", mcp_server._State())

    async def go():
        async with Client(mcp_server.server) as c:
            ok = await c.call_tool("check_pattern", {"text": "R1: sc 6 in magic ring (6)\nR2: inc x6 (12)"})
            bad = await c.call_tool("check_pattern", {"text": "R1: sc 6 in magic ring (6)\nR2: (sc, inc) x5 (18)"})
            none = await c.call_tool("overview", {})
            return ok, bad, none

    ok, bad, none = _run(go())
    assert not ok.is_error and _text(ok).startswith("OK")
    assert "error" in _text(bad)
    assert none.is_error and "open_model" in _text(none)


def test_make_look_edit_and_save(egg, tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_server, "STATE", mcp_server._State())

    async def go():
        async with Client(mcp_server.server) as c:
            r = await c.call_tool("open_model", {"model_path": str(tmp_path / "nothing.stl"), "length_cm": 5})
            assert r.is_error and "no model file" in _text(r)
            r = await c.call_tool("open_model", {"model_path": str(egg), "length_cm": 5, "effort": "quick",
                                                 "prepare": "none", "wait_seconds": 0})
            assert "still working" in _text(r)
            again = await c.call_tool("open_model", {"model_path": str(egg), "length_cm": 5})
            assert again.is_error and "already working" in _text(again)
            for _ in range(20):
                r = await c.call_tool("wait_for_pattern", {"seconds": 30})
                if "Done" in _text(r):
                    break
            out = {"done": _text(r)}
            out["rounds"] = _text(await c.call_tool("show_rounds", {"piece": "a"}))
            out["look"] = await c.call_tool("look", {"what": "piece", "piece": "A", "size": "small"})
            out["bad"] = await c.call_tool("edit_piece", {"piece": "A", "changes": [
                {"op": "replace", "round": 3, "text": "R3: (sc, inc) x9 (27)"}]})
            out["edit"] = await c.call_tool("edit_piece", {"piece": "A", "why": "a bump", "changes": [
                {"op": "count", "round": 6, "add": 2, "where": "1-6"},
                {"op": "mark", "label": "nose", "round": 7, "stitch": 3}]})
            out["history"] = _text(await c.call_tool("history", {"piece": "A"}))
            out["undo"] = _text(await c.call_tool("undo", {"piece": "A"}))
            out["redo"] = _text(await c.call_tool("use_version", {"piece": "A", "version": 2}))
            out["pattern"] = _text(await c.call_tool("show_pattern", {}))
            out["save"] = _text(await c.call_tool("save", {"folder": str(tmp_path / "out")}))
            return out

    out = _run(go())
    assert "Done" in out["done"] and "A body" in out["done"]
    assert "R" in out["rounds"] and "faces" in out["rounds"]
    assert len(_images(out["look"])) == 1 and _images(out["look"])[0].mime_type == "image/png"
    assert out["bad"].is_error and "nothing was changed" in _text(out["bad"])
    assert not out["edit"].is_error and "score" in _text(out["edit"]) and len(_images(out["edit"])) == 1
    assert "a bump" in out["history"] and "v2" in out["history"]
    assert "version 1" in out["undo"] and "version 2" in out["redo"]
    assert "nose" in out["pattern"]
    assert "session.json" in out["save"] and (tmp_path / "out" / "pattern.pdf").exists()


def test_stop_keeps_the_closest_so_far(egg, monkeypatch):
    monkeypatch.setattr(mcp_server, "STATE", mcp_server._State())

    async def go():
        async with Client(mcp_server.server) as c:
            # stopped right away: a fast computer makes a whole egg in three seconds
            await c.call_tool("open_model", {"model_path": str(egg), "length_cm": 5, "effort": "thorough",
                                             "prepare": "none", "wait_seconds": 0})
            r = await c.call_tool("stop_generating", {})
            for _ in range(10):
                if "Done" in _text(r):
                    break
                r = await c.call_tool("wait_for_pattern", {"seconds": 30})
            return _text(r), _text(await c.call_tool("overview", {}))

    done, over = _run(go())
    assert "Done" in done and "stopped early" in over
