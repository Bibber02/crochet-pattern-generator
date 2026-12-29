"""The MCP server: an LLM opens a model, the generator makes the pattern on a background thread,
then the LLM reads, looks, edits and saves through the tools."""
import asyncio
import json

import pytest

pytest.importorskip("mcp")
trimesh = pytest.importorskip("trimesh")

from mcp import Client  # noqa: E402

from crochetgen import mcp_server  # noqa: E402

TOOLS = {"prepare_model", "make_pattern", "open_model", "wait_for_pattern", "stop_generating", "overview", "review",
         "show_rounds", "show_pattern", "history", "look", "edit_piece", "remake_piece", "undo", "use_version", "save",
         "check_pattern", "make_chart", "review_chart", "look_chart", "recolor_chart", "undo_chart", "use_chart",
         "save_chart"}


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
    assert none.is_error and "prepare_model" in _text(none)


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


async def _until_done(c, r):
    for _ in range(20):
        if "Done" in _text(r) or r.is_error:
            return r
        r = await c.call_tool("wait_for_pattern", {"seconds": 30})
    return r


def test_prepare_look_then_make_review_and_remake(egg, monkeypatch):
    monkeypatch.setattr(mcp_server, "STATE", mcp_server._State())

    async def go():
        async with Client(mcp_server.server) as c:
            out = {"early": await c.call_tool("make_pattern", {})}
            r = await c.call_tool("prepare_model", {"model_path": str(egg), "length_cm": 5, "prepare": "none"})
            out["prep"] = await _until_done(c, r)
            r = await c.call_tool("make_pattern", {"effort": "quick", "wait_seconds": 5})
            out["made"] = await _until_done(c, r)
            out["review"] = _text(await c.call_tool("review", {}))
            r = await c.call_tool("remake_piece", {"piece": "a", "effort": "quick", "method": "geodesic"})
            out["remade"] = await _until_done(c, r)
            out["history"] = _text(await c.call_tool("history", {"piece": "A"}))
            return out

    out = _run(go())
    assert out["early"].is_error and "prepare_model" in _text(out["early"])
    assert "A " in _text(out["prep"]) and "make_pattern" in _text(out["prep"]) and len(_images(out["prep"])) == 1
    assert "Done" in _text(out["made"]) and "A body" in _text(out["made"])
    assert "To look at next" in out["review"] and "save" in out["review"]
    assert not out["remade"].is_error and "made again by the generator" in _text(out["remade"])
    assert len(_images(out["remade"])) == 1 and "v2" in out["history"]


def test_chart_from_a_picture(tmp_path, monkeypatch):
    from PIL import Image, ImageDraw

    monkeypatch.setattr(mcp_server, "STATE", mcp_server._State())
    im = Image.new("RGB", (400, 400), (170, 215, 235))
    d = ImageDraw.Draw(im)
    d.ellipse((60, 60, 340, 340), fill=(240, 150, 60), outline=(30, 30, 30), width=8)
    d.ellipse((130, 150, 180, 210), fill=(30, 30, 30))
    d.ellipse((145, 160, 160, 175), fill=(255, 255, 255))  # a highlight too small to keep
    im.save(tmp_path / "face.png")

    async def go():
        async with Client(mcp_server.server) as c:
            out = {"none": await c.call_tool("review_chart", {})}
            out["one"] = await c.call_tool("make_chart", {"image_path": str(tmp_path / "face.png"), "stitches_wide": 40})
            out["two"] = await c.call_tool("make_chart", {"image_path": str(tmp_path / "face.png"), "stitches_wide": 60,
                                                          "colors": 4})
            out["review"] = _text(await c.call_tool("review_chart", {}))
            out["look"] = await c.call_tool("look_chart", {"rows": [30, 45], "stitches": [30, 50]})
            out["paint"] = await c.call_tool("recolor_chart", {"changes": [
                {"yarn": "#ffffff", "cells": [[38, 40], [38, 41]]}]})
            out["bad"] = await c.call_tool("recolor_chart", {"changes": [{"yarn": "Q", "cells": [[1, 1]]}]})
            out["undo"] = _text(await c.call_tool("undo_chart", {}))
            out["use"] = _text(await c.call_tool("use_chart", {"attempt": 1}))
            out["save"] = _text(await c.call_tool("save_chart", {"folder": str(tmp_path / "chart")}))
            out["prompts"] = [p.name for p in (await c.list_prompts()).prompts]
            out["prompt"] = await c.get_prompt("chart_from_picture", {"image_path": "/x/face.png"})
            return out

    out = _run(go())
    assert out["none"].is_error and "no chart yet" in _text(out["none"])
    assert "Attempt 1 of 1" in _text(out["one"]) and len(_images(out["one"])) == 1
    assert "All attempts" in _text(out["two"]) and "<- in use" in _text(out["two"])
    assert "To look at next" in out["review"]
    assert len(_images(out["look"])) == 1
    assert not out["paint"].is_error and "+2 stitches recoloured" in _text(out["paint"]) and _images(out["paint"])
    assert out["bad"].is_error and "no yarn" in _text(out["bad"])
    assert "Undone" in out["undo"] and "Attempt 1 of 2" in out["use"]
    assert (tmp_path / "chart" / "pattern.pdf").exists() and "Every row adds up" in out["save"]
    assert {"amigurumi_from_model", "chart_from_picture"} <= set(out["prompts"])
    assert "/x/face.png" in out["prompt"].messages[0].content.text
