"""The guide as one page to follow along: a round at a time, with the piece growing next to it.

The file holds everything it needs (pictures too), so it can be copied to a phone or tablet and
opened there without the internet. The browser remembers how far you were.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .color import to_hex
from .guide import Guide, Round, Shot, Unit, _one, sentence

TEMPLATE = Path(__file__).parent / "data" / "follow.html"


def _png(im: Image.Image, colors: int = 0) -> str:
    if colors:
        im = im.convert("RGB").quantize(colors)
    b = io.BytesIO()
    im.save(b, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def _shot(s: Shot | None) -> dict | None:
    if s is None:
        return None
    lv = np.clip(s.level, 0, 65535)
    level = np.dstack([lv & 255, lv >> 8, np.zeros_like(lv)]).astype(np.uint8)
    h, w = s.level.shape
    c = 0 if s.pixelated else 96
    return dict(w=w, h=h, pix=s.pixelated, full=_png(Image.fromarray(s.full), c),
                ghost=_png(Image.fromarray(s.ghost), 0 if s.pixelated else 32), level=_png(Image.fromarray(level)))


def _atoms(g: Guide, r: Round, flat: bool) -> list[dict]:
    """What to tap, in working order: runs of stitches (in tens at most) and things to do between."""
    out: list[dict] = []
    for p in r.parts:
        if p.say:
            out.append(dict(say=p.say[1]))
            continue
        change = p.change
        for key, n in p.runs:
            for k in [10] * (n // 10) + ([n % 10] if n % 10 else []):
                name = "" if key in ("sc", "tile") else key if key in ("inc", "dec") else g.stitch(key)
                out.append(dict(s=key, n=k, c=p.color, change=change, long=g.long([Unit(key, k)])[0], label=name if key in ("inc", "dec") else f"{k} {name}".strip()))
                change = False
    return out


def follow_data(g: Guide) -> dict:
    sections = []
    for s in g.sections:
        sections.append(dict(one=_one(s.title, s.make), make=s.make, word=s.word, unit=s.unit,
                             start=sentence(s.start[1]) if s.start else "", shot=_shot(s.shot),
                             rounds=[dict(n=r.number, count=r.count, ring=r.ring, way=r.way, notes=r.notes + r.marks,
                                          atoms=_atoms(g, r, s.flat)) for r in s.rounds]))
    data = dict(name=g.name, colors={L: [n, to_hex(c)] for L, (n, c) in g.colors.items()}, sections=sections,
                sewing=[dict(title=j.title, say=j.say, pins=j.pins,
                             picture=_png(j.picture, 96) if j.picture is not None else "") for j in g.sewing],
                details=[sentence(d) for d in g.details])
    rounds = json.dumps([[r["atoms"] for r in s["rounds"]] for s in sections])
    data["id"] = hashlib.sha256((g.name + rounds).encode()).hexdigest()[:12]
    return data


def write_follow(path, g: Guide) -> None:
    data = json.dumps(follow_data(g), ensure_ascii=False).replace("<", "\\u003c")
    Path(path).write_text(TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/", data), encoding="utf-8")
