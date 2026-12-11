# crochetgen

Accurate, verifiable crochet pattern generation: images to 2D charts (graphgan,
C2C, tapestry, filet) and 3D models to amigurumi. Windows first; macOS on Apple
Silicon is tested in CI from day one.

The project favours correct patterns over fast ones. Every pattern is turned into
a **stitch graph** (one node per physical stitch) and checked before it is
written out. Later milestones add a simulator that rebuilds the shape from the
pattern and scores it against the input.

Plan and research: see the project plan document.

## Status: milestone 1 (foundation)

- Pattern model with rows, rounds, repeats and colour changes
- Stitch graph: which stitch each stitch is worked into
- Checker: stitch counts per row, stated counts, impossible stitches, and a
  warning when increases stack in the same place (which makes corners)
- Text writer and parser in US or UK terms; random patterns round-trip exactly
- Round planner: spreads increases/decreases evenly and staggers them per round

## Status: milestone 2 (image to graphgan and C2C)

- Grid sized from your gauge, so the finished piece keeps the picture's proportions even
  though stitches are not square
- Each cell takes the picture's true average colour (averaged in linear light)
- Colours chosen in OKLab (a colour space matched to the eye), with mixed edge cells
  down-weighted so no yarn is wasted on in-between blend colours
- Or pick the best N colours from your own yarn list (`examples/yarns.txt`)
- Cleanup: lone stitches and short runs merged into the closest neighbouring colour
- Graphgan: row-by-row written pattern with colour changes, right- or left-handed
- C2C: diagonal rows with tile counts, increase/decrease at each edge, any start corner
- Outputs `pattern.txt`, `chart.png` and `chart.svg` (cells at real stitch proportions,
  row numbers on the side each row starts), and `report.txt` with size in cm, stitches
  per colour, colour changes, an accuracy score (delta E) and the pattern check

```
crochetgen chart examples/scene.png --width-cm 60 --colors 6 --gauge 16x18 --out out/
crochetgen chart examples/scene.png --technique c2c --stitches 40 --yarns examples/yarns.txt --colors 5 --out out_c2c/
```

Measure your own gauge on a swatch (stitches x rows in 10 cm) and pass it with `--gauge`;
the defaults (16x18 for sc, 5x5 tiles for C2C) are only starting points.

## Install and run

```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux
pip install -e ".[dev]"

crochetgen rounds 6,12,18,24,30,30,30,30,24,18,12,6 --name Ball
crochetgen check examples/sphere_by_hand.txt
crochetgen format examples/ball.txt --terms UK
python -m pytest
```

## Pattern text format

```
Pattern: Ball
Terms: US                     # or UK (US sc = UK dc, US dc = UK tr, ...)
Colors: A = white, B = red    # optional

R1: sc 6 in magic ring (6)    # 6 single crochet into an adjustable ring
R2: inc x6 (12)               # inc = 2 sc in one stitch
R3: (sc, inc) x6 (18)         # bracket repeated 6 times
R4-6: sc 18 (18)              # rounds 4 to 6 are identical
R7: (sc, dec) x6 (12)         # dec = sc two stitches together

Foundation: ch 10 (plus 1 ch to turn)    # flat work
Row 1: [A] sc 4, [B] sc 2, [A] sc 4, ch 1, turn (10)
```

`[A]` switches to yarn A. The number in brackets is the stitch count after the row.

## Layout

| Module | Purpose |
| --- | --- |
| `stitches.py` | Stitch kinds, how many stitches each uses and makes, US/UK names |
| `pattern.py` | Pattern representation (rows, repeats, colours) |
| `graph.py` | Stitch graph built from a pattern |
| `checker.py` | Errors and warnings for a pattern |
| `compress.py` | Finds the shortest `(sc 2, inc) x6` style writing of a row |
| `rounds.py` | Plans rounds from stitch counts |
| `text.py` | Writer and parser |
| `color.py` | OKLab colour maths, delta E, k-means |
| `chart2d.py` | Picture to colour chart: sizing, colour choice, cleanup, accuracy |
| `patterns2d.py` | Graphgan and C2C instructions from a chart |
| `render.py` | Chart PNG and SVG |
| `make2d.py` | Picture to all output files in one call |
| `cli.py` | `crochetgen` command |
