# Crochet Pattern Maker

Accurate, verifiable crochet pattern generation: images to 2D charts (graphgan,
C2C, tapestry, filet) and 3D models to amigurumi. Windows first; macOS on Apple
Silicon is tested in CI from day one.

The project favours correct patterns over fast ones. Every pattern is turned into
a **stitch graph** (one node per physical stitch) and checked before it is
written out. For 3D pieces a simulator rebuilds the stuffed shape from the pattern and
scores it against the input.

Plan and research: see the project plan document.

**Just want to use it?** Install the app (Windows installer or Mac disk image, see
[Getting the app](#getting-the-app)) and read [docs/how-to-use.md](docs/how-to-use.md).
No command line needed.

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
- Colours are averaged in linear light, so edges don't come out too dark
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

## Status: milestone 3 (all 2D techniques)

| Technique | `--technique` | One chart square is |
| --- | --- | --- |
| Graphgan (sc rows) | `graphgan` | one single crochet |
| Corner to corner | `c2c` | one tile (3 dc around a ch-3 space), worked diagonally |
| Tapestry, flat | `tapestry` | one sc, unused colours carried inside |
| Tapestry, in the round | `tapestry-round` | one sc in a tube worked in rounds |
| Filet | `filet` | one block (filled) or space (open) |

- Tapestry: at most 3 colours per row by default (`--max-colors-per-row`), the yarns to
  carry noted on every row, and `--lean` to cancel the sideways drift of rounds
- `--max-changes-per-row` caps colour changes in any row, recolouring the runs whose
  change is least visible
- Yarn in metres per colour from a swatch: `--swatch 400:1500` (400 stitches used 15 m),
  plus 10% spare (`--spare`); tapestry includes carried strands
- `pattern.pdf`: summary and overview, the chart split over A4 pages at a readable size
  (numbers match across pages), and the written instructions, which name the colour to use on
  every line. `--instructions` chooses their look: `book` (short crochet words, the default),
  `words` (whole sentences) or `map` (strips of coloured boxes)
- `follow-along.html`: the same pattern one row at a time, for a phone or computer
- C2C charts number every diagonal row at both ends

```
crochetgen chart examples/scene.png --technique tapestry-round --stitches 80 --colors 4 --swatch 400:1500 --out out_tube/
crochetgen chart examples/scene.png --technique filet --stitches 40 --out out_filet/
```

## Status: milestone 4 (amigurumi from shapes and 3D models)

Pieces worked in the round from a magic ring (balls, eggs, cones, vases, bodies
and heads of toys): anything that is round in cross-section.

- Input: a built-in shape (`sphere`, `ellipsoid`, `egg`, `cone`, `cylinder`), an
  outline file (`radius_cm, height_cm` per line), or a mesh (STL, OBJ, PLY, GLB...)
  whose round axis is found automatically (or set with `--axis`)
- Rounds are spaced evenly along the outline, and each round's stitch count matches
  that height's circumference
- Counts are multiples of 6 (the familiar `(sc 3, inc) x6` rounds) unless that costs
  visible accuracy, in which case exact counts are used (`--counts auto|even|exact`)
- A simulator rebuilds the stuffed piece from the pattern: a spring per stitch, with
  stuffing modelled as pressure. The pattern is then corrected and re-simulated until the
  simulated shape stops getting closer to the target (`--iterations`, default 10)
- Outputs `pattern.txt`, `pattern.pdf`, `follow-along.html`, `report.txt` (size, fit, stuffing stretch),
  `profile.png` (target outline vs simulated), `preview.png` and `simulated.obj`
- Sharp edges (like a flat base) get a back-loop-only suggestion

```
crochetgen ami --shape egg --width-cm 6 --height-cm 8 --out egg/
crochetgen ami --shape sphere --width-cm 8 --counts even --out ball/
crochetgen ami --mesh vase.stl --height-cm 12 --gauge 18x20 --out vase/
crochetgen ami --profile outline.csv --start top --out piece/
```

Limits: very sharp corners and long straight sides come out rounder than the target
once stuffed, as they do in real amigurumi. The default gauge (18x20) and stuffing
settings are starting points to calibrate from measured test pieces.

## Status: milestone 5 (any closed 3D model)

`--mesh` now takes any closed model, not only round ones (the AmiGo approach):

- The model is cleaned (overlapping parts joined, holes closed: see "Open and broken
  models" below) and scaled: `--height-cm` is its
  longest dimension
- Rounds run along lines of equal distance over the surface from the start point (the
  magic ring), computed with the heat method
- Each round's stitch count is its length / stitch width. Increases and decreases go where
  the surface grows or shrinks, so a lopsided shape gets its shaping on the side that needs
  it; rounds that grow evenly keep the familiar `(sc 3, inc) x6` layout
- Spacing: one stitch height along the surface (`uniform`), or the straight distance a stitch
  spans, which spreads rounds where the surface bends sharply (`curvature`)
- Search, then pick the best (with `--method geodesic`; the default since v0.13 is
  [row by row](#3d-whole-parts-row-by-row-v013)): several start points (the ends of the model's axes), both
  spacings and both count styles are simulated and refined, and the closest result is kept.
  For a model that is round around one axis, the milestone 4 method is tried too
- Oval starts: a piece clearly wider than it is deep (an egg flatter front to back) is also
  tried from a foundation chain across its end, with round 1 worked along both sides of the
  chain (`R1: ch 9, sc in 2nd ch from hook, sc 6, 3 sc in last ch, along the other side:
  sc 6, 2 sc in last ch (18)`). A magic ring makes every round round; a chain keeps the base
  long. The report names the start that won. Stuffing still rounds out the middle of a
  flattened body, so the warning about flat shapes stays
- Straight arms and legs: a part that is sewn on is cut off square and worked in rounds square
  to it (the lines of a smooth field from its tip to its open edge), not in rings at equal
  distance from its tip, which cross a bent leg at a slant. Where it bends (an ankle), pairs of
  short rows are tried, and an increase and decrease pair in a round has to earn a clearly
  better fit, so a straight shin gets plain rounds instead of curving
- The simulated stuffed piece is compared with the model in 3D (surface distance, length,
  width) and the report gives a confidence level
- Warnings for hollows that stuffing will push out, and for flat shapes that round out; models
  that branch (arms, ears) are refused with a reason (separate pieces come in milestone 6)
- New outputs: `compare.png` (model next to the simulated piece, coloured by distance) and a
  simulated OBJ aligned to the model

```
python examples/make_models.py
crochetgen ami --mesh examples/models/bean.stl --height-cm 7 --out bean/
crochetgen ami --mesh model.obj --height-cm 10 --start 0,0,-5 --counts even --out piece/
```

`--start` takes `auto` (search), `top`, `bottom` (by the model file's z axis) or a point `x,y,z`
in the model's own coordinates. `--hand left` mirrors lopsided pieces for left-handed crochet.
`--method profile` forces the milestone 4 method, `--method geodesic` the search described here.

### Optimizer studies

The search uses start points spread over the whole model and, on separate processor cores
side by side, three different optimizers (a combined one with the correction rule, restarts
and CMA-ES; a search on the round counts directly; and a gradient-guided search that asks the
simulator which rounds need more or fewer stitches). The best result wins. On 8 benchmark
models this is within 5% of the best any method found on every model, and on average about
two to three times closer than the milestone 5 rule. Details and numbers:
[bench/README.md](bench/README.md).

After selecting the round counts, the generator also checks **where** to increase
and decrease. It estimates the effect of moving a shaping stitch from the diagonal
springs in the simulated fabric. It then tries those edits in the stuffed simulation.
An edit has to improve the fit to be kept. This can put an increase and a decrease
in the same round of a curved part, even where the count stays constant. See the
[placement study and benchmark](bench/shaping.md).

- `--effort quick|normal|thorough` controls how hard to search. The final placement
  search can try another 12, 56 or 120 simulations per pattern respectively.
- `--short-rows` enables an experimental search for pairs of turns on 3D meshes.
  The desktop setting is **Try short rows for bends**. Each pair adds two
  partial passes of single crochet on one side. The generator can also remove
  a nearby full round and checks the fit of the sewn toy. For a painted file,
  use `--colors 0` to work in one colour. See the [method and cat trial](bench/shortrows.md).
- `--stuffing light|regular|firm` enables the experimental yarn model. The
  desktop app offers the same choices under **Simulation**. Regular is a
  starting point. The simulator lets pressure fall as a piece expands and
  estimates how strongly the stitches stretch in each direction. With short
  rows and normal or thorough effort, it also rechecks shaping after assembly.
  See [mechanics and white cat measurements](bench/physics.md).
- `--jobs N`: processor cores to use (default: all, up to 8)
- `--stitches mixed`: rounds may mix sc with taller hdc and dc in runs of at least 3, where
  that brings the shape closer (default `sc`)
- `--calibration calibration.json`: use a fitted fabric model (see below)

### Calibration from test pieces

The simulator's fabric (how far stitches stretch under stuffing, how easily they bunch up,
shear, bending and row height) can be fitted to real pieces:

```
crochetgen calibrate --make-tests tests_out/          # 3 small test patterns, PDF, measurements.json
# crochet them, stuff them, fill in measurements.json (gauge swatch, length and width of each)
crochetgen calibrate --measurements tests_out/measurements.json --out calibration.json
crochetgen ami --mesh model.stl --height-cm 10 --calibration calibration.json --out piece/
```

For the yarn model, add `--yarn-model` to the **measurements** command.
That fit estimates an effective stuffing load and a correction to round height.
Using its calibration file selects the yarn model automatically. The regular
setting corresponds to how you stuffed the samples. A classic calibration
still uses the classic simulator.

## Status: milestone 6 (models in several pieces)

A model that branches (a teddy with arms, legs and ears; horns on a head) is now made the way a
crocheter would make it: each part that sticks out is its own piece, started with the magic
ring at its tip, and sewn on.

- Parts are found as tips that stick out, followed down along the surface to where they meet
  the rest: where the surface turns outward sharply (an armpit, the base of an ear) or at a
  neck, always before the rounds would split. The smallest part is cut off first, so an ear
  comes off before the head it sits on
- The stump a part leaves is smoothed into the body, and the part is made that much longer: a
  crocheter sews a leg onto a smooth body. Each piece gets its own pattern and simulation
- Matching parts (left and right arm) share one pattern. Front legs and back legs
  get separate patterns so their joints can bend differently.
- `finished.png` shows the finished toy next to the model: every piece simulated, stuffed and
  sewn on, with how far the whole toy is from the model
- Open parts are worked from the tip to the seam. The search accounts for how far
  each part needs to move to touch its parent. Keep a marker at the beginning of
  each round. The assembly instructions match up to four numbered edge stitches
  to stitches on the parent so that you can pin the piece at the intended angle.
- `assembly.png` shows the pieces on the model, one colour each; `pieces/` has each piece's
  pattern on its own (checkable with `crochetgen check`) and its comparison picture
- The planner aims for 70% to 125% of the measured circumference (within 20% for
  multiples of six). For a closed piece it reserves enough rounds for the decreases
  down to six stitches or fewer, even when the last distance lines are long ridges.
- Parts too thin to crochet in rounds (under 6 stitches around, like a thin nose) are left out
  with a note; models with a hole through them (a ring, a handle) are refused with a reason

```
python examples/make_models.py        # the teddy needs: pip install scikit-image
crochetgen ami --mesh examples/models/teddy.ply --height-cm 12 --name Teddy --out teddy/
```

`--pieces auto` (default) splits only models that need it, `--pieces split` always cuts off
parts that stick out, `--pieces one` keeps a single piece (and refuses a branching model).

### Colours from the model

A model file with colours (per vertex or per face, as in PLY, OBJ or GLB, or a texture picture,
as in GLB or OBJ with a material) gets a pattern with colour changes:

- Each stitch takes the model's colour where it sits on the model (for a texture, the exact
  point of the picture there)
- The colours become yarns: as few as match the model (up to 6), `--colors N`, or the closest
  of your own yarns with `--yarns yarns.txt` (lines like `Cream #f5ecd7`); all pieces share them
- Cleanup: no lone stitches of a colour inside a round, and rounds that only move from one band
  colour to the next are worked in one colour, so stripes change at the start of a round
- Start points in the middle of each colour region are tried, and each start point is judged on
  shape plus colour changes per round: a striped ball starts at a pole, not on its side
- The report lists stitches per yarn and how closely the yarns match the model's colours;
  `colors.png` shows the simulated piece in yarn colours. `--colors 0` ignores the colours

## Status: milestone 7 (an easy desktop app)

- A normal app window: pick a picture or a 3D model (or a simple shape), a few plain
  settings, **Make the pattern**, then read it, look at the pictures, open the PDF and save
- The work runs on a background thread with a moving line while it works; errors are shown as plain messages
- Settings are remembered between uses
- Bundled with PyInstaller, so Python doesn't need to be installed separately
- `build-app.yml` builds a **Windows installer** (Inno Setup, per user, no admin password)
  and a **Mac .dmg** for Apple Silicon, and runs the bundled app's self-test
  (`--selftest FOLDER`) on each before uploading
- Headless tests for the jobs and the window (`tests/test_app*.py`)

## Colours that look right, and smooth edges (2D)

- **Small distinct colours are kept.** Plain k-means minimises squared error per stitch,
  so a big shaded sky gets three blues while a small red cape disappears into a muddy
  brown. Colours are now chosen from many small clusters, each weighed by the square root
  of its area and by how *different* it is (hue counts 1.5 times; near-blacks count as one,
  because yarn never gets darker than about 2% of white). Two chosen colours never look the
  same, and a colour that would be used for a handful of stitches next to a look-alike is left
  out. The same scoring picks from your own yarn list (`chart2d.salient_palette`)
- **Drawings: sort first, stitch last** (`crochetgen/drawing2d.py`). Shrinking a drawing to
  stitches and then choosing colours cannot keep colours inside the lines: the shrunk picture
  has blends where the lines were. So drawings are first sorted into yarn colours at the
  picture's own sharpness, and only then turned into stitches:
  1. Soft pixels along an edge are no colour of their own; each goes to the side it is closest
     to. Yarn colours are chosen without them. Neighbouring areas with no edge between them that
     are only shades of one thing are joined, so a shaded cloud is one area and not stripes
  2. The colour the lines are drawn in is found (most of it is in long narrow strokes), and
     both edges of every line move a little, in or out, so the line is a whole number of
     stitches wide, measured along the rows or columns it crosses: a sloping line is then
     as thick as a level one. Lines thinner than a stitch are drawn one stitch wide along
     their middle. Every line goes by its own width: a thin fold in a shirt stays a line of one
     stitch beside a bold outline. A line only a pixel or so wide is nowhere fully black in the
     picture, so it is looked for as a narrow place darker than both its sides and followed
     from end to end, in the full picture. It gets the black yarn, not one for its blended edges
  3. Small details (an eye, a nostril, a button) move by up to half a stitch to where they fit
     the stitches best, so a round eye stays round and a pair of eyes comes out equal. Fonts do
     the same with letters ("hinting"). Dots such as pupils keep the smallest patch a chart
     may have, even when they are a little smaller
  4. Each stitch takes the colour that fills most of its middle. Lines lose the stitches they
     don't need (thinning that keeps every line whole), and a stitch or two that stick out at
     the top of a bend go, unless the picture clearly has them
  5. Two stitches with a line between them in the picture never touch in the chart. The report
     says so, or counts the places where a limit on colours per row made it impossible
  6. On a chart so small that lines would cover the picture, they are left out and the colours
     meet, except in a line drawing, which is nothing but lines
- **Photos: all stitches together** (`crochetgen/shade2d.py`). Giving every stitch the yarn
  nearest to its own average turns every small change into loose stitches, and choosing yarns by how
  much they cover gives shades of the background. Instead:
  1. Colours are compared the way the eye does. Big areas count less per stitch than small
     ones, a colour unlike all others counts more, and in a picture that is nearly all one
     hue, small differences in hue count more. So a tabby cat keeps its green eyes
  2. A stitch is judged by all of its part of the picture, not only by the average. So a stitch on
     an edge takes one of the two sides and not a third colour halfway
  3. Every border between two yarns has a small price, lower where the picture has an edge, and
     the best trade between the right colours and few borders is found for the whole chart at
     once. On twelve test charts of photos that takes a quarter fewer colour changes. Measured
     stitch by stitch the colours are a little further off (delta E 4.5 instead of 3.7): the price of clean
     areas, and of a yarn for the small things people look at first
- **Drawing or photo?** With `--style auto` (the default) the program sees that itself
  (`crochetgen/style2d.py`): in a photo most places where the colour changes have only a slight
  change, in a drawing most have a sharp one. The report says what it saw; `--style drawing`
  or `--style photo` decides it yourself
- **Limits per row** (`crochetgen/rows2d.py`): when tapestry allows at most three colours in
  a row, all rows are solved together, and a stripe that is not in the picture counts as a
  mistake. Each row on its own, as before, gave a chart full of stripes
- **Filet** of a drawing with dark lines is line art: whole, even lines of filled squares,
  instead of one dark shape. Other pictures are split into dark and light as before
- **Where this comes from.** Giving whole areas to the output pixels and keeping which areas
  touch: Chen & Peng, [Topology-Preserving Downsampling of Binary
  Images](https://arxiv.org/abs/2407.17786). Keeping thin features connected: Kopf et al.,
  [Content-Adaptive Image
  Downscaling](https://johanneskopf.de/publications/downscaling/paper/downscaling.pdf).
  Lines and curves with even steps: Inglis, Vogel & Kaplan, [Rasterizing and Antialiasing Vector Line
  Art in the Pixel Art Style](https://diglib.eg.org/handle/10.2312/14944).
  Trading the right colours for few borders on a photo is the Potts model, solved with belief
  propagation: Felzenszwalb & Huttenlocher, [Efficient Belief Propagation for Early
  Vision](https://doi.org/10.1007/s11263-006-7899-4)
- **Smooth edges** for graphgan, `--smooth-edges`: rows of hdc where some stitches along
  outlines are dc (a third of a row taller) or sc (a third shorter), so colour boundaries
  can sit between rows, as in the wave stitch. Each column's boundaries stay within a
  third of a row of level, so the fabric stays flat; side, top and bottom edges stay
  straight and every row keeps its stitch count. A small dynamic programme per column
  picks the heights; the chart draws stitches at their real heights and marks them, and
  the report gives how much closer the outline gets (`crochetgen/edges2d.py`)

```
crochetgen chart card.jpg --stitches 60 --colors 6 --smooth-edges --out out/
```

## 3D: a critical review (v0.12)

What was wrong with the 3D side, and what changed. Measurements are in
[bench/README.md](bench/README.md).

- **The stitches were too big for the small parts.** The stitch size came from the toy's length
  only, so a leg could get five stitches around: a square tube, whatever the pattern. Now the
  thinnest part counts too (its thickness is measured inside the model), with a plain setting
  (`--stitch-size big|medium|small`) and advice on how big to make the toy when a part is still
  too thin
- **The simulated shape was not settled.** With stitches as springs and nothing that resists
  bending, the same pattern could come out in clearly different shapes depending on where the
  simulation started. Crochet is nearly as thick as a stitch is wide, so it does resist bending:
  bending and shear stiffness now reduce this sensitivity. Local folds can still differ
- **The solver was slow.** Projective-dynamics style preconditioned L-BFGS (Liu, Bouaziz and
  Kavan, [Quasi-Newton Methods for Real-time Simulation of Hyperelastic
  Materials](https://arxiv.org/abs/1604.07378)), point-to-plane alignment (Chen and Medioni
  1992), helper processes that stay open between pieces, and searches that stop when they only
  repeat themselves: a cat that took 13 minutes takes about 70 seconds, with twice the stitches
- **Parts are sewn on the way people do it.** They were closed flat at the seam; now they stay open
  there, the simulation holds that edge at the size of the seam, and the body is smooth where a
  leg was cut off (rounds go all the way around, so a body cannot have a stump on one side)
- **Small parts are found.** Ears on a big head, a head on a short neck, cut straight across
- **Parts are fitted to the stuffed body, not to the plan.** Each piece was within a millimetre of
  its own part of the model, yet heads and legs ended up 2 to 5 mm off, because the stuffed body is a
  little off the model. The body is now made first, the next parts are made just long enough to reach
  it, and the sewing instructions count the stitches where they are once stuffed
- **The search looks at what you can see.** The body under a leg or a head hardly counts, the neck is
  rounded off, and the last rounds are kept small enough to close without a star of folds
- **Only real parts are cut off.** The corner of a box is not a part, and once the rest can be made in
  one piece nothing more is cut; before, a plain box and a large teddy bear's body were cut in two
- **The whole toy is put together** (`crochetgen/finish3d.py`): the simulated pieces are moved to
  where the sewing instructions put them, copies and all, and compared with the whole model.
  `finished.png`, the first page of the PDF and the app's **Finished toy** tab show it

Where the ideas come from: rounds along distance lines and crochet from 3D shapes, Edelstein et al.,
[AmiGo](https://arxiv.org/abs/2211.01178). A graphics card was considered: it helps one very large
simulation, but this is hundreds of small ones after each other, which suits a processor better.

## 3D: whole parts, row by row (v0.13)

The toys measured well and looked lumpy. Two things changed; the study, with pictures and what got
worse, is in [bench/rows.md](bench/rows.md).

- **Whole parts** (`parts3d.py`). The body is made whole, as if it never had arms and legs, with its surface
  laid again where they were. Arms, legs and tails are tubes with a straight end, made in one piece.
  Ears are always made, both of them, instead of staying on the head as bumps
- **Row by row** (`grow3d.py`). Each round is written from the one below it: few changes in the stitch count,
  shaping spread evenly round the piece unless the model really is lopsided there, and pairs of short rows
  on the outside of a bend. A handful of simulations corrects the size. Before, hundreds of them were
  spent changing stitches here and there, which wins tenths of a millimetre and makes lumps
- A toy now takes about half a minute to a minute, four to ten times less than before
- The search is still there: `--method geodesic`. It is also used where row by row cannot work: taller
  stitches (`--stitches mixed`) and `--spacing curvature`

## Yarn, hook and amounts

Settings in a crocheter's own terms instead of gauge numbers (`crochetgen/yarn.py`):

- **Yarn thickness** (lace to jumbo, with the Craft Yarn Council number), **fibre**, **strands held
  together**, **hook in mm** and **one ball** from the label (grams, metres). Anything left out is
  recommended, with the reason in the report
- **Stitch size** is estimated from yarn and hook with a stitch model calibrated on measured swatches
  (single crochet `0.552 x hook + 1.25 x yarn thickness` mm wide, 0.9 times as tall; strands held together
  act as one yarn `sqrt(strands)` times as thick). A measured swatch (`--gauge`) still wins
- **Hook**: for the fabric the piece needs (tight for amigurumi so stuffing doesn't show, firm for
  tapestry, soft for blankets). A hook that is too big for the yarn gets a gap warning with a smaller
  hook or more strands to use instead; cotton warns sooner, wool and fluffy yarns later
- **Yarn thickness and strands**: for pictures, the thickest yarn that keeps nearly all the detail
  thinner yarn would show (the chart's cell averages are compared with the picture), within a
  sensible number of stitches; for amigurumi, from the toy's size and its thinnest part. When the
  crocheter's own yarn is thinner than that, holding 2 or 3 strands is recommended
- **Yarn to buy**: metres, grams and balls per colour (10% spare), including tapestry's carried strands
- **Colours**: with your own yarns (`--yarns` or the app's colour list), the best of them are used, and
  the report lists the ideal colours, how close your yarns come, and the one yarn to add (or which of
  your unused yarns to bring in) for the biggest improvement. Chosen colours get plain names
  (*dusty blue*) for shopping

```
crochetgen chart examples/scene.png --width-cm 80 --yarn dk --fibre cotton --hook auto --ball 50:125 --out out/
crochetgen ami --shape egg --height-cm 8 --width-cm 6 --yarn auto --out egg/      # recommend everything
crochetgen ami --mesh model.stl --height-cm 10 --yarn fingering --strands auto --hook 4 --out piece/
```

Without any of `--yarn --fibre --strands --hook --ball`, `chart` uses the technique's default gauge;
`ami` recommends the yarn and hook unless you give a `--gauge`. The app always uses these settings.

## Open and broken models

Many downloaded models are not one closed surface. `--mesh` and the app repair them on
load, so no 3D program is needed first (`crochetgen/repair3d.py`):

- Cracks (vertices that should be one) are welded, and faces are turned to agree
- Holes are filled with a patch that continues the surrounding surface smoothly (it
  bends as little as possible); the rest of the model is untouched
- When that is not enough (edges shared by three or more faces, overlapping parts such as
  a head pushed into a body), the model is rebuilt: it is turned into small cubes, gaps
  up to about a tenth of its size are bridged, the inside is filled, and a new surface is
  wrapped around it and pulled back onto the model's own surface wherever that is near.
  Separate parts that do not touch are still left out, with a note
- The report says how much of the surface was filled in. Above 5% (or 4% in one place)
  the shape there is a guess: the report and the app warn that the pattern may not match
  the model there. A model that encloses no space at all (a flat sheet) is refused

## Fine-tuning a flat chart by hand

After a flat pattern is made, the app's **Paint the chart** tab shows the chart one square per
stitch. Paint squares (any brush width), fill a patch of touching squares, pick a colour from
the chart or add a yarn, with undo and redo, and the picture can show through to compare. The
written pattern, the yarn amounts, the chart pictures and the PDF are made again from the
painted chart with the same writer as a new chart (`make2d.write_2d`): unused yarns are left
out and the rest lettered again, smooth edges are placed again for the new outlines, and a
drawing's line check is run again. From Python: `crochetgen.recolor2d.Painter`.

![Painting the chart](docs/images/paint-the-chart.png)

## Making and refining patterns with an AI assistant (MCP)

Small judgement calls often matter more than another millimetre of fit: an ear that should stay
pointed although the smoothed model is round, a muzzle, where the eyes go, an ear left unstuffed.
`crochetgen-mcp` is an [MCP](https://modelcontextprotocol.io) server that lets an assistant such
as Claude make the pattern with the generator and then refine it: it looks at pictures of the
model and the simulated toy, reads each round (stitch count, how wide the model and the piece are
there, how far the round sits out or in, which way it faces), and changes rounds, stitch counts,
stuffing, marks and where parts are sewn. Every change is simulated and scored again and can be
undone; the generator stays the base. For pictures it makes colour charts, compares sizes and
colour counts, finds details the chart lost and recolours stitches. Ask for the whole job (or start
from the built-in prompts `amigurumi_from_model` and `chart_from_picture`) and give the file's path
on your computer: a file attached to the chat cannot be opened by the server.

```
pip install -e ".[mcp]"
claude mcp add crochetgen -- crochetgen-mcp     # Claude Code; Claude Desktop: see docs/mcp.md
```

Tools, setup for Claude Desktop, and what the changes do: [docs/mcp.md](docs/mcp.md). The same
session works from Python without MCP (`crochetgen.studio.Studio`).

## Getting the app

- **Easiest**: the repository's **Releases** page has *Crochet-Pattern-Maker-Setup.exe*
  (Windows) and *Crochet-Pattern-Maker-Mac.dmg* (Mac) to download. Publishing a new release
  on GitHub builds and attaches both automatically (about 15 minutes).
- **Latest build**: the **Actions** tab, then **Build the app**, then the latest green run;
  the installers are under **Artifacts**.
- **From source**: `pip install -e ".[app]"`, then run `crochetgen-app`.
- **Build it yourself**: `pip install ".[build]"`, then `pyinstaller packaging/crochet.spec`.
  On Windows, `iscc packaging\windows-installer.iss` makes the installer.

The apps are not code-signed. The first time, Windows says "Windows protected your PC"
(click **More info**, then **Run anyway**), and macOS asks you to allow the app in
**System Settings → Privacy & Security** (**Open Anyway**). See [docs/how-to-use.md](docs/how-to-use.md).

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
| `drawing2d.py` | Drawings to stitches: colours inside the lines, even lines |
| `shade2d.py` | Photos to stitches: shading in clean areas of colour |
| `style2d.py` | Sees whether a picture is a drawing or a photo |
| `rows2d.py` | At most so many colours or colour changes per row |
| `patterns2d.py` | Graphgan and C2C instructions from a chart |
| `render.py` | Chart PNG and SVG |
| `make2d.py` | Picture to all output files in one call, yarn amounts, report |
| `recolor2d.py` | A finished chart recoloured by hand: paint, fill, new yarns, undo |
| `pdf.py` | Printable PDF |
| `profile3d.py` | Outlines of round shapes: built-ins, outline files, meshes |
| `amigurumi.py` | Outline to rounds, then simulate, compare and refine |
| `simulate.py` | Stuffed-piece simulator (springs plus stuffing pressure, stitch heights, shear and bending), and its gradients |
| `render3d.py` | Outline comparison and 3D preview images |
| `mesh3d.py` | Model cleanup, heat-method distance, distance lines, surface distance |
| `geodesic3d.py` | Model to rounds along distance lines, stitch placement, 3D fit, search and refine |
| `grow3d.py` | Writes a piece row by row: stitch counts, where they change, short rows, correcting the size |
| `optimize3d.py` | Optimizers for the 3D search: CMA-ES (optionally with a learned stand-in), round-count search, restarts, hybrid, start points |
| `inverse3d.py` | Gradient-guided search: exact count rounding, stitch heights, score gradients |
| `shaping3d.py` | Move shaping stitches using the shear estimates and recheck the stuffed shape |
| `parallel.py` | Runs independent candidates on several processor cores |
| `calibrate.py` | Test pieces and fitting the fabric model to measured pieces |
| `fabric3d.py` | Directional yarn response and compressible filling |
| `pieces3d.py` | Splitting a branching model: tips, where each part ends, cutting and capping |
| `parts3d.py` | Cuts a model into whole parts: the body without its limbs, straight-ended limbs, the head |
| `assembly3d.py` | One pattern per piece, matching pieces, sewing instructions, assembly picture |
| `paint3d.py` | Model colours (vertex, face, texture) on the stitches, yarn choice, colour cleanup |
| `make3d.py` | Shape or mesh to all output files in one call, report |
| `finish3d.py` | The finished toy: simulated pieces moved to where the sewing instructions put them |
| `stitchview.py` | Draws simulated pieces as crochet, stitch by stitch |
| `yarn.py` | Yarn thickness, fibre, strands and hook to stitch size, gap warnings, yarn amounts |
| `palette.py` | Ideal colours for a piece and which yarn to add to your own |
| `studio.py` | A design session: a generated pattern refined by hand, every change simulated, scored and undoable |
| `draft3d.py` | The prepare step on its own: rebuilt model, pieces, what smoothing took away, picture |
| `chartstudio.py` | A 2D chart session: attempts, review, recolouring by hand, saving |
| `mcp_server.py` | `crochetgen-mcp`: the design sessions as MCP tools and prompts for an AI assistant |
| `cli.py` | `crochetgen` command |
| `app/jobs.py` | The work behind the app's Make button, in plain settings (no Qt) |
| `app/window.py` | The app window: the 2D and 3D workspaces, their settings and the background job |
| `app/liveview.py` | The toy taking shape while it is made, the check before and the finished toy after |
| `app/gpuview.py` | Draws the 3D views with the graphics chip when there is one |
| `app/yarncolors.py` | Yarn swatches and the dialog that adds a yarn colour |
| `app/preview.py`, `app/widgets.py`, `app/theme.py` | Previews and pictures, shared controls, colours and icons |
| `app/paintview.py` | The Paint the chart tab: recolour a flat chart by hand |
| `app/__main__.py` | Starts the app; `--selftest FOLDER` checks a bundled build |
