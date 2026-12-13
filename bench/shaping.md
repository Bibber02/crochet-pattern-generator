# Where to increase and decrease on a 3D model

The white cat exposed two separate problems. The planner could bunch the shaping
at the round marker. The search could then spend hundreds of simulations changing
the number of stitches without deliberately moving the increases and decreases.
The revised generator treats placement as a separate design variable.

## What went wrong at the marker

The first stitch on body round 20 projected to position 34.15 on a ring numbered
from 0 to 34. That is less than one stitch behind the marker. Taking a running
maximum on those wrapped coordinates sent nearly the entire row to the last bin.
The generator proposed seven increases and seven decreases for a 35-to-35 round.
Rounds 37 to 40 showed the same failure.

Now each projection at coordinate x deposits weights 1−f and f into the two
neighbouring bins, where f is the fractional part of x. Both indices wrap modulo
the previous count. The sum is the desired output count and permuting the input
samples cannot change the density. A smoothed, nearly constant density calls for
regular spacing, including all single crochet when the count stays unchanged.

A separate problem occurred at the closing end. The last three counts were capped
and then a forward feasibility pass raised them again. A backward pass now limits
each preceding round to twice the next count and to at most six stitches more
for the standard count settings. Six is a practical approximation to the growth
of a flat circle at the default gauge. This heuristic favours a smooth closure
on stuffed shapes. Tight saddles and different yarns can require other values.
Open sewing rims do not use this taper.

## A placement search using the diagonal springs

The starting point is the geodesic approach in
[AmiGo](https://arxiv.org/abs/2211.01178). The simulator here includes pressure,
shear and bending. [Greer and Mould](https://diglib.eg.org/items/f96dda09-9180-4777-a11e-774723b7d2c0)
give another graph-based approach to evaluating a written pattern. A different
way to get a tube to bend is to vary the fabric length along the bend, as in
[Zinn's work on knotted surfaces](https://m.archive.bridgesmathart.org/2025/bridges2025-381.html).
The following is an experimental derivation for this generator.

For a fixed count sequence, move an increase from operation j to i, with i < j.
The intervening output stitches now work into bases one place earlier. Moving
a decrease the other way produces the same shift. Consider one rectangular
stitch cell of width w, height h and diagonal length L. When the bases move
back by t stitches, the lengths of its two diagonals become

    L₋(t) = sqrt(h² + w²(1−t)²)
    L₊(t) = sqrt(h² + w²(1+t)²)

Their rates at zero are −w²/L and +w²/L. To first order in spring extension,
this is equivalent to changing their rest lengths by the opposite amounts.
Let g₋ and g₊ be the derivatives of the smooth surface and size loss with
respect to those rest lengths. The existing adjoint solver computes these
derivatives for the entire piece in one sparse solve. A local estimate of the
cost of moving bases backward is therefore

    c = (g₋ − g₊) w²/L

Each gap between operations has exactly one such pair of springs. There is
no pair between the two outputs of an increase. Prefix sums of c give the
estimated cost for an interval as P[j] − P[i], with the sign reversed for the
opposite move. Tracking the best eligible left endpoints lets us search a
round in linear time. We try moving shaping stitches, replacing three single
crochets with one increase and one decrease, or undoing such a pair. All
preserve both consumed and produced counts. Rows with taller stitches stay
unchanged. The extra search is disabled when the fabric has no shear springs.

This estimate ignores changes in force direction, the detailed end cells,
pressure retuning and sewing. The actual discrete edit must converge and
improve the full score in a fresh simulation. Adding a pair requires at
least a 0.5% relative improvement. The search is greedy and can stop at a
local optimum. It can make the written instructions longer.

## Controlled comparison

Run `python bench/shapingbench.py` from the project root. Each shape starts
from the same axis end, uniform spacing and exact counts. After up to 32
simulations of the correction rule and count search, branch from that same
pattern. Give each branch up to 32 additional simulations. Count search
exhausted its moves after 18 on the bean. The budgets count simulations,
so extra adjoint solves can make the time costs different.

The columns give mean bidirectional surface distance as a percentage of the
piece's longest dimension. Smaller is better. The internal search score also
accounts for size across 64 directions.

| Shape | Starting pattern | More count search | Placement search |
|---|---:|---:|---:|
| Sphere | 0.563 | **0.540** | 0.562 |
| Egg | 0.478 | 0.447 | **0.403** |
| Peanut | 0.384 | **0.322** | 0.337 |
| Lopsided | 0.472 | **0.350** | 0.366 |
| Bean | 1.918 | 1.872 | **1.451** |
| Dented | 0.861 | 0.777 | **0.772** |
| Triaxial ellipsoid | 2.773 | 2.747 | **2.352** |
| Pear | 0.764 | 0.616 | **0.563** |

Placement won on five shapes. The bean's 99th-percentile error also fell
from 5.98% with count search to 4.66% with placement. On the ellipsoid it
**rose** from 6.79% to 7.81%, and on the pear from 1.78% to 2.59%. Here
the 99th-percentile metric takes the larger of the two directional percentiles.
Better averages do not guarantee better local detail. For this reason it is
worth inspecting the coloured comparison images and keeping count search
in the pipeline.

## White cat, assembled at 30 cm

The original generator at `0601c91` reproduced the supplied `pattern.txt`
byte for byte. The runs used US single crochet, right-handed rounds, normal
effort, `some` smoothing and the recommended Aran cotton with a 4 mm hook.
The estimated gauge was 16.27 stitches and 18.08 rounds per 10 cm. The 30 cm
setting scales the long axis of this cat, including the tail.

The app's report compares the sewn toy to the prepared surface. To check for
loss of detail during preparation, we also measured against the original OBJ
at the same scale. The mean gives equal weight to two directions. One samples
the exposed toy surface by area and finds distances to the target. The other
samples 4,000 points on the target and finds distances to the closest toy
piece. The 90th percentile uses the combined weighted samples. All distances
below are in millimetres. Lower is better.

| Generator | Original OBJ mean | Original OBJ p90 | Prepared mean | Prepared p90 |
|---|---:|---:|---:|---:|
| Downloaded pattern | 2.686 | 5.985 | 2.549 | 5.681 |
| Circular projection and taper, re-optimised | 2.623 | 5.980 | 2.430 | 5.478 |
| Also refine placement and separate the leg pairs | 2.639 | 5.612 | 2.492 | 5.542 |
| Also penalise movement to the seam | 1.926 | 4.005 | 1.713 | 3.839 |
| Final, with slack and a rim length penalty | **1.921** | 4.069 | 1.788 | 3.893 |

The largest gain came from checking the join while choosing a pattern. In the
third run, attaching the head moved it about 11.6 mm and carried the ears along
with it. Charging for movement alone let the search choose 43 neck stitches
for an opening of about 21 cm, roughly 26 cm of unstretched fabric. That head
also changed locally by up to 11.2 mm when simulated again from a stack of
circles. The final choice has 36 stitches, moves 2.2 mm when seated and
replays within 0.01 mm. It gives up a little accuracy at the 90th percentile.

For an open piece, let d be the translation required to seat the rim on the
simulated parent, C the target opening length, n the edge count and w the
stitch width. We use the magnitude of the translation. The extra cost is

    gap = max(0, d − w/2)
    excess = max(0, |nw − C| − max(C/10, w/2))
    penalty = 0.3 (gap + excess / (2π)) / piece_size

Dividing the circumference mismatch by 2π puts it in units of radius. The
weight and allowances are experimental choices. The two sides of the seam
can stretch or gather. The pin locations are the nearest parent stitches at
quarter intervals around the seated rim. Use them as starting points and
check the orientation before sewing.

| Quantity | Downloaded | Revised |
|---|---:|---:|
| Pieces / distinct patterns | 9 / 5 | 9 / 6 |
| Stitches including copies | 2,845 | 2,707 |
| Body rounds | 42 | 40 |
| Body edges with a change in face normal over 60° | 48 | 2 |
| Largest change in face normal on body | 170° | 78° |
| Tail edges over 60° | 3 | 11 |
| Shortfall in tail span | 31% | 17% |

The angle counts flag sharp folds on the simulated triangle mesh before
rendering. They depend on the mesh resolution. The tail follows the bend
more closely, but its tip still looks angular. The model spans 5.1 cm across
the curve and the revised tail spans 4.3 cm. The body and head also have
slightly higher local 99th-percentile errors than the originals. The extra
placement search costs up to 56 more simulations per distinct pattern at
normal effort, and the front and back legs now require separate instructions.

### Reproduce the checks

From the project root with the package installed, run

    python bench/assemblybench.py white_cat.obj --out build/check

Use the path to your copy of the OBJ. The mesh is external to the repository.
This regenerates the revised pattern and checks the written instructions
against the simulated stitch graphs. All six exported patterns passed and
converged again from circular initial positions with the same rim constraints.
The largest difference between the two runs was 4.84 mm on a back leg, with
a mean of 0.18 mm there. These checks use the same simulator for optimisation
and evaluation. The cat was used to develop the method, so it is an example,
and testing on other models and in yarn is still needed.

### Follow-up experiment

Start with the tail. Crochet both versions from the same measured swatch,
weigh the stuffing and photograph the pieces side-on against a ruler before
sewing. Measure the span and tip angle at two stuffing levels. A useful next
comparison is to add short rows on the outside of the bend. For a tube of
radius r turning through θ radians, the outer and inner arcs differ by 2rθ.
Dividing by row height estimates the extra rows needed on the outside.
See the [short-row implementation and white cat results](shortrows.md)
for a simulation study. Testing the fabric in yarn remains an open question.
