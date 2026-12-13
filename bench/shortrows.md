# Paired short rows for amigurumi

## What to crochet

An ordinary round adds a band of fabric around a piece. A short row
adds fabric on just one side. To give the outside of a bend more length,
turn the work partway around, crochet back over some of the stitches
just made, turn again and work forward over the return pass.

The no-chain turns follow the amigurumi construction explained in
[Kati Brown's tutorial on curved tubes](https://www.hookedbykati.com/how-to-curve-using-short-rounds-video-tutorial/).
The search builds on the project's [geodesic rounds and stitch placement](shaping.md).
The distinction between adding partial rows and changing the number of full
rows also appears in computational knitting, for example in
[Knit Sketching](https://knitsketching.csail.mit.edu/ks-paper.pdf).
The stitch connections and simulation here use crochet.

For example, consider this US round on a tube of ten stitches.

    R6: sc 7, turn, sc 4 back, turn, sc 4 forward, sc 3 (10)

1. Make seven single crochets. Turn without a chain.
2. With the wrong side facing, work into stitches 7, 6, 5 and 4 of this
   round, starting in the stitch just made. Turn again without a chain.
3. Work four single crochets into the four stitches of the return pass,
   again starting in the stitch just made.
4. Resume the main round at the next unused base, stitch 8 of round 5,
   and work three more stitches. If a pair ends at the end of the round,
   start the next round at the marker.

The round takes 18 stitches of yarn and leaves 10 live tops. Next time
around, work into positions 1–3 of the main round, the four tops of the
forward pass, then positions 8–10. When the turn covers the first stitch,
move the marker to the first stitch of the forward pass. Use the same
numbering when pinning a seam. In UK instructions use dc for US sc.

## How much fabric a bend needs

For a tube of radius r bent through θ radians around a centreline of radius
R, the outside and inside follow arcs of lengths (R + r)θ and (R − r)θ.
The difference is 2rθ. A pair of short rows of height h adds nominally
2h to one side. A first estimate of the number of pairs is rθ/h. This
assumes a circular cross-section and inextensible fabric. It leaves out
how much of the circumference is covered, the two corners, stuffing and
the way neighbouring rounds share the change.

In the straight-tube test with 16 live stitches, each pair covers the same
eight positions with one complete round between pairs. The angle between
the centreline near the start and near the end was 0°, 23°, 47° and 72°
for zero through three pairs. This measures the simulator's response.
Swatch measurements are still needed to predict a physical turn angle.

## What the solver does

The graph stores all stitches in yarn order. At a turn, each return stitch
points to the corresponding base in reverse order. The forward pass then
replaces the covered interval on the live edge. Each additional pass is
an open strip in the fabric mesh. It has width, height, shear and bending
constraints. Triangles connect the ends to the neighbouring stitches.
The simulation closes the opening of a sewn piece with a temporary cap for
pressure. The cap is omitted from surface comparisons. A closed mesh at
the turns is necessary for the pressure calculation. Real gaps at a turn
depend on technique and tension.

The algorithm starts with the normal generator's best pattern. It uses
the derivatives of the fitted surface loss with respect to the rest
lengths of the vertical springs. For each live stitch i define

    c[i] = h × sum of derivatives over the stems of stitch i
    P[j] = sum of c[i] for i < j

With zero-based indices, a turn after e stitches of width k has approximate
cost 2(P[e] − P[e−k]). Prefix sums let us evaluate many arcs before
running an expensive simulation. The search also tries removing a nearby
round with equal input and output counts to keep the overall length closer
to the target. For that trial it subtracts the full round's estimated cost.
No turn can split an increase. Trials stay clear of consecutive turns,
the magic ring and the final rim.

The derivative is only an estimate. It ignores the changed connections
at the ends, retuning pressure and seating the part on its parent. We
simulate every proposed pattern that reaches the next stage. A candidate
must converge, lower the mean distance and improve the combined piece score
by at least 2%. The search also limits peak strain and growth in the
99th-percentile error. These acceptance thresholds are heuristics.

At normal effort, the app budgets up to 96 simulations per distinct pattern
for short rows and up to 32 to adjust ordinary shaping around the chosen
turns. For multi-piece models it tries the five closest qualifying alternatives
and a further refined pattern if available. Each trial seats every copy and
any attached parts. We retain a change only if both the assembled mean
distance and the mean plus 0.2 times the 90th percentile improve over
the previous selection. This is a greedy search from the body outward.

If the checker flags shaping stacked in three rounds, we try up to 24
more simulations at normal effort. We move one increase or decrease
within those rounds, keeping the turns fixed. A change must clear a
warning and improve fit without increasing the number of mesh edges
with a change in face normal over 60°. The assembled toy is checked again.

## Same simulation budget on the white cat

Both searches below start from the same previous revision. Each gets
up to 96 extra simulations per distinct piece. A branch can run out
of candidates early. The numbers are mean surface distance as a percentage
of the longest dimension of the isolated piece. The branches exclude
the final placement and assembly selection used in the app.

| Piece | Previous | More placement | Short rows | Simulations used, placement / turns |
|---|---:|---:|---:|---:|
| Body | 1.312 | 1.238 | **1.220** | 96 / 96 |
| Head | 1.191 | 1.163 | **1.040** | 88 / 96 |
| Tail | 1.219 | 1.219 | **1.054** | 16 / 96 |
| Back legs | 1.243 | 1.243 | **1.068** | 12 / 96 |
| Front legs | 0.829 | 0.829 | **0.690** | 13 / 96 |
| Ears | 1.319 | 1.319 | 1.319 | 5 / 8 |

This comparison isolates what new moves are available from an already
optimised pattern. The head's 99th-percentile error was slightly higher
with short rows than with further placement (7.46% versus 7.37%). The
tail's fell from 6.95% to 4.27%. All six examples come from a single
development model and share the same simulator.

## Final cat after sewing

The 30 cm run used the same OBJ, normal effort, some smoothing, right-handed
US terms, recommended Aran cotton and a 4 mm hook. The estimated gauge was
16.27 stitches and 18.08 rounds per 10 cm. A fresh run reproduced all six
previous patterns and their stitch connections exactly before trying turns.

| Distance to the sewn toy | Previous revision | With short rows |
|---|---:|---:|
| Original OBJ, mean | 1.921 mm | **1.684 mm** |
| Original OBJ, 90th percentile | 4.069 mm | **3.760 mm** |
| Smoothed model, mean | 1.788 mm | **1.567 mm** |
| Smoothed model, 90th percentile | 3.893 mm | **3.652 mm** |
| Worked stitches including copies | 2,707 | 2,737 |

The two directions of surface distance have equal weight. The generator
selects patterns against the smoothed model and reports those distances.
The benchmark separately measures the original OBJ at the same scale.
Mean error against the OBJ fell by about 12% relative to the previous revision
and 37% relative to the original downloaded pattern (2.686 mm).

| Piece | Turn locations, expressed as round / after / width | Worked stitches per copy |
|---|---|---:|
| Body | 7 / 18 / 5 and 10 / 27 / 9 | 1,342 |
| Head | 6 / 28 / 6 | 462 |
| Tail | 3 / 6 / 2 and 18 / 13 / 4 | 205 |
| Back legs, make two | 5 / 2 / 2 and 11 / 10 / 3 | 162 |
| Front legs, make two | 3 / 9 / 4 | 149 |
| Ears, make two | No turns | 53 |

There are 11 pairs across the nine pieces. The partial passes add 88
stitches. The body lost a 30-stitch round and each front leg lost a
14-stitch round. This saves 58 stitches for a net increase of 30.

The best tail in isolation differed from the best one after sewing. The
final version gained span across the bend (4.5 cm, up from 4.3 cm, with
5.1 cm on the model). Moving the increase in tail round 10 cleared the
stacking warning. Its mean error in isolation fell from 1.219% to 1.150%
and its 99th-percentile error fell from 6.95% to 4.74%. The number of tail
edges with a change of face normal above 60° rose from 11 to 15. The
front leg also acquired four such edges. This flags a possible local
crease, especially on narrow turns. The head's local 99th-percentile
error rose from 7.60% to 8.29% even though the translation required to
seat the head fell from 2.24 mm to 0.16 mm.

### Does it depend on stuffing?

We parsed the saved instructions and restarted the simulation from circular
layers, keeping the sewing rim constraints. We then aligned the pieces and
sewed the copies again. Both patterns used the same three target stretch
settings. The nominal run differs slightly from the table above because
the initial geometry differs. These percentages are strain settings in the
simulator. There is no conversion to grams of filling.

| Target stretch | Previous mean / p90 against OBJ | Short rows mean / p90 against OBJ |
|---|---:|---:|
| 3% | **1.844** / 4.063 mm | 1.871 / **4.049** mm |
| 5% | 1.922 / 4.059 mm | **1.686 / 3.760 mm** |
| 7% | 2.532 / 5.500 mm | **2.319 / 4.894 mm** |

At the lightest setting, the previous revision was ahead by 0.03 mm on mean distance.
The benefit is sensitive to the assumed stuffing. The next physical
check would be a pair of tails made with the same gauge and weighed
stuffing, photographed side-on with a scale. Compare the span and tip
angle, then inspect the turns for holes or ridges.

## Reproduce the study

Use the path to your own OBJ. The mesh remains external to this repository.
Run these commands from the project root with the package installed.

    python bench/assemblybench.py white_cat.obj --out build/plain --compare-searches --sensitivity
    python bench/assemblybench.py white_cat.obj --out build/turns --short-rows --sensitivity
    python -m pytest tests/test_shortrows3d.py

For a normal pattern export, check **Try short rows for bends** in the
desktop app, or run

    crochetgen ami --mesh white_cat.obj --height-cm 30 --prepare some --effort normal --colors 0 --short-rows --out build/cat

The feature is opt-in. The generator currently uses short rows only on
plain mesh patterns. It can place one pair in a round without crossing the
marker. Turns change the appearance of the stitches on the wrong side.
Check the bend and any gaps with light stuffing before sewing.
