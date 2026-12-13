# Yarn, filling and the 30 cm white cat

The largest improvement came from rechecking stitch placement after the
first short rows changed the stuffed shape. Under the new simulator the
previous cat measured 1.614 mm from the original OBJ on average. A fresh
search reached 1.611 mm. Rechecking shaping after assembly brought this
to **1.551 mm**. The 90th percentile fell from 3.663 to **3.252 mm**.
These are simulated distances. A real cat crocheted in the proposed yarn
has yet to be measured.

## What changed

* **Directional stretch.** [Storck and colleagues' crochet tensile tests](https://journals.sagepub.com/doi/10.1177/15589250231203381)
  found that the direction of pulling mattered. Single crochet resisted
  higher normalized maximum force along the course than along the wale.
  That motivates different stiffness along a round and between rounds.
  The ratio of 1.2 in this experiment is a modelling choice. Breaking
  loads alone cannot determine small-strain stiffness.
* **Resistance to large distortions.** In [experiments on knitted textiles](https://www.nature.com/articles/s41467-024-46498-z),
  yarn becoming taut leads to strain stiffening. This is a useful analogy
  for looped fabric. I used separate hardening terms for lengthening,
  compression, diagonal shear and bending. The constants need crochet
  measurements. A short row adds two actual strips of stitches.
* **Pressure.** [Van Wyk's wool compression experiments, equation 5](https://repository.up.ac.za/bitstreams/036ca16f-1ddd-42de-818f-2c70413eb87a/download#page=30)
  support an inverse-cube pressure law for sufficiently uniform packing.
  The paper flags low packing densities as a limitation. [Wakayama and
  Hattori](https://www.jstage.jst.go.jp/article/jte1955/5/1/5_1_25/_article)
  discuss limitations of its assumptions. The generator approximates one
  pressure per stuffed part. It has no measurements for polyester fill,
  local clumps, friction, yarn slip, ageing or stuffing that migrates across seams.

## Energy and numerical checks

For length change e, rest length L, relative stiffness k and hardening a,
the elastic energy is k e²/2 + k a e⁴/(4 L²). The force magnitude with sign
is k e (1 + a e²/L²). For example, 20% stretch increases the force by 48%
over the linear term using a = 12. The default compression stiffness is
half the tensile value and a = 5. Diagonals use a = 6. The bending term
uses the second difference of three stitch positions, with a = 2 and
stitch width as its length scale. This also handles straight columns.
Artificial closing spokes retain the original linear law.

Let V be enclosed volume, V₀ loose fill volume, K relative bulk scale and
z = V/V₀. Below z = 1 the solver uses

    p = K (z⁻³ − 1)
    E = K V₀ (1 − z)² (2z + 1) / (2z²)
    −dp/dV = 3 K / (V z³)

Above the loose volume pressure and energy are zero. No suction acts on the
fabric. The pressure force is p times the volume gradient. Open pieces get
a temporary cap at their sewing rim, removed for rendering and scoring.

The fill quantity depends on written stitch counts and gauge. Each round
contributes a circular cross-section times an estimated axial step. A
centred change in radius reduces that step at a sloping end. Partial rows
add height in proportion to arc coverage. At regular stuffing V₀ is 1.4
times that estimated volume. K scales inversely with the largest estimated
radius, so changing the unit scale preserves strain. These are heuristics.
Light, regular and firm change the quantity before the solve. They do
not specify grams of filling or exact percentages of stretch.

The pressure derivative adds a rank-one term to the energy Hessian. The
adjoint solve uses a Sherman–Morrison update. The continuous search keeps
fill quantity fixed when perturbing stitch dimensions. Discrete candidates
are simulated again using the written pattern. At normal and thorough
effort, a multi-piece yarn-model search with short rows makes another
pass over ordinary shaping and turns. It accepts a revision only if
assembled mean distance decreases, the 90th percentile does not increase,
the solver converges and the pattern passes the checker.

The test suite checks pressure against energy differences, forces and
Hessian products for closed and capped pieces, optimizer derivatives
against perturbed equilibria, scale invariance and synthetic calibration.
With a gauge of 18 × 20 per 10 cm, the ball, cone and capsule fixtures
gave 6.04%, 5.00% and 4.87% mean positive link extension at regular
stuffing. Compressed links contribute zero to this average. These checks
establish numerical behaviour. The material still needs physical validation.

## White cat experiment

The input was white_cat.obj at 30 cm on the longest principal axis.
Both searches used some smoothing, normal effort, one colour, right-handed
US single crochet, estimated Aran cotton gauge of 16.3 × 18.1 per 10 cm
with a 4 mm hook and paired short rows. Both make nine pieces from six
patterns. The final pattern has 2,747 stitches and ten pairs of turns
including copies. The previous one had 2,737 stitches and eleven pairs.

The optimizer sees the prepared mesh. Measurements below use the original
OBJ at the same scale, averaged over both directions between the exposed
sewn surface and the source. The raw OBJ is another representation of the
same cat, so it cannot establish generalization to other toys. The final
prepared score was 1.401 mm mean and 3.201 mm at the 90th percentile.

| Written stitches | Solver at regular stuffing | Mean mm | 90th percentile mm |
|---|---|---:|---:|
| Previous | Classic | 1.684 | 3.760 |
| Final | Classic | 1.685 | 3.551 |
| Previous | Yarn | 1.614 | 3.663 |
| Fresh search before extra pass | Yarn | 1.611 | 3.538 |
| Final | Yarn | 1.551 | 3.252 |

These runs started with the mesh-guided stitch positions. With the new
physics held fixed, the mean improved by 3.9% and the 90th percentile by
11.2%. Under classic physics the mean was essentially unchanged. The
additional search budget is part of the improvement. The revision is
more convincing for larger deviations than for mean error.

For a separate check, I parsed the written instructions, rebuilt the
stitch graph, initialized each piece from circles, retained the same
sewing rim constraint and placed all copies again. The following numbers
are mean / 90th percentile in mm. Classic uses 3%, 5% and 7% target
stretch. The two simulators use different loading conventions.

| Pattern and simulator | Light | Regular | Firm |
|---|---:|---:|---:|
| Previous, classic | 1.871 / 4.049 | 1.686 / 3.760 | 2.319 / 4.894 |
| Final, classic | 1.655 / 3.544 | 1.697 / 3.550 | 2.447 / 5.110 |
| Previous, yarn | 1.697 / 3.696 | 1.614 / 3.639 | 1.775 / 3.901 |
| Final, yarn | 1.419 / 3.120 | 1.556 / 3.280 | 1.842 / 3.951 |

Light gave the smallest measured distance in this follow-up. Firm stuffing
made the revised cat worse than the previous one. The final model still
rounds off the face and underestimates the span of the tail by about 5%.
Local folds are sensitive to initialization. After rigid alignment, the
body changed by 0.12 mm on average and up to 5.38 mm at one point.
There is no full self-contact or coupled seam mechanics. The stretch map
reports changes in distances between stitch centres. The peak of 21.8%
cannot be interpreted as strain in an individual fibre.

## Reproduce

Run these commands from the repository after installing the project.
The benchmark uses the settings above. Each run also replays its written
patterns under both simulators at all three stuffing levels.

    python bench/assemblybench.py white_cat.obj --short-rows --compare-physics --out build/classic
    python bench/assemblybench.py white_cat.obj --short-rows --stuffing regular --compare-physics --out build/yarn

For measurements, use the same yarn and hook for a gauge swatch and the
three test shapes. Measure the pieces with your usual amount of stuffing.
The yarn fit estimates only the effective load and round height. Validate
it on a different shape, ideally a curved tube or an actual cat part.

    crochetgen calibrate --make-tests build/samples
    crochetgen calibrate --measurements build/samples/measurements.json --yarn-model --out build/yarn.json
    crochetgen ami --mesh white_cat.obj --height-cm 30 --prepare some --colors 0 --short-rows --calibration build/yarn.json --out build/calibrated
