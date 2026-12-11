# Optimizer study (December 2026)

Question: the milestone 5 search refines each pattern with a hand-made correction rule and
tries only the 6 axis ends as start points. Would real optimizers or more start points
give patterns closer to the model?

Score = mean surface distance + 0.5 |length error| + 0.5 |width error| of the simulated
stuffed piece against the model (lower is better). Every candidate costs one full
simulation, so methods are compared on the number of simulations. Exact counts, uniform
spacing, start at one end of the long axis, 8 models.

Run it again: `python bench/optbench.py --budget 80`, `python bench/seedbench.py`.

## Optimizers

| model | rule | rule restarts | CMA-ES | rule + CMA-ES | rule + count search | combined | rule restarts | rule + count search | combined |
|---|---|---|---|---|---|---|---|---|---|
| simulations | 4-9 | 80 | 80 | 80 | 80 | 80 | 160 | 160 | 160 |
| sphere | 0.0196 | 0.0080 | 0.0207 | 0.0126 | 0.0092 | 0.0097 | **0.0076** | 0.0082 | 0.0083 |
| egg | 0.0301 | 0.0113 | 0.0168 | 0.0161 | 0.0185 | 0.0136 | 0.0113 | 0.0134 | **0.0098** |
| peanut | 0.0108 | 0.0065 | 0.0102 | 0.0093 | 0.0055 | 0.0062 | 0.0065 | **0.0053** | 0.0055 |
| lopsided | 0.0076 | 0.0066 | 0.0115 | 0.0076 | **0.0054** | 0.0067 | 0.0066 | **0.0054** | 0.0060 |
| bean | 0.0341 | **0.0168** | 0.0227 | 0.0197 | 0.0188 | **0.0168** | **0.0168** | 0.0188 | **0.0168** |
| dented | 0.0268 | 0.0180 | 0.0232 | 0.0206 | 0.0123 | 0.0145 | 0.0180 | **0.0111** | 0.0118 |
| flat ellipsoid | 0.1024 | 0.0921 | 0.0555 | **0.0361** | 0.0549 | 0.0551 | 0.0497 | 0.0488 | 0.0380 |
| pear | 0.0421 | 0.0216 | 0.0276 | 0.0223 | 0.0146 | 0.0251 | 0.0186 | **0.0131** | 0.0182 |
| average vs best (geometric) | 2.38 | 1.37 | 1.91 | 1.50 | 1.22 | 1.33 | 1.24 | 1.11 | **1.09** |
| worst vs best | 3.23 | 2.55 | 2.73 | 1.85 | 1.89 | 1.92 | 1.62 | **1.37** | 1.39 |

- The rule stops early (4 to 9 simulations): it reaches a pattern it has already tried.
  Every method that keeps searching beats it, on average by a factor of 2.
- CMA-ES alone is weak (the score jumps in steps because counts are whole numbers) but it is
  the best way out of the rule's dead end on the flat ellipsoid.
- Changing round counts one at a time ("count search") is the strongest single method, but it
  stops at a local best.
- **Combined** (the rule, restarts of the rule, CMA-ES from the best, then count search) is
  the most even: best or close to it on every model. It is the new default.

## Start points

24 start points per model: the 6 axis ends plus 18 spread evenly over the surface (farthest
point sampling), each refined with the rule.

| model | best axis end | best of 24 | |
|---|---|---|---|
| sphere, egg, peanut, lopsided, bean, dented | same | same | an axis end was best |
| flat ellipsoid | 0.1021 | 0.0761 | 25% closer from a point off the axes |
| pear | 0.0421 | 0.0299 | 29% closer from a point off the axes |

Judging start points by their first simulation alone picked a poor one on 3 models, so each
start point now gets the full rule before the best few go on.

## Defaults chosen (`--effort`)

| effort | start points | optimized | simulations per optimized candidate |
|---|---|---|---|
| quick | 6 axis ends | best start point, rule only | 4-10 |
| normal (default) | 16 | best 2 start points; best even and best exact combination | 80 |
| thorough | 32 | best 3 start points; best even and best exact combination | 200 |

With `normal`, a 600 to 700 stitch piece takes about 7 minutes on one core. Pear: score 0.042
(milestone 5) to 0.018; dented ball: 0.012 to 0.009.

Caveat: this optimizes against the simulator. How well the simulator matches real crochet
still has to be measured on real test pieces.
