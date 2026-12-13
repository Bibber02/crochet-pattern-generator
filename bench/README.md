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

# Study 2: gradients, stitch heights, fabric, parallel search (December 2026)

Ideas borrowed from shape reconstruction and inflatable / garment design:

- **Adjoint gradients.** One extra sparse solve after each simulation gives how the score
  changes with every stitch's rest length (checked against finite differences, within a few
  percent). That points at which rounds need more or fewer stitches and which rounds should
  be taller.
- **Exact rounding.** Dynamic programming over whole stitch counts (each round at most
  doubles or halves the last) instead of rounding each round on its own.
- **Gradient-guided search ("inverse").** From the gradient, try whole-number patterns along
  the downhill direction, the 6 single-round changes predicted to help most, and taller
  stitch variants; keep the best, repeat until nothing helps.
- **Stitch heights.** Rounds may mix sc, hdc and dc in readable runs of at least 3
  (`--stitches mixed`).
- **Learned stand-in.** CMA-ES that asks a Gaussian process which of its candidates are
  worth simulating.
- **Fabric model and calibration.** Shear and bending springs, and `crochetgen calibrate` to
  fit them (with stretch, compression and row height) to measured test pieces.
- **Parallel search.** Independent candidates run on separate processor cores.

Average (geometric) of each method's score divided by the best any method found, 8 models:

| method | 80 simulations | 160 simulations |
|---|---|---|
| rule only | 2.25 | |
| CMA-ES after the rule | 1.42 | |
| CMA-ES with the learned stand-in | 1.35 | |
| gradient-guided search alone | 1.51 | 1.66 |
| combined (study 1) | 1.26 | **1.13** |
| combined + gradient-guided | 1.28 | |
| rule + count search | **1.16** | 1.14 |
| hybrid (rule, gradient-guided, count search, CMA-ES) | 1.26 | 1.16 |
| **three of them side by side, keep the best** | | **1.01** (worst 1.05) |

- The gradient-guided search is the fastest start: it reaches study 1's results in 20 to 50
  simulations instead of 80 (sphere 0.020 to 0.012, pear 0.042 to 0.023, flat ellipsoid
  0.102 to 0.062 in about 40), but then stalls, because whole-number counts make the
  surface it walks on jagged. It works best as the opening move of the hybrid.
- The learned stand-in helps CMA-ES (1.42 to 1.35) but not enough to beat count search.
- No single method wins everywhere, but each model is won by one of three different ones.
  Running combined, rule + count search and hybrid side by side on separate cores and
  keeping the best is within 5% of the best result on every model, at no extra waiting time
  on a 4-core machine.
- Taller stitches helped a little on the bean (0.0196 to 0.0179) and not elsewhere: they are
  an option (`--stitches mixed`), not the default.
- Best scores so far: sphere 0.0056, egg 0.0098, peanut 0.0051, lopsided 0.0054, bean
  0.0168, dented 0.0111, flat ellipsoid 0.0361, pear 0.0131.

Speed (pear, 591 stitches, 4 cores): the first version of the default search took 17 minutes.
Profiling showed the simulation itself was a minority of the time: tracing distance lines
(now vectorised, 20x faster), the round-spacing walk (now remembered between candidates),
the shape comparison (fewer alignment points, model samples made once) and, most of all,
worker processes started by forking, which on Linux inherited multithreaded maths libraries
and ran slower than one process. With fresh ("spawn") workers the same search, with the same
result (score 0.017), takes 1.5 minutes.

## Defaults chosen (`--effort`), as of v0.11 (Study 3 below has the changes)

| effort | start points | optimized | optimizers, simulations each |
|---|---|---|---|
| quick | 6 axis ends | best start point, rule only | 4-10 |
| normal (default) | 16 | best 2 start points; best even and best exact combination | combined, rule + count search, hybrid: 80 each |
| thorough | 32 | best 3 start points; best even and best exact combination | the same three, 160 each |

Pear on 4 cores: quick 10 s (score 0.041), normal 90 s (0.017). The optimizers run side by
side, so more cores means less waiting.

Caveat: this optimizes against the simulator. How well the simulator matches real crochet
still has to be measured on real test pieces.

# Study 3: the whole toy (December 2026)

The studies above looked at one piece at a time. This one asks how the finished toy compares with
the model, with every piece simulated, stuffed and sewn on (`crochetgen/finish3d.py`). The distance
is measured both ways, over the surface that can be seen, against the file's own shape. Two models
at 10 cm (one at 30 cm too), `--effort normal`, recommended yarn, the same 8-core computer (the
v0.12 times at 10 cm are from when it did nothing else; busy, it took up to twice as long):

| | stitches | pieces | time | mean distance | nine tenths within |
|---|---|---|---|---|---|
| cat (a downloaded model), v0.11 | 460 | 6 | 771 s | 1.4 mm | 2.7 mm |
| cat, v0.12 | 918 | 9 | 69 s | 0.9 mm | 1.7 mm |
| teddy (`examples/make_models.py`), v0.11 | 924 | 5 | 279 s | 2.6 mm | 5.8 mm |
| teddy, v0.12 | 1177 | 8 | 98 s | 0.6 mm | 1.3 mm |
| cat at 30 cm, v0.11 | 1056 | 9 | 465 s | 4.3 mm | 9.3 mm |
| cat at 30 cm, v0.12 | 2461 | 9 | 222 s | 2.4 mm | 5.1 mm |
| teddy, v0.12 (4 cores) | | 8 | 77 s | 0.7 mm | 1.6 mm |
| teddy, v0.13 (4 cores) | | 8 | 70 s | 0.5 mm | 1.1 mm |

What made the difference:

- **Solver.** L-BFGS with the factored stiffness matrix of the fabric as its first guess
  (Liu, Bouaziz and Kavan 2017): one simulation of these pieces takes 0.05 to 0.1 s
- **Searches that repeat themselves.** With counts in sixes there are few different patterns, and
  most proposals round to one that was simulated already. Those cost no simulation, so they did not
  count against the budget: 87 s went into 53 simulations that took 3 s. CMA-ES now stops after
  three generations without a new pattern
- **Bending.** Without it the same pattern settled in different shapes. With it, the pieces of both
  toys rest in a true minimum of the energy (the lowest eigenvalue of the Hessian is zero; on one
  leg it is slightly below)
- **Exact gradient.** The gradient for a round's width now counts all the springs that get longer
  with it (the diagonals and the bend, not only the stitches) and matches finite differences within
  about 2%. On these two toys the search found the same or equally good patterns without it
- **Counts in sixes.** Easier to read, but on the cat's body they were 2.5% off where exact counts
  are 1.8% off. They are now used only when they are at most 3% worse than the best exact counts
- **Fitting parts to the stuffed body.** Measured apart, every piece was within 0.3 to 0.9 mm of its
  own part of the model; in place, heads, legs and ears were 2 to 5 mm off. Choosing the sewing places
  on the simulated body and making each part as long as it has to be to reach it took the teddy from
  1.3 to 0.7 mm and the cat from 1.1 to 0.8 mm (this and below: against the prepared model)
- **Places nobody sees.** The body under a sewn-on part counts for a tenth in the score, and the neck
  stump is rounded off. The teddy's body went from a score of 0.019 to 0.015, the whole toy from 0.7 to 0.6 mm
- **More start points to the end.** The start point where the quick rule does best is not always the
  one where the optimizers do: normal now optimizes the best two, thorough three. The teddy's body
  came out between 0.015 and 0.018 depending on small changes elsewhere, and is now at 0.014; the
  cat's did not change. It costs the teddy about 20 seconds
- **Closing the end.** The search liked to leave 10 stitches in the last round where 6 fit: the
  spare fabric folded into a star. The last two rounds may now not be wider than the model there, and
  the last three never have more stitches than a flat circle has room for (6, 13, 19): where a body
  ends in a ridge, the model's own lines are longer than that. At 30 cm this took away the folds on
  the cat's chest at no cost; at 10 cm it cost the cat 0.06 mm

What is left: flat parts (a cat's tail, thin legs) round out when they are stuffed, which no stitch
count can prevent, and pointed ears come out round at three rounds tall. An arm that hangs down
along the body joins it at a slant, but rounds end straight across: the teddy's arms stick out about
10 degrees more than the model's. A box comes out round (4.4% off), as stuffing makes it.

At other sizes (`--effort quick`): teddy 0.5 mm at 6 cm and 1.8 mm at 25 cm (7.1 mm when its body was
still cut in two), cat 0.9 mm at 5 cm and 1.7 mm at 20 cm.

Defaults now: quick runs the rule and one optimizer (40 simulations) on the best start point; normal
runs three optimizers on the best two, for counts in sixes and exact counts alike;
thorough adds the relaxed search (`relax+counts`: round widths as fractions first, whole numbers
after), 240 simulations for each optimizer and the best three start points. It hardly pays: against the
prepared model, the teddy went from 0.5 mm (nine tenths within 1.3) in 95 s to 0.5 mm (1.1) in 332 s,
and the cat from 0.7 mm in 67 s to 0.8 mm in 225 s (it scores each piece a little better, not the
whole toy). What is left is in the shapes, not in the search.
