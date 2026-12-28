# The toy as it is sewn (December 2026)

Question: the preview lines every part up with the model. How far from the model is the toy when the
pattern and its sewing instructions are followed to the letter, and what would bring it closer?

`python bench/sewnbench.py model.ply 15` simulates the body, sews every part on with its edge stitches at the
written pins, and lets it go where its stitches and stuffing push it. A part that is sewn on along a line can
swing; it is posed the way the preview shows. `lean` is how far a single crochet leans back, in stitch widths:
published advice for crocheters puts it between 0.2 and 0.5 for the usual (yarn over) single crochet.
Everything here is simulated; nothing has been crocheted.

Trial = `CROCHETGEN_TRIAL="slant sew apart lean=0.25"` (see `src/crochetgen/trial.py`). Average distance in mm.

| toy | preview | as sewn, lean 0 | as sewn, lean 0.25 | trial, lean 0.25 |
|---|---|---|---|---|
| Little Fella, 28 cm | 2.3 | 3.3 | 5.2 | **2.7** |
| teddy, 15 cm | 1.1 | 2.0 | 2.6 | **1.6** |
| cat, 25 cm | 2.0 | 7.5 | 8.3 | **3.4** |
| bunny | 0.9 | 1.9 | 3.2 | **1.8** |
| dino | 1.5 | 2.6 | 2.8 | **1.7** |
| duck | 1.0 | 1.4 | 2.0 | **1.4** |
| elephant | 1.6 | 7.1 | 7.2 | **4.6** |
| octopus | 0.3 | 2.2 | 2.4 | **0.9** |
| penguin | 1.3 | 1.7 | 2.4 | 2.3 |
| snowman | 0.7 | 0.7 | 2.0 | **0.6** |
| turtle | 1.1 | 1.2 | 1.7 | **1.2** |
| whale | 0.9 | 1.0 | 1.3 | stops with an error |
| giraffe | 0.8 | 8.2 | 10.7 | stops with an error |

The toys from bunny down come from `bench/toys.py`, 18 cm along their longest side.

- A tube sewn on by a straight open end sticks straight out. Limbs that leave the body at an angle need a
  slanted end (short rows), and limbs that hang along it a flat seam. Judging a part on its own does not show
  this, so the search never chose the short rows until parts were judged sewn on (`sew`).
- With the slanted ends and `sew` but no allowance for the lean, the three first toys come to 4.3, 2.3 and
  6.5 mm at lean 0.25, and to 2.6, 1.5 and 2.9 mm at lean 0.
- A pattern planned for lean 0.25 and made with 0.15 or 0.35 comes to 3.1 / 3.6 (Little Fella), 1.6 / 1.8
  (teddy) and 3.9 / 4.8 mm (cat); made with no lean at all, 3.9, 2.0 and 6.3 mm.
- One pattern for both of a pair (without `apart`), lean 0.25: 3.8, 2.6 and 2.7 mm.

Also seen on the new toys:

- Elephant: one front leg was cut onto the second ear. `assembly3d.placements` leaves out parts that are sewn
  onto a copy, so the pattern says to make two front legs and tells where to sew only one.
- Flat parts are stuffed round: a duck's wing 0.6 cm thick comes out at 1.2 cm, a penguin's flipper 1.6 at 2.4.
- Sharp rims are lost: star and mushroom are 5.1 mm off in the preview already. The donut is refused.
- The first piece starts 4 to 5 mm beside the mirror plane on the teddy and the bunny, so the teddy's arms go on
  at rounds 17 and 14. On the other toys it is within 2 mm.
- `step=6` (all rounds multiples of 6) costs 0.0 mm on the teddy, 0.2 on the cat and 0.5 on Little Fella.
