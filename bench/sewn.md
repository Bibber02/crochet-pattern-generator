# The toy as it is sewn (December 2026)

Question: the preview lines every part up with the model. How far from the model is the toy when the
pattern and its sewing instructions are followed to the letter, and what would bring it closer?

`python bench/sewnbench.py model.ply 15` simulates the body, sews every part on with its edge stitches at the
written pins, and lets it go where its stitches and stuffing push it. A part that is sewn on along a line can
swing; it is posed the way the preview shows. `lean` is how far a single crochet leans back, in stitch widths:
published advice for crocheters puts it between 0.2 and 0.5 for the usual (yarn over) single crochet.
Everything here is simulated; nothing has been crocheted.

Trial = `CROCHETGEN_TRIAL="wedge apart lean=0.25"` (see `src/crochetgen/trial.py`). Average distance in mm.

| toy | preview | as sewn, lean 0 | as sewn, lean 0.25 | trial, lean 0.25 |
|---|---|---|---|---|
| Little Fella, 28 cm | 2.3 | 3.3 | 5.2 | **2.5** |
| teddy, 15 cm | 1.1 | 2.0 | 2.6 | **1.5** |
| cat, 25 cm | 2.0 | 7.5 | 8.3 | **2.2** |
| bunny | 0.9 | 1.9 | 3.2 | **1.8** |
| dino | 1.5 | 2.6 | 2.8 | **1.1** |
| duck | 1.0 | 1.4 | 2.0 | **1.3** |
| elephant | 1.6 | 7.1 | 7.2 | **3.7** |
| giraffe | 0.8 | 8.2 | 10.7 | **4.9** |
| octopus | 0.3 | 2.2 | 2.4 | **1.1** |
| penguin | 1.3 | 1.7 | 2.4 | 2.4 |
| snowman | 0.7 | 0.7 | 2.0 | **0.6** |
| turtle | 1.1 | 1.2 | 1.7 | **1.2** |
| whale | 0.9 | 1.0 | 1.3 | **0.8** |

The toys from bunny down come from `bench/toys.py`, 18 cm along their longest side.

- A tube sewn on by a straight open end sticks straight out. Limbs that leave the body at an angle need a
  slanted end, and limbs that hang along it a flat seam. `grow3d.slanted_end` makes the part as always and then
  tries, in its last rounds, half double and double crochets on the long side, or one to three pairs of short
  rows. It simulates the part sewn on, sees which way it points, and corrects the last rounds up to five times.
- An earlier version cut the limb along the body and judged every plan sewn on. The numbers were nearly as good
  (2.7, 1.6 and 3.4 mm for the first three) but the toys looked worse: the counts of the whole part
  bent to make up for where it was sewn on (lumpy legs and tail, a tall tilted head). Hence the rule: only the
  last rounds may change.
- Taller stitches do better than short rows on thin limbs: one pair of short rows swings Little
  Fella's leg (10 stitches round) by about 40 degrees, 7 half doubles in each of its last two rounds by about 10.
- The slanted ends without an allowance for the lean (`wedge apart`), made without lean: 2.5, 1.5 and 2.3 mm.
- It depends on the lean. A pattern planned for 0.25 and made with 0, 0.15 or 0.35 comes to 4.4 / 3.3 / 3.6 mm
  (Little Fella), 2.1 / 1.7 / 2.6 (teddy) and 4.1 / 2.7 / 3.0 (cat). Someone whose stitches do not lean at all
  gets a slightly closer Little Fella from today's pattern (3.3). So the lean has to be measured on a swatch.
- One pattern for both of a pair (without `apart`), lean 0.25: 3.9, 1.8 and 2.3 mm. Little Fella's feet point
  the wrong way then; the cat and the teddy hardly suffer.

Also seen on the new toys:

- Elephant: one front leg was cut onto the second ear. `assembly3d.placements` leaves out parts that are sewn
  onto a copy, so the pattern says to make two front legs and tells where to sew only one.
- Flat parts are stuffed round: a duck's wing 0.6 cm thick comes out at 1.2 cm, a penguin's flipper 1.6 at 2.4.
- Sharp rims are lost: star and mushroom are 5.1 mm off in the preview already. The donut is refused.
- The first piece starts 4 to 5 mm beside the mirror plane on the teddy and the bunny, so the teddy's arms go on
  at rounds 17 and 14. On the other toys it is within 2 mm.
- `step=6` (all rounds multiples of 6) costs 0.0 mm on the teddy, 0.2 on the cat and 0.5 on Little Fella.
