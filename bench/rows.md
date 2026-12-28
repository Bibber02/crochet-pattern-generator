# Row by row, and whole parts (December 2026)

Question: the generator came close to the models on paper (a millimetre or two), and the toys still
looked wrong: an egg with arms and legs came out like a potato with its limbs cut in two, and a teddy
lost its ears. Would it be better to write the pattern row by row, the way a crocheter works?

![The model, the toy before and the toy now](../docs/images/before-after-row-by-row.jpg)

(Every piece has its own colour; the toys are simulated, stuffed and sewn together.)

## What was wrong

**The pieces were wrong before a single stitch was planned.** The model's surface was cut apart where a
limb meets the body. That leaves a body with craters and limbs with skirts, and a pattern made to match
those is lumpy however well it matches. Now (`crochetgen/parts3d.py`) the body is made whole first: the
limbs are taken away and the surface over each place is laid again, as evenly curved as the surface
around it. The limbs then end straight, where they touch that body.

**The search looked for the wrong thing.** It changed a finished pattern here and there, simulated it, and
kept whatever landed closest to the model, hundreds of times. An increase on one side and a decrease on
the other in round after round win it a tenth of a millimetre and make lumps.

## Row by row

`crochetgen/grow3d.py` writes each round from the one below it. The module's notes have the details:

1. The whole numbers of stitches for all rounds are chosen together: close to the model, with as few
   changes as possible, and changes that repeat evenly round the piece before ones that do not.
2. Every stitch remembers where on the model it sits. Shaping is spread evenly round the piece until the
   stitches have drifted too far from where the model wants them; only then does it go to one side.
3. A part that bends needs more rows on its outside. That adds up from round to round, and once it is two
   rows, a pair of short rows goes there. The stuffing straightens a part again, so on a bent tube one and a
   half to two times what the model says comes out best.
4. The piece is simulated 1 to 8 times, correcting how wide and how long to work.

## The same pieces, both ways

Both methods on the same clean pieces, normal effort. *Distance* is the score the search works on
(average distance from the model plus errors in size, % of the piece). *Lumpiness* is how far the
surface turns away from its own broad shape, in degrees. *Instructions* counts the separate things to read
(`sc 5`, `inc`, ...). *Simulations* is what takes the time.

| Piece | Distance: search | row by row | Lumpiness: search | row by row | Instructions: search | row by row | Simulations: search | row by row |
|---|---|---|---|---|---|---|---|---|
| Big egg toy: arm | 0.6 | 0.8 | 2.6 | 2.8 | 31 | 22 | 518 | 29 |
| Big egg toy: leg | 1.9 | 1.1 | 5.8 | 4.4 | 87 | 83 | 590 | 143 |
| Big egg toy: body | 1.0 | 1.7 | 2.6 | 1.3 | 252 | 166 | 1245 | 48 |
| Teddy: ear | 3.7 | 4.1 | 5.2 | 5.1 | 9 | 5 | 266 | 12 |
| Teddy: arm | 0.7 | 0.8 | 2.4 | 1.7 | 23 | 14 | 415 | 28 |
| Teddy: leg | 0.5 | 0.8 | 1.5 | 2.1 | 13 | 14 | 394 | 14 |
| Teddy: head | 0.8 | 1.3 | 3.0 | 2.6 | 67 | 33 | 848 | 31 |
| Teddy: body | 1.2 | 1.5 | 3.8 | 3.0 | 105 | 89 | 1028 | 32 |
| Small egg toy: arm | 0.6 | 0.8 | 2.2 | 2.1 | 16 | 14 | 404 | 12 |
| Small egg toy: leg | 0.5 | 0.5 | 1.7 | 1.8 | 20 | 16 | 378 | 20 |
| Small egg toy: body | 0.5 | 0.9 | 2.4 | 1.4 | 178 | 99 | 1178 | 16 |
| Cat: ear | 4.1 | 4.4 | 7.3 | 7.2 | 13 | 10 | 260 | 8 |
| Cat: leg (front) | 1.3 | 1.9 | 6.3 | 8.9 | 51 | 31 | 550 | 62 |
| Cat: leg (back) | 2.1 | 2.2 | 9.9 | 8.8 | 60 | 58 | 571 | 134 |
| Cat: tail | 1.1 | 1.2 | 5.4 | 5.5 | 100 | 82 | 609 | 144 |
| Cat: body | 1.2 | 1.2 | 7.4 | 5.8 | 189 | 238 | 1127 | 80 |

Row by row takes about a thirteenth of the simulations and a fifth fewer instructions. On the big, plain
bodies, where lumps show most, it is clearly smoother (1.3 degrees against 2.6, 1.4 against 2.4). **By the
bare distance the search still wins on most pieces**, by 0.2% of the piece's size on average and 0.7% on the
big egg: it keeps the egg a little flatter from front to back, at the price of the lumps in the picture. It
also does better on the cat's front legs. It is still there: `--method geodesic`.

## Whole toys

Normal effort, 4 cores. *Before* is the version of 27 December 2026; those runs shared the machine with other
work, so read the times as rough.

| Toy | Pieces before | now | Distance from the model before | now | Time before | now |
|---|---|---|---|---|---|---|
| Big egg toy, 28 cm | 9 | 5 | 2.6 mm | 2.4 mm | 612 s | 56 s |
| Teddy, 15 cm | 6 (no ears) | 8 | 0.9 mm | 1.1 mm | 106 s | 22 s |
| Cat, 25 cm | 8 (one ear) | 8 | 1.4 mm | 2.0 mm | 160 s | 36 s |
| Small egg toy, 20 cm | 5 | 5 | 0.7 mm | 1.1 mm | 143 s | 25 s |

So on three of the four the average distance is a few tenths of a millimetre larger, and the toys look much
better. The number to trust least is the one that was being optimised.

## What is still open

- These are simulations. Nothing here has been crocheted yet.
- Stuffing makes an oval body rounder: an egg that is flatter from front to back comes out 5 to 8% too
  narrow. The pattern cannot do much about that; lighter stuffing can.
- Very small parts (3 to 5 rounds, such as ears) come out as rounded cones, whatever the model says.
- Short rows leave small bumps where they turn, which is why an egg gets none.
