# Crochet Pattern Maker: how to use it

Crochet Pattern Maker turns a **picture** into a flat pattern (a blanket, a bag or a
wall picture). It turns a **3D model** into an amigurumi pattern (a stuffed toy). You
don't need to know anything about computers to use it. You only install it once.

## Installing it

### On Windows

1. Double-click **Crochet-Pattern-Maker-Setup.exe**.
2. Windows may show a blue box saying "Windows protected your PC". The app is
   safe; Windows shows this box for any app that isn't from a big company. Click
   **More info**, then **Run anyway**.
3. Click **Next** a few times, then **Install**. You don't need an administrator
   password.
4. From now on, start it from the **Crochet Pattern Maker** icon on your desktop
   or in the Start menu.

### On a Mac (Apple Silicon, M1 or newer)

1. Double-click **Crochet-Pattern-Maker-Mac.dmg**. A small window opens.
2. Drag **Crochet Pattern Maker** onto the **Applications** folder in that window.
3. The first time only: open the app from Applications. The Mac will say it can't
   check the app. Click **Done**. Then open **System Settings → Privacy & Security**,
   scroll down, and click **Open Anyway** next to Crochet Pattern Maker. Confirm it.
4. After that, open it like any other app (from Launchpad or Applications).

## Making a pattern

Drop a picture or a 3D model into the window, or click **Open…**. The workspace
switches to the matching mode. To try it without a file, choose **2D Chart**
and **Try sample**, or **3D Amigurumi** and **Use a shape**.

Drag the preview to move a picture or turn a model. Scroll to zoom and double-click
to reset the view. The **Properties** panel on the right holds your settings. Click
a section heading to fold it away. Drag the divider to change the panel width or
press **F4** to hide or show the entire panel.

When you're ready, click **Make the pattern** or press **Ctrl+Enter**. The bar at
the bottom moves while the app is working. You can switch between **2D Chart** and **3D Amigurumi**
at any time, including while reviewing a model. Each keeps its latest result and
open tab for this session. You can paint a chart while a toy is being made.
Wait for one pattern to finish before starting another.

### Watching progress

The strip at the bottom shows the current step and elapsed time. If you move
to a different tab or workspace, click **Show progress** to return to the job.

- **2D Chart** has six steps. Once the colours and stitches are in place,
  **Chart preview** shows the grid while the app checks the instructions and
  writes the files. Steps can take different amounts of time.
- **3D Amigurumi** shows the toy being crocheted in **Watch it work**, round by round and
  piece by piece. The piece being made is orange, finished pieces are cream, and grey pieces
  are still to make. The app tests whole patterns and shows you the closest one so far. It is
  often faster than the picture. Pieces you haven't seen yet are then crocheted in the
  **Finished toy** tab. Click **Show the finished toy** there to skip to the end.
  The count shows how many shapes have been tested for the current piece.
  A search can finish before reaching the upper limit.

Watching uses little of your computer. The app draws less often when drawing is slow,
and not at all while you look at another tab. The pattern is the same either way.

### Chart settings

- **Technique** controls how the picture is crocheted. *Graphgan* has one
  square per stitch. *Corner to corner* is worked in small tiles from one corner.
  *Tapestry* carries the other colours inside the stitches. *Filet* is lace in one
  colour: the dark parts of a photo, or the lines of a drawing, become filled squares.
- Set **Width** in centimetres and **Max colours** to the most yarn colours you want to use.
- Under **Image type**, *See for itself* lets the app look at the picture and choose
  between the two types below. The report says which it took. If that is not the right one,
  choose it here. *Drawing, cartoon or logo* gives every clearly
  different colour its own yarn, even a small one like a red cape or an eye, draws lines
  evenly (thin ones too, one stitch wide) and keeps every colour inside its lines. The report tells how wide the lines are:
  when they come out much thicker than in the picture, or are left out because the chart is
  too small for them, a bigger piece or thinner yarn helps. *Photo or painting* follows the
  shading, in clean areas that are pleasant to work. If a colour you expected is missing,
  try one more colour.
- **Smooth edges with varying stitch heights** (graphgan only) works the
  rows in half double crochet (hdc). Along outlines, some stitches become a double
  crochet (dc, taller, marked with a small up triangle on the chart) or a single crochet
  (sc, shorter, down triangle), so curves and slopes look less like stairs. The row
  above always evens it out again, so the rows stay straight at the sides and every row
  has the same number of stitches. Measure your gauge in hdc for the right size.

### Editing a 2D chart

The finished chart opens in **Paint the chart**. Return to this tab whenever you
want to make changes.

1. Click a yarn. Its letter is the one in the pattern, and the bar below it shows how
   much of the chart it covers. **Add colour…** opens a colour wheel with common yarn
   shades, where you can also type a colour code and a name. For filet, choose a filled block or an
   open space. Right-click a stitch or use **Pick** to select its yarn.
2. Click or drag to paint stitches. Change **Brush** to paint a wider area, or
   use **Fill** to recolour a connected patch. Use **Undo** and **Redo** to
   step through your changes.
3. To trace a detail, turn on **Overlay original** or press **O**. Move the
   slider to adjust how much of the original picture shows through. Hold **Ctrl**
   and scroll to zoom in on a stitch. Click **Fit** to see the whole chart.

The instructions and yarn amounts update as you paint. **Chart**, **Open PDF**
and **Save all…** use the edited stitches. The original image overlay only
appears in the editor. Save your work before closing the app or regenerating
from the picture.

### Model settings

Choose **Model file** for `.stl`, `.obj`, `.ply`, `.glb`, `.gltf` or `.off` files.
Set **Longest side** in centimetres. Under **Colours**, *As in the model* uses the
model's own colours if it has any. The app can repair holes, gaps and overlapping
parts. If it had to guess a large missing area, it warns you. Inspect the comparison
before crocheting.

For a **Built-in shape**, set **Diameter** for a ball or both **Width** and **Height**
for an egg, oval, cone or cylinder.

- **Stitch size** controls how fine the crochet is. *Medium* suits most toys. The app
  looks at the size of the toy and at its thinnest part (a leg, a tail) and recommends a yarn
  and hook that give both enough stitches. *Small* follows the model more closely but is more
  work, and can mean working with thread. *Big* is quick to make, with less detail. When you
  choose your own yarn or hook in **Yarn & hook**, that decides the stitch size and this setting is
  switched off.
- **Accuracy** controls how many corrections the app tries on each piece. *Normal*
  takes a minute or two, longer for a bigger toy. *Thorough* takes a few minutes and is rarely visibly better.
- **Simulation** defaults to *Classic*. Choose *Yarn model* for the experimental
  pressure and fabric simulation. Start with *regular stuffing*. Choose *light*
  for less filling or *firm* for a fuller shape. Make a gauge swatch first.
  The report gives average and peak stretch in the spacing between stitches.
  If the fabric starts to gap while stuffing, add less filling and check the shape
  before sewing. These levels are estimates and depend on the yarn and filling.
- **Try short rows for bends** lets the app look for more places to add extra stitches
  on one side of a part. Where a leg, a tail or a neck clearly bends, the app already puts
  short rows on the outside of the bend. This experimental option takes longer and can make
  the instructions more involved. It is off by default. For a painted model, select *One colour* to use it.
- **Preparation** adapts 3D models for crochet. Models made for screens and 3D printers
  often come in loose or overlapping parts (paws floating
  just under the legs, a head pushed into a body) and have details far smaller than a
  stitch (fur, whiskers). Before the pattern is made, the app rebuilds the model the way it
  will be crocheted: loose parts are joined, parts too thin to crochet (under 6 stitches
  around) are made a little fuller, and tiny details are smoothed away. It also finds the
  legs, tail, ears and head to make as separate pieces. *Smooth tiny details* suits
  most models. *Keep every detail* keeps more of the shape (and can find a head on a
  neck). *Smooth strongly* keeps only the main shapes. *Off* uses the model exactly as it is.
- Unless preparation is off, the **Check the model** tab shows the
  model as it is next to how it will be crocheted, with each piece in its own colour. Press
  **Make pattern** to go on, or **Change settings** to try another
  preparation setting or size. The text below the picture says how big the stitches
  will be and about how many there are. If the thinnest part would get too few stitches to
  look right, it also says how big the toy should be instead.
- While an amigurumi is being made, the **Watch it work** tab shows the toy so far
  (simulated and stuffed), how many patterns
  have been tested and about how long is left. Drag the shapes to turn them. If the
  shape already looks good enough, press **Stop and keep closest**. The app
  finishes the patterns it is testing at that moment and gives you the closest one.
  The *Yarn & accuracy* tab then says that it was stopped early. A toy made in one
  piece shows your model on the left instead.

### Yarn & hook

Fill in what you have, and leave the rest on **Recommend for me**. The result then
tells you what to use and why.
- **Weight** is the thickness on the yarn label, like *DK* or *Worsted*. Many
  labels show it as a number from 0 to 7 inside a picture of a ball of yarn.
- **Fibre**: acrylic, cotton, wool, a blend, or a fluffy yarn like alpaca or mohair.
  Cotton gives crisp stitches but doesn't stretch, so gaps show sooner.
- **Strands**: how many strands of yarn you hold together. Two or three strands of
  thin yarn work up like one thicker yarn. If you leave it on *Recommend*, the app
  tells you when to double or triple your yarn.
- **Hook**: your hook size in mm. If the hook is too big for the yarn, the stitches
  leave gaps (in a toy the stuffing shows through), and the result warns you and
  says which hook to use instead. For toys the app picks a hook a few sizes smaller
  than the yarn label says, because toys need tight stitches.
- **Per ball** gives the weight and length of a ball or skein from the label.
  The app uses it to say how many balls to buy.
- For a more precise size, crochet a small square with your yarn and hook. Count how
  many stitches and rows fit in 10 cm, tick **Use my measured gauge** and enter both numbers.
  Without it, the app estimates the stitch size from the yarn and hook. Everyone
  crochets a little tighter or looser, so measuring makes the size exact.

### Yarn palette
- Tick **Only use yarn colours I have** and add your yarns with **Add colour…** (pick
  the colour and give it a name), or **Load a list…** from a text file with one yarn per
  line, like `Cream #f5ecd7`. The app then picks the best of your colours.
- The result also shows the **ideal colours** for the piece, how close your yarns come,
  and which one yarn to add (or which of your other yarns to use) for a closer match.
- Without your own list, the app chooses the ideal colours and names them (like
  *dusty blue (#7f9cb5)*) so you can look for them in a shop.

### Instructions

Set **Terminology** to US (single crochet = sc) or UK (double crochet = dc).
Choose right-handed or left-handed under **Hand** to change which way the rows are read.

## Reading the result

Use the tabs above the preview to switch views. **Source** or **Shape** takes you back
to the input.

- **Pattern** shows the instructions, round by round or row by row. Choose how you
  like to read them; every style says which colour to use on every line:
  - **Pattern book** (the usual choice) has short crochet words, a line for each
    colour and boxes to tick.
  - **Plain words** writes every round in whole sentences and shows what the piece
    should look like by then. It is the easiest one for beginners.
  - **Stitch map** draws every round as a strip of coloured boxes to follow.
  - **Follow along** opens in your web browser and shows one round at a time. It
    remembers where you were.
  - **Text** is plain text. Use the search field or press **Ctrl+F** to find a row.
    Press **Enter** for the next match.
- **Finished toy** shows how the toy should look when every piece is crocheted,
  stuffed and sewn on, next to your model. Drag to turn it. Slide towards **Separated** to see
  where each piece goes, and tick **Colour by piece** to tell them apart. Click
  **Watch it being made** to see every piece crocheted round by round. The
  line below says how far the finished toy is from the model on average.
- **Chart** shows a flat pattern. **Pictures** shows the views of a toy.
  When there are several pictures, choose one from the menu below the image.
  Click the zoom percentage for actual size or **Fit** to see the whole picture.
- **Yarn & accuracy** explains the yarn, strands and hook to use, how much of each
  colour to buy in metres, grams and balls, colour advice, how closely the pattern
  matches your picture or model, and any warnings.

Click **Open PDF** to see a printable pattern in the last of the first three
styles you chose. Click **Save all…** to keep everything (the PDF,
the page to follow along, the pattern text and all pictures) in a folder you choose.
To follow along on a phone or tablet, copy `follow-along.html` to it and open it there.
Saving never overwrites an earlier pattern. If you change the input or settings,
the export buttons keep using the last completed pattern until you make another one.

## If something goes wrong

- A message box explains what happened in plain words, for example that the model
  does not enclose any space (a flat sheet), or that the picture could not be read.
  Fix the file or pick another, and press the button again.
- The app remembers your settings for next time.
