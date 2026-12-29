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

The window has numbered steps on the left; the result appears on the right. Steps 3 to 5
are folded away with a one-line summary, because the app recommends everything in them for
you. Click a step's title to open it. The app follows your computer's light or dark setting.

**1. What would you like to make?**
- *Flat pattern*: a blanket or chart from a picture, for blankets, bags and pictures.
- *Amigurumi*: a toy from a 3D model or a simple shape, for stuffed toys.

**2. Your picture** or **Your model**
- **Picture** or **Model**: click **Browse…** and pick the file. A small preview of a picture
  appears under it. For amigurumi, choose **Start from** *3D model file* or *Simple shape* first.
  3D models can be
  `.stl`, `.obj`, `.ply`, `.glb` or `.gltf`. Many free models are on sites like
  Thingiverse or Printables. For amigurumi you can also pick a **simple shape**
  (a ball, an egg, a cone…).
  A model doesn't need to be perfect: holes, gaps and overlapping parts (a head
  pushed into a body) are closed automatically, so you don't need a 3D program
  like Blender first. If a big part of the model was missing, the app fills it in
  as best it can and shows a message, because the shape there is a guess. Look at
  the comparison picture to check it.
- **Technique** (flat patterns): how the picture is crocheted. *Graphgan* has one
  square per stitch. *Corner to corner* is worked in small tiles from one corner.
  *Tapestry* carries the other colours inside the stitches. *Filet* is lace in one
  colour: the dark parts of a photo, or the lines of a drawing, become filled squares.
- **Size**: how wide the blanket, or how tall the toy, will be in centimetres.
- **Colours**: the most yarn colours to use. For 3D models, *As in the model* uses
  the model's own colours if it has any.
- **Picture type** (pictures): a drawing and a photo are turned into stitches in different
  ways. With *See for itself* the app looks at the picture and chooses; the report says which
  it took. If that is not the right one, choose it here. *Drawing, cartoon or logo* gives every
  clearly different colour its own yarn, even a small one like a red cape or an eye, draws lines
  evenly (thin ones too, one stitch wide) and keeps every colour inside its lines. The report tells how wide the lines are:
  when they come out much thicker than in the picture, or are left out because the chart is
  too small for them, a bigger piece or thinner yarn helps. *Photo or painting* follows the
  shading, in clean areas that are pleasant to work. If a colour you expected is missing,
  try one more colour.
- **Edges** (graphgan only): *Smooth the edges* works the
  rows in half double crochet (hdc). Along outlines, some stitches become a double
  crochet (dc, taller, marked with a small up triangle on the chart) or a single crochet
  (sc, shorter, down triangle), so curves and slopes look less like stairs. The row
  above always evens it out again, so the rows stay straight at the sides and every row
  has the same number of stitches. Measure your gauge in hdc for the right size.
- **Stitch size** (amigurumi): how fine the crochet is. *Medium* suits most toys: the app
  looks at the size of the toy and at its thinnest part (a leg, a tail) and recommends a yarn
  and hook that give both enough stitches. *Small* follows the model more closely but is more
  work, and can mean working with thread. *Big* is quick to make, with less detail. When you
  choose your own yarn or hook in step 3, that decides the stitch size and this setting is
  switched off.
- **Accuracy** (amigurumi): how many corrections the app tries on each piece. *Normal*
  takes a minute or two, longer for a bigger toy. *Thorough* takes a few minutes and is rarely visibly better.
- **Simulation** (under **More options**) defaults to *Classic*. Choose *Yarn model* for the experimental
  pressure and fabric simulation. Start with *regular stuffing*. Choose *light*
  for less filling or *firm* for a fuller shape. Make a gauge swatch first.
  The report gives average and peak stretch in the spacing between stitches.
  If the fabric starts to gap while stuffing, add less filling and check the shape
  before sewing. These levels are estimates and depend on the yarn and filling.
- **Try short rows for bends** (under **More options**) lets the app look for more places to add extra stitches
  on one side of a part. Where a leg, a tail or a neck clearly bends, the app already puts short rows on
  the outside of the bend. This experimental option takes longer and can make the instructions more
  involved. It is off by default. For a painted model, select *One colour* to use it.
- **Prepare** (3D model files): models from the internet are made for screens
  and 3D printers, not yarn. They often come in loose or overlapping parts (paws floating
  just under the legs, a head pushed into a body) and have details far smaller than a
  stitch (fur, whiskers). Before the pattern is made, the app rebuilds the model the way it
  will be crocheted: loose parts are joined, parts too thin to crochet (under 6 stitches
  around) are made a little fuller, and tiny details are smoothed away. It also finds the
  legs, tail, ears and head to make as separate pieces. *Smooth away tiny details* suits
  most models. *Keep every detail* keeps more of the shape (and can find a head on a
  neck). *Smooth strongly* keeps only the main shapes. *Off* uses the model exactly as it is.
- After you press **Make the pattern** for a model file, the **Check the model** tab shows the
  model as it is next to how it will be crocheted, with each piece in its own colour. Press
  **Looks good: make the pattern** to go on, or **Change the settings** to try another
  Prepare setting or size. The text below the picture says how big the stitches
  will be and about how many there are. If the thinnest part would get too few stitches to
  look right, it also says how big the toy should be instead.
- While an amigurumi is being made, the **Watch it work** tab shows your model next to
  the closest crocheted shape found so far (simulated and stuffed), how many patterns
  have been tested and about how long is left. Drag the shapes to turn them. If the
  shape already looks good enough, press **Stop, this is good enough**: the app
  finishes the patterns it is testing at that moment and gives you the closest one.
  The *Yarn and accuracy* tab then says that it was stopped early. For a toy made in
  pieces, the left picture shows all the pieces, with the one being made right now in
  colour.

**3. Yarn and hook**

Fill in what you have, and leave the rest on **Recommend for me**. The result then
tells you what to use and why.
- **Thickness**: the thickness on the yarn label, like *DK* or *Worsted*. Many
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
- **One ball**: how much one ball or skein weighs and how long it is, from the label.
  The app uses it to say how many balls to buy.
- **I crocheted a test square and measured it** (optional): crochet a small square with
  your yarn and hook, count how many stitches and rows fit in 10 cm, tick this and type the
  two numbers.
  Without it, the app estimates the stitch size from the yarn and hook. Everyone
  crochets a little tighter or looser, so measuring makes the size exact.

**4. Your yarn colours**
- Tick **Only use yarn colours I have** and add your yarns with **Add colour…** (pick
  the colour and give it a name), or **Load a list…** from a text file with one yarn per
  line, like `Cream #f5ecd7`. The app then picks the best of your colours.
- The result also shows the **ideal colours** for the piece, how close your yarns come,
  and which one yarn to add (or which of your other yarns to use) for a closer match.
- Without your own list, the app chooses the ideal colours and names them (like
  *dusty blue (#7f9cb5)*) so you can look for them in a shop.

**5. Stitch names and hand**: US (single crochet = sc) or UK (double crochet = dc), and
whether you crochet right- or left-handed.
**I crochet**: right-handed or left-handed. This changes which way the rows are read.

**3. Make it**
Click **Make the pattern**. The bar moves while it works. You can leave the window
open and do something else; it won't freeze.

## Reading the result

On the right are these tabs:
- **Pattern**: the written pattern, round by round or row by row.
- **Finished toy** (3D models): how the toy should look when every piece is crocheted,
  stuffed and sewn on, next to your model. Drag to turn it. Slide **Pulled apart** to see
  where each piece goes, and tick **Give each piece its own colour** to tell them apart. The
  line below says how far the finished toy is from the model on average.
- **Paint the chart** (flat patterns): fine-tune the colours by hand, square by square. Pick a
  yarn in the row of colours, then click or drag over the chart (**Brush** makes the brush
  wider). **Fill a patch** recolours all the touching squares of one colour at once, **Pick a
  colour** (or a right-click) takes the colour of a square, and **Add colour…** paints with a
  yarn the chart did not have yet (filet has blocks and spaces only). **Undo** and **Redo**
  (Ctrl+Z, Ctrl+Y) step back and forth. Tick **Overlay the picture** (or press O) to lay
  your picture over the chart and compare the two; the slider next to it sets how strongly it
  shows, and the app remembers both. Hold Ctrl and scroll to zoom. The Pattern and Yarn tabs follow every change
  straight away; the chart pictures and the PDF are made again when you look at them, open
  the PDF or save. A colour you paint away completely is left out of the pattern, and the
  others are lettered again from A. The report says how many squares you recoloured.
- **Pictures**: the chart (flat patterns), or the finished toy as the app expects it
  to look once stuffed. Big toys are made in **pieces** (body, head, arms, ears…).
  One picture shows where each piece is sewn on.
- **Yarn and accuracy**: the yarn, strands and hook to use (and why), how much of each
  colour to buy in metres, grams and balls, colour advice, how closely the pattern
  matches your picture or model, and any warnings.

Click **Open the PDF** to see a printable pattern. Click **Save all files…** to
keep everything (the PDF, the pattern text and all pictures) in a folder you choose.
Saving never overwrites an earlier pattern.

## If something goes wrong

- A message box explains what happened in plain words, for example that the model
  does not enclose any space (a flat sheet), or that the picture could not be read.
  Fix the file or pick another, and press the button again.
- The app remembers your settings for next time.
