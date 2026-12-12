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

The window has three steps on the left.

**1. What do you want to make?**
- *A flat pattern from a picture*: for blankets, bags and pictures.
- *An amigurumi from a 3D model or a simple shape*: for stuffed toys.

**2. Settings** (the defaults are fine to start with)
- **Picture** or **Model**: click **Choose…** and pick the file. 3D models can be
  `.stl`, `.obj`, `.ply`, `.glb` or `.gltf`. Many free models are on sites like
  Thingiverse or Printables. For amigurumi you can also pick a **simple shape**
  (a ball, an egg, a cone…).
  A model doesn't need to be perfect: holes, gaps and overlapping parts (a head
  pushed into a body) are closed automatically, so you don't need a 3D program
  like Blender first. If a big part of the model was missing, the app fills it in
  as best it can and shows a message, because the shape there is a guess. Look at
  the comparison picture to check it.
- **Kind** (flat patterns): how the picture is crocheted. *Graphgan* has one
  square per stitch. *Corner to corner* is worked in small tiles from one corner.
  *Tapestry* carries the other colours inside the stitches. *Filet* is lace in one
  colour.
- **Size**: how wide the blanket, or how tall the toy, will be in centimetres.
- **Colours**: how many yarn colours to use. For 3D models, *As in the model* uses
  the model's own colours if it has any.
- **Picture is a** (pictures): *Drawing, cartoon or logo* gives every clearly
  different colour its own yarn, even a small one like a red cape or an eye, and keeps
  outlines crisp. *Photo or painting* spends the colours on shading instead and keeps
  soft edges soft. If a colour you expected is missing, try one more colour.
- **Edges** (graphgan only): *Smooth edges with taller and shorter stitches* works the
  rows in half double crochet (hdc). Along outlines, some stitches become a double
  crochet (dc, taller, marked with a small up triangle on the chart) or a single crochet
  (sc, shorter, down triangle), so curves and slopes look less like stairs. The row
  above always evens it out again, so the rows stay straight at the sides and every row
  has the same number of stitches. Measure your gauge in hdc for the right size.
- **Accuracy** (amigurumi): *Normal* takes a few minutes. *Best* can take much
  longer but tries harder to match the shape.
- **My yarns** (optional): a text file with the yarns you own, one per line, like
  `Cream #f5ecd7`. The app then only uses colours you have.
- **Gauge, My swatch** (optional): crochet a small square, count how many stitches
  and how many rows fit in 10 cm, tick the box and type the two numbers. Sizes will
  then match your own yarn and hook. Without it, a usual gauge is used.
- **Stitch names**: US (single crochet = sc) or UK (double crochet = dc).
- **I crochet**: right-handed or left-handed. This changes which way the rows are read.

**3. Make it**
Click **Make the pattern**. The bar moves while it works. You can leave the window
open and do something else; it won't freeze.

## Reading the result

On the right are three tabs:
- **Pattern**: the written pattern, round by round or row by row.
- **Pictures**: the chart (flat patterns), or the finished toy as the app expects it
  to look once stuffed. Big toys are made in **pieces** (body, head, arms, ears…).
  One picture shows where each piece is sewn on.
- **How close it is**: how closely the pattern matches your picture or model, how
  much of each colour you need, and any warnings.

Click **Open the PDF** to see a printable pattern. Click **Save all files…** to
keep everything (the PDF, the pattern text and all pictures) in a folder you choose.
Saving never overwrites an earlier pattern.

## If something goes wrong

- A message box explains what happened in plain words, for example that the model
  does not enclose any space (a flat sheet), or that the picture could not be read.
  Fix the file or pick another, and press the button again.
- The app remembers your settings for next time.
