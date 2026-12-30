# Making and refining patterns with an AI assistant (MCP)

The generator is good at the measurable part of an amigurumi pattern: splitting a model into
pieces, planning every round, and fitting the stitch counts by simulating the stuffed fabric. It
is not good at judgement calls that make a toy look right: an ear that should stay pointed
although the smoothed model is round, a muzzle that needs a few extra stitches on one side, where
the eyes go, an ear left unstuffed, a leg sewn a little higher. Those are small changes with a big
effect, and they are hard to program.

`crochetgen-mcp` is an [MCP](https://modelcontextprotocol.io) server. It lets an AI assistant
such as Claude make the pattern with the generator and then refine it the way a designer would:
look at pictures of the model and the simulated toy, change rounds, and see the result. **Every
change is simulated and scored again**, so the assistant (and you) can see what it did, compare it
with the model, and undo it.

It does the same for **pictures**: a colour chart (graphgan, C2C, tapestry, filet) made from the
picture, several sizes and colour counts compared, the details the chart lost found, and stitches
recoloured by hand.

## Install

```
pip install -e ".[mcp]"        # in this repository, or: pip install "crochetgen[mcp]"
```

This installs the `crochetgen-mcp` command. It talks MCP over standard input and output, so an
assistant on the same computer starts it itself.

**Claude Code**: `claude mcp add crochetgen -- crochetgen-mcp` (give the full path of
`crochetgen-mcp` in your virtual environment if it is not on your `PATH`, e.g.
`.venv/bin/crochetgen-mcp` or `.venv\Scripts\crochetgen-mcp.exe`).

**Claude Desktop**: Settings, Developer, Edit Config, then add the server to
`claude_desktop_config.json` and restart Claude:

```json
{
  "mcpServers": {
    "crochetgen": {
      "command": "/full/path/to/.venv/bin/crochetgen-mcp"
    }
  }
}
```

On Windows the command is like `C:\\Users\\you\\crochet\\.venv\\Scripts\\crochetgen-mcp.exe`.
`python -m crochetgen.mcp_server` works as the command too.

Then ask, for example: *"Make a 20 cm amigurumi pattern from C:\models\cat.glb. Keep the ears
pointed like in the model and mark where the eyes go."* or *"Make a 60 cm graphgan blanket chart
from C:\pictures\fox.png."*

## Asking for the whole job

The server tells the assistant to do the whole job itself: make the pattern, review it, look at
the pictures, fix what is off, check again and save, then say what it changed. Two built-in
prompts spell the loop out step by step; in apps that show MCP prompts (Claude Desktop: the **+**
menu, then the server's name; Claude Code: `/mcp__crochetgen__amigurumi_from_model`) pick one and
fill in the file:

- `amigurumi_from_model` (model path, length in cm, wishes): prepare and check the split, make
  the pattern, at least three rounds of review, look, fix and check, eyes marked, the pattern read
  through, saved next to the model
- `chart_from_picture` (picture path, width, technique, wishes): make a chart, try at least two
  other sizes or colour counts, pick the best, review it, fix lost details by hand, save

Two things to know:

- **The file must be on the computer the server runs on, given by its path.** A model or picture
  attached to the chat is seen by the assistant, but the server cannot open it. Give the path
  (*"the cat is at C:\models\cat.glb"*)
- **It takes a while.** Making a pattern is a minute or a few, and the assistant waits for it
  with `wait_for_pattern`; a thorough review loop takes a quarter of an hour or more

## The tools

For a 3D model:

| Tool | What it does |
| --- | --- |
| `prepare_model` | Step 1: rebuilds the model for crochet and splits it into pieces, without making the pattern yet (about half a minute). Lists the pieces (what each is, how many, what it is sewn onto, length, stitches around) and shows the model file, the rebuilt model (red where the file reaches further out: tips and ridges smoothing took away) and the pieces. Run it again with other settings if the split or smoothing is wrong |
| `make_pattern` | Step 2: makes the pattern from the prepared model, in the background (about a minute for an animal at `quick`, a few at `normal`) |
| `open_model` | Steps 1 and 2 in one go, without looking in between. Also reopens a saved session |
| `wait_for_pattern` | Waits for the generator and says how far it got: piece, simulations, closest score so far |
| `stop_generating` | Stops early and keeps the closest shapes found so far |
| `review` | What is most worth fixing, measured and ranked (pieces too short, too long, too narrow or too wide, far from the model in the finished toy, tips smoothed away, the generator's warnings), each with how to look at it and what may help; then what is not done yet (eyes marked, a look at the pictures, saving) |
| `overview` | The toy's size, stitch size, every piece with its score, and how close the finished toy is to the model |
| `show_rounds` | A table of one piece: each round's stitch count, how wide the model and the simulated piece are there (in stitches), how far the round sits out or in (mm), which way its stitches face, and the instructions |
| `show_pattern` | The written pattern of a piece or of the whole toy with the sewing instructions |
| `look` | A picture: the model as it was and as rebuilt for crochet; the finished toy against the model (optionally zoomed on some pieces); or one piece against its part of the model, coloured by how far it sits out (red) or in (blue), with round numbers and marks, for one or more versions. Views are turned a little to show depth, or straight on to judge symmetry |
| `edit_piece` | Changes a piece (see below), simulates it, and reports the score before and after, how the whole toy moved, and the rounds that moved most, with a before and after picture |
| `remake_piece` | Lets the generator make one piece again, with more effort or the other way of planning rounds (`geodesic`: the round search, which follows bent or lopsided parts more closely); marks, stuffing and seams stay. A new version, like an edit |
| `undo`, `use_version`, `history` | Every edit is a new version of the piece; go back and forth between them |
| `save` | Writes `pattern.txt`, `pattern.pdf` (`style`: `book`, `words` or `map`), `follow-along.html`, `report.txt`, the pictures, `changes.txt` (every change and what it did) and `session.json` |
| `check_pattern` | Checks that any written pattern adds up |

For a picture:

| Tool | What it does |
| --- | --- |
| `make_chart` | A chart and pattern from a picture: technique, width (cm or stitches), colours, drawing or photo style, smooth edges, smallest patch, yarn and hook. Each call is a new attempt and the earlier ones are kept. Returns the report (size, yarn to buy, colours, colour accuracy, how the lines came out) and the picture beside the chart |
| `review_chart` | What is most worth a closer look, measured: details the chart lost (an eye highlight, a nose: where, and in what colour), colour running across the picture's lines, the parts furthest from the picture's colours, single stitches of a colour, very big charts |
| `look_chart` | The whole chart beside the picture, or a part up close with every stitch lettered |
| `recolor_chart` | Recolours stitches by hand: single stitches, a rectangle, a patch, or one yarn everywhere, with a yarn of the chart or a new colour. Rows are counted from the bottom and stitches from the right, as numbered on the chart |
| `undo_chart`, `use_chart` | Undo a recolouring; take an earlier attempt back |
| `save_chart` | Writes `pattern.txt`, `pattern.pdf` (`style`: `book`, `words` or `map`), `follow-along.html`, `report.txt`, `chart.png` and `chart.svg` |

### Changes

`edit_piece` takes a list of changes, applied together (if any round would not add up, nothing
changes and the assistant is told which round is off):

- **count**: a new stitch count for one or more rounds. The round is edited with as few stitch
  changes as possible (an increase turned back into a single crochet, a decrease added...) and the
  round after it is reworked so it still adds up. `where` spreads the change around (default), puts
  it on the side of each round that faces a direction (`-y`, `-y down`: a muzzle, a belly), or in a
  stitch range, or re-plans the round where the model grows (`model`) or evenly (`even`). A
  direction stays on the same side of the piece although each round starts somewhere else
- **replace / insert / delete**: rounds written out, as a crocheter writes them
  (`R5: (sc 3, inc) x6 (30)`; `sc around`, `[30]` and `6 times` are understood)
- **note**: a note for the crocheter on a round
- **mark**: a named spot (eye, nose, safety eye 9 mm) at a round and stitch. It is written in the
  pattern and drawn in the pictures, and it stays at the same place on the piece when rounds are
  added or removed above it. `mirror` marks the mirror image too (the other eye): rounds cross a
  face at a slant, so the other eye is rarely on the same round
- **stuffing**: none, light, regular or firm for this piece (simulated too)
- **sew_at**: sew one copy of a part (the left ear, say) somewhere else on the piece it is sewn
  onto

### The score

Each piece is scored against its part of the model (lower is closer), and the finished toy (all
pieces simulated, stuffed and sewn on) is measured against the whole model in millimetres. A
deliberate change away from the model raises these numbers: a pointed ear is further from a
smoothed, rounded model ear. That is why the assistant also sees pictures, including the model
file as it was before it was rebuilt for crochet.

## On the cat

The cat model (20 cm, `prepare="some"`, normal effort) was opened through the tools: the
generator made it in 9 pieces in about three and a half minutes, 1.14 mm from the model on
average. Smoothing the model for crochet rounds its pointed ears into lumps, and the generator
faithfully made round ears and a round head. Then, looking at the pictures:

- **Ears** (piece F): rewritten as `sc 4 in magic ring`, `(sc, inc) x2`, `(sc 2, inc) x2`,
  `(sc 3, inc) x2`, `sc 10`, not stuffed. The increases stack into two corners, which makes a
  flat, pointed ear like the model file's. The seam keeps its 10 stitches, so the ear sews on
  where it was. Its score even improved (0.056 to 0.051)
- **Muzzle** (piece C): 3 more stitches on the side facing forward and down in rounds 6 to 9
  (`count`, `where: "-y down"`), taken out again under the chin in round 10. The head went from
  6% to 3% narrower than the model
- **Eyes**: marked at round 4, stitch 23, mirrored. The mirror image lands on round 3, stitch 5:
  rounds cross the face at a slant, so the eyes are on different rounds

Every edit took one to two seconds, simulation included. The whole toy stays 1.13 mm from the model.

![The finished toy as generated and after the changes](images/mcp-cat-head.png)

![The ear: the model file, the smoothed model, as generated and as changed](images/mcp-cat-ear.png)

Two of the tools came from this trial: putting shaping where the stitches face a direction (a
stitch range drifts, because each round starts a little further round than the one before) and
mirrored marks.

Later, with `prepare_model`, `review` and `remake_piece` (quick effort, a fresh start): the
review put the front legs first (19% narrower than the model). `remake_piece` with the round
search made them again in 20 seconds at 4% narrower, without touching the other pieces.

## For developers

- `crochetgen/studio.py`: the design session (`Studio`): versions per piece, the edits, the
  minimal stitch-count changes, marks anchored to the 3D surface, re-simulation and re-assembly,
  pictures, save and resume. It does not need MCP: `Studio.open(path, height_cm=20)` and its
  methods work from Python
- `crochetgen/draft3d.py`: the prepare step on its own (`prepare_file`): the rebuilt model, its
  pieces, what smoothing took away, and the picture; `Studio.from_draft` makes the pattern from it
- `crochetgen/chartstudio.py`: the same for 2D charts (`ChartStudio`): attempts, review,
  recolouring (through `recolor2d.Painter`) and saving
- `crochetgen/mcp_server.py`: the MCP tools and prompts around a `Studio` and a `ChartStudio` (MCP
  Python SDK 2), with the generator on a background thread
- `crochetgen/render3d.py`: `scene_image` draws rows of meshes in four views with labels that
  hide behind the surface, a scale bar and an axis key
