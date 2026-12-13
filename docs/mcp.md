# Refining a pattern with an AI assistant (MCP)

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
pointed like in the model and mark where the eyes go."*

## The tools

| Tool | What it does |
| --- | --- |
| `open_model` | Runs the generator on a model file (length in cm, smoothing, effort, stitch size, yarn, hook, gauge, stuffing, terms). It works in the background: about a minute for an animal at `quick`, a few at `normal`. Also reopens a saved session |
| `wait_for_pattern` | Waits for the generator and says how far it got: piece, simulations, closest score so far |
| `stop_generating` | Stops early and keeps the closest shapes found so far |
| `overview` | The toy's size, stitch size, every piece with its score, and how close the finished toy is to the model |
| `show_rounds` | A table of one piece: each round's stitch count, how wide the model and the simulated piece are there (in stitches), how far the round sits out or in (mm), which way its stitches face, and the instructions |
| `show_pattern` | The written pattern of a piece or of the whole toy with the sewing instructions |
| `look` | A picture: the model as it was and as rebuilt for crochet; the finished toy against the model (optionally zoomed on some pieces); or one piece against its part of the model, coloured by how far it sits out (red) or in (blue), with round numbers and marks, for one or more versions. Views are turned a little to show depth, or straight on to judge symmetry |
| `edit_piece` | Changes a piece (see below), simulates it, and reports the score before and after, how the whole toy moved, and the rounds that moved most, with a before and after picture |
| `undo`, `use_version`, `history` | Every edit is a new version of the piece; go back and forth between them |
| `save` | Writes `pattern.txt`, `pattern.pdf`, `report.txt`, the pictures, `changes.txt` (every change and what it did) and `session.json` |
| `check_pattern` | Checks that any written pattern adds up |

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

## For developers

- `crochetgen/studio.py`: the design session (`Studio`): versions per piece, the edits, the
  minimal stitch-count changes, marks anchored to the 3D surface, re-simulation and re-assembly,
  pictures, save and resume. It does not need MCP: `Studio.open(path, height_cm=20)` and its
  methods work from Python
- `crochetgen/mcp_server.py`: the MCP tools around a `Studio` (MCP Python SDK 2), with the
  generator on a background thread
- `crochetgen/render3d.py`: `scene_image` draws rows of meshes in four views with labels that
  hide behind the surface, a scale bar and an axis key
