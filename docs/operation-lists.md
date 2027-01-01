# Operation lists

An operation list says a part the way CAD does: as operations in order, each pushing a flat outline through, adding
material or cutting it away. The modeller *By operation list* (`plugins/modellers/operations.py`) fits a list's
numbers to the scan, builds the solid, and checks the two against each other. The code is `scandalous/cad/operations/`.

Why a list of operations and not a list of shapes: a list of shapes is never complete. A tray's wall, a lid step, a
U-shaped cable cut-out and a leaning face each needed code of their own in the description modeller. Here they are
the same operation with a different outline, and the fitter, the builder and the check do not know one from another.

## Where the list is

Beside the scan, as `NAME_operations.json` (for `NAME.scandalous`). Choose *By operation list* on the Settings window's
Components page and press Model.

- **No list yet:** the AI model writes one (`scandalous/cad/operations/author.py`). It is shown the scan in pictures
  with a millimetre grid in the list's frame (from above by height, see-through from the front and the side, and thin
  slices level and upright: `views.py`), the heights of the scan's flat faces, and the user's notes with their places.
  Its list is fitted and checked; what the check found goes back to it once, with its part drawn over the slices, and
  the better of the two lists is kept and saved. A list that cannot be read or built goes back once with the reason.
- **A list is there:** Model fits it again with no AI call, so a list edited by hand is used as it is. Delete the file
  to have it written afresh.
- **Update model**, or a note not yet answered: the AI rewrites the list with what the user said.

A note with a place counts as answered only when the operation the AI names for it lies within 3 mm of that place;
the AI's word alone is not taken. `make cad-regress` fits every scan that has a list (no AI call) and shows it in a
second table, next to the description modeller's row for the same scan.

## The frame

Millimetres and degrees. x and y run along the part's sides from the middle of its body, z is up from its underside.

The frame is kept in the list file as `part_frame` (its axes and origin in the board frame, and a mark of the points it was
found from). A list is only right in the frame it was written in, so a later fit takes the frame from the list and does
not work it out again; it is worked out afresh only when the scan's points have changed.

## Numbers

```json
"numbers": {"W": 89, "wall_t": {"value": 2, "least": 0.3}, "hole_d": {"value": 2.5, "from": "assumed"}}
```

| `from` | Meaning |
|---|---|
| `scan` (default) | Measured: the fitter may move it. `"fixed": true` holds it. |
| `user` | The user said it. It stays. |
| `assumed` | Nothing says it. It stays, and is reported as assumed. |

`least` and `most` bound a number. Wherever an operation takes a number it takes a value, a name, or a sum over names
with `+ - * /`, brackets and `min max abs sqrt tan radians`: `"T + wall_h - step_d"`, `"post_h / 2"`. So one number
can be shared (two cut-outs of one width) and one can follow from another (a hole half as deep as its post is tall).

Give starting values that are measured, not guessed. The fitter finds the nearest good answer: values a millimetre
off are pulled in, values several millimetres off can settle wrongly. No number moves more than 6 from its start.

## Operations

```json
{"name": "screw posts", "do": "add", "plane": "xy", "outline": {"circle": [0, 0, "post_d"]},
 "mirror": ["post_cx", "post_cy", "post_dx", "post_dy"], "from": "T", "to": "T + post_h"}
```

| Key | Meaning |
|---|---|
| `do` | `add` or `cut`. Operations apply in order. |
| `plane` | The plane the outline is drawn in, as (u, v): `xy` pushed along z, `yz` along x, `zx` along y, `xz` (seen from the front) along y. |
| `outline` | See below. |
| `from`, `to` | Where the push starts and ends, along the plane's normal. |
| `taper` | Degrees the outline narrows by as it goes (a leaning wall, a draft). Not for `xz`. |
| `mirror` | `[centre u, centre v, half spacing u, half spacing v]`: four copies. `at`: `[[u, v], ...]`: one copy at each. |
| `frame` | `[x, y, z, turn, tilt]`: the operation's own frame, turned about z and tilted about its own x. |
| `within` | A second outline, seen from above in the operation's frame, that the result is cut to. |
| `notes` | The user's notes this operation answers (kept; not acted on yet). |

## Outlines

| Outline | Values |
|---|---|
| `circle` | `[cu, cv, diameter]` |
| `rectangle` | `[cu, cv, w, h, corner radius]` |
| `u` | `[cu, bottom, width, top]`: a slot with a half round at the bottom, open towards `top` |
| `offset` | `[outline, d]`: another outline moved out by `d` (in by `-d`) |
| `points` | `[[u, v], ...]`: any closed outline |
| `traced` | `{"z": [lo, hi]}` (and `x`, `y`): the scan's own outline, seen square to the plane, of the points within those limits. For a shape no simple outline says. `"into": d` carries its lowest edge `d` further down, so a shape traced from just above what it stands on joins it. When the scan has its mesh, the outline is the closed mesh cut there (solid at any depth along the push, within the points those limits keep), so the shape is solid where a side was not scanned or runs into the rest of the part; without a mesh it is the outline the points themselves make. |

## What comes back

The fitted list, the solid, the grade every modeller is read by, and a check in both directions:

- **Not explained by the part**: places where the scan stands off the part, with where, how large, which side
  (outside: the part lacks material; inside: it has too much) and the operation next to it.
- **Open to view with no scan on it**: the part's surface that a scanner would have seen and did not: material the
  list has and the part does not. A scan taken from one side has much of this; a scan from all round should have none.
- **By operation**: how well the points next to each operation lie on it.

One percentage for the whole part hides a missing feature (a tray without its lid step still has 95% of its scan
within 0.3 mm), so read the places.

## Not there yet

Revolved shapes (domes, dimples), rounds and chamfers on edges, and patterns other than `mirror` and `at`. The AI
names what it had to leave out for these reasons, and the card beside the model lists it.
