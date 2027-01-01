# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The AI model writes the operation list: it is shown the scan in pictures it can read sizes from, says the part as
operations with starting numbers, and the fitter, the builder and the check do the rest. The check's findings go back
to it once, drawn over the scan, and the better of the two lists is kept.

    write(P, said=..., provider=...)        a scan's points (board frame) -> the result of operations.model, with
                                            "answer" (what the model said beside the list) and "rounds"
    revise(ops, P, said, ...)               an existing list, changed by what the user says

The model is asked through scandalous.interfaces.provider, so nothing here knows a vendor. What it answers is checked
before it is used: a list that cannot be read or built goes back to it once with the reason."""
import json
import time

import numpy as np

from scandalous.cad.operations import views
from scandalous.cad.operations.oplist import normalise, values

ROUNDS = 2              # the list, then one revision with the check's findings
REPAIRS = 1             # times a list that cannot be used goes back with the reason
NEAR = 3.0              # mm: a note is answered by an operation whose surface is this near where the note is

_EXPR = {"type": "string"}
_LIMITS = {"type": "array", "description": "For a traced outline: which of the scan's points it is traced from, as "
           "limits; empty otherwise", "items": {
               "type": "object", "properties": {"axis": {"type": "string", "enum": ["x", "y", "z"]}, "lo": _EXPR, "hi": _EXPR},
               "required": ["axis", "lo", "hi"], "additionalProperties": False}}
SCHEMA = {
    "type": "object",
    "properties": {
        "seen": {"type": "string", "description": "Two or three sentences: what the object is and what it is made of"},
        "part": {"type": "string", "description": "A short name for the object, e.g. 'enclosure tray'"},
        "numbers": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "A short identifier: letters, digits and _, e.g. wall_t"},
                "value": {"type": "number", "description": "mm or degrees, read off the pictures as well as you can"},
                "source": {"type": "string", "enum": ["scan", "user", "assumed"],
                           "description": "scan = the scan shows it (the fitter refines it); user = the user said it; "
                                          "assumed = neither shows nor says it"},
                "least": {"type": "string", "description": "A lower bound when the number must not go below one "
                                                           "(a thickness: '0.4'); empty otherwise"}},
            "required": ["name", "value", "source", "least"], "additionalProperties": False}},
        "operations": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "What it is, in plain words: 'floor', 'screw posts'"},
                "do": {"type": "string", "enum": ["add", "cut"]},
                "plane": {"type": "string", "enum": ["xy", "yz", "xz"]},
                "outline": {"type": "string", "enum": ["circle", "rectangle", "u", "traced"]},
                "values": {"type": "array", "items": _EXPR, "description": "The outline's values, each a number, a "
                           "name or a sum over names; empty for traced"},
                "offset": {"type": "string", "description": "Moves the outline out by this much (in when negative): "
                           "'-wall_t' makes the inside of a wall from its outside; empty for none"},
                "limits": _LIMITS,
                "into": {"type": "string", "description": "For a traced outline that stands on something: how far its "
                         "lowest edge is carried down into it; empty otherwise"},
                "start": {"type": "string", "description": "Where the push starts, along the plane's third axis"},
                "end": {"type": "string", "description": "Where it ends"},
                "taper": {"type": "string", "description": "Degrees the outline narrows by on its way from start to end "
                          "(negative: it widens); empty for none. Not for plane xz"},
                "copies": {"type": "string", "enum": ["one", "mirror", "at"]},
                "places": {"type": "array", "items": _EXPR, "description": "mirror: [centre u, centre v, half spacing "
                           "u, half spacing v]. at: u, v of each copy, one after another. Empty for one"},
                "frame": {"type": "array", "items": _EXPR, "description": "Only for something that stands askew: [x, y, "
                          "z, turn about z, tilt about its own x] of the operation's own frame; empty otherwise"},
                "notes": {"type": "array", "items": {"type": "integer"},
                          "description": "Numbers of the user's notes this operation is the answer to"}},
            "required": ["name", "do", "plane", "outline", "values", "offset", "limits", "into", "start", "end", "taper",
                         "copies", "places", "frame", "notes"],
            "additionalProperties": False}},
        "whole_part_notes": {"type": "array", "items": {"type": "integer"},
                             "description": "Numbers of the user's notes about the whole part (no place) that this "
                                            "list takes into account"},
        "left_out": {"type": "array", "items": {"type": "string"},
                     "description": "What the part has that these operations cannot say, each in a few words"},
        "questions": {"type": "array", "description": "What you could not tell and the user should be asked", "items": {
            "type": "object",
            "properties": {"ask": {"type": "string"},
                           "at": {"type": "array", "items": {"type": "number"},
                                  "description": "[x, y, z] of the place it is about; empty = the whole part"}},
            "required": ["ask", "at"], "additionalProperties": False}},
    },
    "required": ["seen", "part", "numbers", "operations", "whole_part_notes", "left_out", "questions"],
    "additionalProperties": False,
}

GUIDE = """You are the modeller in a scan-to-CAD pipeline. A 3D scanner scanned a part lying on a board. You say the
part the way a person would model it in CAD: as operations in order, each pushing a flat outline through, adding
material or cutting it away. Code then fits every number you give to the scan, builds the solid and checks it against
the scan both ways. You decide WHAT the part is made of; the fitter makes the numbers exact.

The frame
Millimetres and degrees. x and y run along the part's sides from the middle of its body; z is up, and z = 0 is the
part's underside, which lay on the board and was never scanned. Every picture has a grid in this frame.

What you are shown
- The scan from above, coloured by height.
- The scan see-through from the front (x across, z up) and from the side (y across, z up).
- Thin slices of the scan: level ones (at one z, seen from above) and upright ones (at one y, and at one x). A wall
  shows as two lines, its outside and its inside: read its thickness and its lean off them. A slice shows only what
  is at that place: look at several before deciding what runs the whole length.
- The scan's extent, and the values of x, y and z at which it has flat faces square to that axis. A z listed there is
  the height of a level face (a floor, a rim, the top of a post): use these for heights, they are exact.
- The user's notes, if any, with where each is.
The scanner sees surfaces only, and not all of them: a deep hole's bottom, the underside, and faces hidden behind
others are missing. The scan is noisy by about 0.1 mm and has stray points.

Numbers
Give every size and place as a named number with a starting value read off the pictures and the listed faces. Be as
accurate as you can: the fitter moves each number by up to 6 from where you start it and finds the nearest fit, so a
start within about 1 mm is pulled in exactly and a start several millimetres off settles wrongly. Use the listed
faces for heights and the grid for everything else.
- source "scan": the scan shows it. Almost every number.
- source "user": the user gave it in a note. It is not fitted.
- source "assumed": neither the scan nor the user gives it (how deep a hole goes that the scanner could not see
  into). It is not fitted, and the user is told it is assumed.
Wherever a value is asked for you may write a number ("12.5"), a name ("wall_t"), or a sum over names with + - * / and
brackets ("T + wall_h - step_d", "post_h / 2", "-(wall_t - step_w)"). Use this:
- one number for sizes that are one size by design (four posts of one diameter, two cut-outs of one width);
- a relation where one thing follows from another (a hole "half as deep as the post": "post_h / 2");
- heights that stack ("T + wall_h"), so a floor getting thicker lifts what stands on it.
Give a part that is placed by design in the middle the value 0 as a plain "0", not as a number to fit. Give a number
for a centre only when the thing is visibly off the middle.

Operations, applied in order
- do: add or cut. The first adds.
- plane: where the outline is drawn, as (u, v), and the axis it is pushed along:
    xy: u = x, v = y, pushed along z (anything seen from above: a floor, a wall, a post, a pocket, a hole)
    yz: u = y, v = z, pushed along x (something cut through or standing across x: a cut-out in an end wall)
    xz: u = x, v = z, pushed along y (the same across y: a cut-out in a side wall)
- start, end: where the push starts and ends along that axis, as coordinates. Let a cut run past the surface it
  opens through by a millimetre or more ("T + wall_h + 1"), so it leaves no skin.
- taper: degrees the outline narrows by on its way from start to end. A wall that leans in towards the top, a draft
  angle. 0 or empty when the sides are square. Start it at what the upright slices show, or 0.
- outline:
    circle     values [cu, cv, diameter]
    rectangle  values [cu, cv, width along u, height along v, corner radius]
    u          values [cu, bottom, width, top]: a slot with a half-round end at v = bottom, open towards v = top. A
               cable cut-out in the top of a wall: plane yz or xz, bottom = the z of the lowest point of the round,
               top above the wall.
    traced     no values: the outline is traced from the scan itself, seen square to the plane, from the points
               within `limits` (e.g. axis z from "3" to "T - 3": a level band clear of the faces above and below).
               Use it for an outline no circle, rectangle or u says: a free curve, a profile. `into` carries it down
               into what it stands on.
- offset: the same outline moved out (in, when negative). The inside of a wall is its outside offset by "-wall_t":
  say a walled thing as add the outside, then cut the outside offset inward, from the floor's top to above the rim.
  A step or lip along a wall's top is another such cut with a smaller offset, from a little below the rim.
- copies: "mirror" places four copies at (centre u ± half spacing u, centre v ± half spacing v), with places
  [centre u, centre v, half spacing u, half spacing v], and the outline's own centre at 0, 0. "at" places one copy at
  each u, v listed. Use mirror for four alike in a rectangle (corner posts and their holes).
- frame: only for something that stands askew to the part's sides.

How to go about it
1. Decide what the part is, as a person would: "an open tray with a divider and four screw posts".
2. The body first, then what stands on it, then what is cut from it. A cut comes after what it cuts.
3. One operation for one thing a designer made. Do not split a wall into four sides, and do not approximate a round
   end with rectangles.
4. Look for what a first glance misses: a wall that leans (its two lines are not upright in the upright slices), a
   step along a rim (two listed faces a few millimetres apart near the top), a cut-out in a wall (a wall lower in one
   slice than in another), a hole down a post (a ring from above).
5. Read each number's start off the pictures. Check them against each other: outer width minus two wall thicknesses
   is the inner width you see.

The user's notes
The user has the part in their hands: what they say about it is true, even where the scan does not show it. Act on
every note: name it in the `notes` of the operation that answers it, and if a note gives a size, make that a "user"
number. A note with a place is counted as answered only if the operation you name for it is at that place. A note
about the whole part goes in whole_part_notes when your list takes it into account. If a note cannot be acted on
with these operations, say so in left_out.

What these operations cannot say yet
Rounds and chamfers on edges, domes and dimples, threads, text. Leave them out and name them in left_out; do not fake
them with other operations.

When you are shown your earlier list
You get the list with its fitted numbers, how well it matched, and what the check found:
- "not explained by the part ... outside the part by": scan points stand outside your model there. The part has
  material your list lacks: add the operation that is missing, or widen the one that is short.
- "not explained by the part ... inside the part by", and "open to view with no scan on it": your model has material
  there that the part lacks. Something needs cutting, or an operation is too large or in the wrong place. (A side
  the scanner never saw also shows as "no scan on it": judge by the pictures whether that side was scanned at all.)
Each line gives the place as (x, y, z), its size, and the operation it is next to.
You also get the slices again with your part's edge drawn in magenta over the scan's white points: where the magenta
leaves the white, your list is wrong. Change what these show to be wrong and keep what fits. If the fitted numbers
ran to the edge of their range or a feature settled in the wrong place, give a better start. Answer with the whole
list again, not a change to it."""


def _num(s):
    """A value as the model wrote it -> a number when it is one, else the expression."""
    s = str(s).strip()
    try:
        return float(s)
    except ValueError:
        return s


def to_list(answer):
    """The model's answer -> an operation list as scandalous.cad.operations reads it (not yet checked)."""
    numbers = {}
    for n in answer["numbers"]:
        numbers[n["name"]] = {"value": float(n["value"]), "from": n["source"]}
        if str(n.get("least", "")).strip():
            numbers[n["name"]]["least"] = float(_num(n["least"])) if isinstance(_num(n["least"]), float) else 0.0
    ops = []
    for o in answer["operations"]:
        limits = {m["axis"]: [_num(m["lo"]), _num(m["hi"])] for m in o["limits"]}
        if o["outline"] == "traced":
            if not limits:
                raise ValueError("%s: a traced outline needs limits that say which points it is traced from" % o["name"])
            outline = {"traced": dict(limits, **({"into": _num(o["into"])} if o["into"].strip() else {}))}
        else:
            outline = {o["outline"]: [_num(v) for v in o["values"]]}
            if o["offset"].strip():
                outline = {"offset": [outline, _num(o["offset"])]}
        op = {"name": o["name"], "do": o["do"], "plane": o["plane"], "outline": outline,
              "from": _num(o["start"]), "to": _num(o["end"])}
        if o["taper"].strip() and _num(o["taper"]) != 0.0:
            op["taper"] = _num(o["taper"])
        places = [_num(v) for v in o["places"]]
        if o["copies"] == "mirror":
            op["mirror"] = places
        elif o["copies"] == "at":
            if len(places) % 2 or not places:
                raise ValueError("%s: copies 'at' takes u, v of each copy: an even count of values" % o["name"])
            op["at"] = [places[i:i + 2] for i in range(0, len(places), 2)]
        if o["frame"]:
            op["frame"] = [_num(v) for v in o["frame"]]
        if o["notes"]:
            op["notes"] = [int(i) for i in o["notes"]]
        ops.append(op)
    return {"part": answer["part"], "numbers": numbers, "operations": ops,
            "notes": [int(i) for i in answer.get("whole_part_notes", [])]}


def note_lines(notes, to_part):
    """The user's notes as the writer reads them, with places in the list's frame. `notes`: scandalous.files.notes
    Notes; `to_part`: points in the scan's frame -> the list's frame. -> text | None."""
    lines = []
    for n in notes:
        if not n.said():
            continue
        where = "about the whole part"
        if n.region:
            q = to_part(np.asarray(n.region, float).reshape(-1, 3))
            where = "painted over x %.0f to %.0f, y %.0f to %.0f, z %.0f to %.0f" % tuple(np.ravel(np.stack([q.min(0), q.max(0)]).T))
        elif n.at is not None:
            where = "pinned at x %.0f, y %.0f, z %.0f" % tuple(to_part(np.asarray(n.at, float)[None])[0])
        lines.append('Note %d, %s. You asked "%s" The user answers: %s' % (n.id, where, n.text, n.said())
                     if n.kind == "question" else "Note %d, %s: %s" % (n.id, where, n.said()))
    return "\n".join(["The user's notes:"] + lines) if lines else None


def content(Q, said=None, earlier=None, problem=None):
    """What is sent: pictures and text, as Messages API content blocks. `said`: the user's notes and words as text.
    `earlier`: the result of an earlier list (with "built"), shown with the check's findings and the part drawn over
    the slices. `problem`: why the last answer could not be used, with that answer."""
    from scandalous.interfaces.provider import image_block
    blocks = []
    for caption, img in views.pictures(Q):
        blocks += [{"type": "text", "text": caption}, image_block(img)]
    text = [views.measured(Q)]
    if said:
        text.append(said)
    if earlier is not None:
        built = earlier["built"]
        for caption, img in views.pictures(Q, built, values(built)):
            blocks += [{"type": "text", "text": "Your earlier list over the scan. " + caption}, image_block(img)]
        text += ["Your earlier list, with the numbers as fitted (keep each operation's notes when you keep the operation):",
                 json.dumps({k: earlier["list"][k] for k in ("part", "numbers", "operations", "notes") if k in earlier["list"]}),
                 "What fitting and checking it gave:", earlier["summary"]]
        text.append("Revise the list where this shows it wrong or incomplete; keep what fits." if not earlier.get("words") else
                    "The user has seen this model and says what to change. They know the object: take what they say as "
                    "true and change what it calls for, keeping the rest.")
    if problem is not None:
        text += ["Your last answer could not be used:", problem[1], "It was:", problem[0], "Answer again with that put right."]
    blocks.append({"type": "text", "text": "\n\n".join(text)})
    return blocks


def ask(provider, blocks, record=None):
    """One request -> (the answer as a dict, the list made of it, already checked). Raises RuntimeError when the model
    could not be reached or refused, ValueError when what it answered cannot be used (with the answer's text as the
    error's second argument when there is one)."""
    entry = {"sent": blocks, "provider": provider.name, "model": provider.settings.get("model"), "candidates": []}
    if record is not None:
        record.append(entry)
    try:
        try:
            t0 = time.time()
            try:
                ans = provider.answer(blocks, schema=SCHEMA, system=GUIDE)
            finally:
                entry["seconds"] = round(time.time() - t0, 1)      # the wait for the model, whatever came of it
        except RuntimeError as exc:
            raise RuntimeError("%s: %s" % (provider.name, exc)) from exc
        entry.update(request_id=ans.request_id, stop_reason=ans.stop_reason, served_by=ans.served_by, usage=ans.usage,
                     thinking=ans.thinking)
        if ans.stop_reason not in ("end_turn", None):
            raise RuntimeError("did not finish the list (stop_reason=%r, request %s)" % (ans.stop_reason, ans.request_id))
        if ans.text is None:
            raise RuntimeError("No text in the model's answer (request %s)" % ans.request_id)
        entry["answer"] = ans.text
        try:
            answer = json.loads(ans.text)
            ops = normalise(to_list(answer))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("the list cannot be used: %s" % exc, ans.text) from exc
        entry["description"] = ops
        return answer, ops
    except Exception as exc:
        entry["error"] = "%s: %s" % (type(exc).__name__, exc.args[0] if exc.args else exc)
        raise


def _provider(provider):
    from scandalous.interfaces.provider import Provider, default_provider
    if provider is None:
        provider = default_provider()
    elif not isinstance(provider, Provider):
        provider = default_provider(provider)
    for need in ("pictures", "structured_output"):
        if not provider.capabilities.get(need, False):
            raise RuntimeError("writing the operation list needs a model provider with %s; '%s' has none" % (
                need.replace("_", " "), provider.name))
    return provider


def _fitted(provider, Q, P, said, earlier, record, log, mesh=None, frame=None):
    """Ask for a list and fit it; a list that cannot be read, fitted or built goes back once with the reason."""
    from scandalous.cad import operations as OP
    problem = None
    for attempt in range(REPAIRS + 1):
        try:
            answer, ops = ask(provider, content(Q, said, earlier, problem), record)
            log("Fitting its %d operations to the scan…" % len(ops["operations"]))
            r = OP.model(ops, P, log=None, keep_built=True, mesh=mesh, frame=frame)
        except ValueError as exc:
            if attempt == REPAIRS:
                raise ValueError(exc.args[0]) from exc
            problem = (exc.args[1] if len(exc.args) > 1 else json.dumps(ops), str(exc.args[0]))
            log("Its list could not be used (%s); asking again…" % exc.args[0])
            continue
        if record:
            record[-1].update(fit_seconds=r["seconds"], measured=r["summary"], grade={k: float(v) for k, v in r["grade"].items() if np.isscalar(v)})
        r["list"].update(seen=answer["seen"], left_out=list(answer["left_out"]), written_by=provider.name)
        return dict(r, answer={k: answer[k] for k in ("seen", "left_out", "questions")})


def score(r):
    """How good a result is, for choosing between two: the scan's share within 0.3 mm, less for each thing the check
    found (a model with a feature missing scores nearly as well on the share alone)."""
    c = r["check"]
    return r["grade"]["within2"] - 0.01 * min(len(c["unexplained"]) + len(c["unsupported"]), 20)


def write(P, said=None, provider=None, record=None, log=lambda m: None, rounds=ROUNDS, mesh=None, frame=None):
    """A scan's points P (board frame) -> the result of operations.model for the list the model wrote, with "answer"
    ({"seen", "left_out", "questions"}) and "rounds". `said`: the user's notes and words, as text. mesh: the scan's closed
    mesh (V, F) in the board frame, when it has one (operations.model)."""
    from scandalous.cad import operations as OP
    provider = _provider(provider)
    R, o = frame if frame is not None else OP.part_frame(P)
    Q = ((np.asarray(P, float) - o) @ R)[np.asarray(P)[:, 2] > OP.ABOVE]
    best, r = None, None
    for n in range(rounds):
        log("Looking at the scan and writing its operations…" if n == 0 else "Showing it what the check found…")
        r = _fitted(provider, Q, P, said, r, record, log, mesh, (R, o))
        if best is None or score(r) > score(best):
            best = r
        if not r["check"]["unexplained"] and not r["check"]["unsupported"] and not r["skipped"]:
            break                                                           # nothing left to show it
    return dict(best, rounds=n + 1)


def revise(ops, P, said, summary="", provider=None, record=None, log=lambda m: None, mesh=None, frame=None):
    """The user says what to change in a model made from a list; the model rewrites the list and it is fitted again.
    The user's word stands: the new result is returned even when it matches the scan less well. `ops`: the list as
    it was fitted; `summary`: what fitting and checking it gave, when that is known."""
    from scandalous.cad import operations as OP
    from scandalous.cad.operations import distance
    provider = _provider(provider)
    R, o = frame if frame is not None else OP.part_frame(P)
    Q = ((np.asarray(P, float) - o) @ R)[np.asarray(P)[:, 2] > OP.ABOVE]
    ops = normalise(ops)
    part_mesh = None if mesh is None else ((np.asarray(mesh[0], float) - o) @ R, np.asarray(mesh[1]))
    earlier = {"list": ops, "built": distance.resolve(ops, values(ops), Q, part_mesh), "summary": summary or "(not fitted here)",
               "words": True}
    log("Rewriting the operations with what you said…")
    return dict(_fitted(provider, Q, P, said, earlier, record, log, mesh, (R, o)), rounds=1)


def answered(ops, notes, to_part):
    """Which notes the list answers -> their ids. A note counts when an operation names it and, for a note with a
    place, that operation's surface is near the place: the model's word alone is not taken."""
    from scandalous.cad.operations import distance
    known = values(ops)
    by_note = {}
    for op in ops["operations"]:
        for i in op.get("notes", []):
            by_note.setdefault(i, []).append(op)
    out = []
    for n in notes:
        named = by_note.get(n.id)
        if not n.said():
            continue
        if not n.region and n.at is None:                                   # no place to check: the model's word
            if named or n.id in ops.get("notes", []):
                out.append(n.id)
            continue
        if not named:
            continue
        if n.region or n.at is not None:
            q = to_part(np.asarray(n.region if n.region else [n.at], float).reshape(-1, 3))
            if min(float(np.abs(distance.of_operation(op, known, q)).min()) for op in named) > NEAR:
                continue
        out.append(n.id)
    return out


__all__ = ["SCHEMA", "GUIDE", "to_list", "note_lines", "content", "ask", "write", "revise", "answered", "score"]
