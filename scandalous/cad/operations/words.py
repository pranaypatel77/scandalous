# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""A fitted operation list in words for the person looking at the model: how well it matches, what to check, how it
is built, and how to change it. The numbers by name, and the check by operation, are in `summary` and in the file
saved beside the scan."""
from scandalous.cad.operations import outlines as O
from scandalous.cad.operations.distance import copies
from scandalous.cad.operations.oplist import names_in, number, values

MOST = 5                # places of each kind that are listed; the rest are counted


def outline_words(k):
    if k[0] == "circle":
        return "circle of diameter %.1f" % k[3]
    if k[0] == "rectangle":
        return "rectangle %.1f × %.1f" % (k[3], k[4]) + (", corners %.1f" % k[5] if k[5] > 0.05 else "")
    if k[0] == "u":
        return "U %.1f wide" % k[3]
    return "outline traced from the scan"


def operation_words(op, known):
    """One operation in a line: what is pushed through, how many times, how far, how much it leans."""
    try:
        what = outline_words(O.shape(op["outline"], known)[0])
    except ValueError:
        what = "outline traced from the scan"
    n = len(copies(op, known))
    if n > 1:
        what = "%d × %s" % (n, what)
    line = "%s%s: %s" % (op["name"], ", cut" if op["do"] == "cut" else "", what)
    if op["do"] == "add":                                           # a cut runs on past the part: its length says nothing
        line += ", %.1f %s" % (abs(number(op["to"], known) - number(op["from"], known)), "high" if op["plane"] == "xy" else "thick")
    lean = number(op.get("taper", 0.0), known)
    if abs(lean) > 0.05:
        line += ", leaning %.1f°" % abs(lean)
    return line


def _where(at):
    return "x %.0f, y %.0f, z %.0f" % tuple(at)


def to_check(r):
    """What a person should look at, the most telling first -> lines. Empty when there is nothing."""
    ops, c = r["list"], r["check"]
    lines = ["%s could not be built, so it is missing from the model." % s.split(" could not be built")[0] for s in r["skipped"]]
    for name, n in ops["numbers"].items():
        if n["from"] == "assumed":
            used = [op["name"] for op in ops["operations"] if name in names_in(op)]
            lines.append("%s = %g is assumed, not measured (used by: %s). If it is wrong, change it in the list." % (
                name, n["value"], ", ".join(used) or "nothing"))
    u = c["unexplained"]
    for p in u[:MOST]:
        size = " × ".join("%.0f" % v for v in p["size"])
        lines.append(("The scan stands %.1f mm outside the model next to %s, over %s mm (%s): something there is not "
                      "in the list." if p["side"] == "outside" else
                      "The model stands %.1f mm outside the scan next to %s, over %s mm (%s): it is too large there.")
                     % (p["by"], p["next_to"], size, _where(p["at"])))
    if len(u) > MOST:
        lines.append("And %d more places where the scan and the model differ." % (len(u) - MOST))
    v = c["unsupported"]
    for p in v[:MOST]:
        lines.append("%.0f mm² of %s is open to view but has no scan on it (%s): the part may have an opening there, "
                     "or that side was not scanned." % (p["area"], p["on"], _where(p["at"])))
    if len(v) > MOST:
        lines.append("And %d more patches with no scan on them." % (len(v) - MOST))
    return lines


def panel(r, list_file="the operation list"):
    """The text shown beside the model."""
    ops, g = r["list"], r["grade"]
    known = values(ops)
    out = [ops.get("part", "Part").capitalize(), ""]
    if ops.get("seen"):
        out += [ops["seen"], ""]
    out += ["%.0f%% of the scan is within 0.3 mm of this model; the typical miss is %.2f mm." % (100 * g["within2"], g["median"]),
            "", "TO CHECK"]
    check = to_check(r) + ["Not in the model, because these operations cannot say it yet: %s." % s for s in ops.get("left_out", [])]
    out += ["• " + s for s in check] or ["Nothing: the scan is explained everywhere, and the model has nothing the scan did not see."]
    out += ["", "HOW IT IS BUILT"]
    out += ["%d. %s" % (i + 1, operation_words(op, known)) for i, op in enumerate(ops["operations"])]
    out += ["", "TO CHANGE IT",
            "Say what is wrong in the box below, or paint a note on the model, and press Update model: the list is "
            "rewritten with it. Model fits the saved list again with no AI call; delete %s beside the scan to have it "
            "written afresh. Every fitted number is in the _cad.json file saved with the model." % list_file]
    return "\n".join(out)
