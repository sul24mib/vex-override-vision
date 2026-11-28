#!/usr/bin/env python3
"""
Cleans the hand-corrected labels before training v2. Writes a CLEANED COPY; the originals are never changed.

Every picture started with v1's guesses pre-drawn, and a few wrong guesses stayed. This script applies the
decisions taken on 2026-11-03 after reviewing every flagged box (check_labels.py):

  1. delete boxes that are not an object (dots on a sign, cables, empty dark spots, specks at the edge)
  2. delete loader / goal parts that were labelled as pin halves (loader caps and bases, a goal's edge)
  3. relabel: blue pin halves that are really blue goals; one red half that is really a red toggle;
     in batch_4/cam3_01451 the whole loader was labelled "red goal" -> red loader, and its base box is deleted
  4. delete boxes smaller than 6 pixels (mis-clicks)
  5. add the missing PIN boxes: every coloured half must sit inside a pin box. Touching halves of a colour pair
     that exists (red/yellow, blue/yellow, red/blue, yellow/yellow) become one pin; a half whose other half is
     hidden gets a pin box of its own size.

Input:  <src>/batch_*/fixed_labels/*.txt     (the labels downloaded from Google Drive)
Output: <dst>/batch_*/labels/*.txt            (cleaned labels, same file names)
        <dst>/changes.csv                     (one line per change: picture, what, class, box)

Usage:
    python clean_labels.py labels_from_drive_2026-11-03/label_batches labels_clean_2026-11-03
"""
import csv
import glob
import os
import sys

CLASSES = ["yellow part", "blue part", "red part", "red goal", "blue goal", "robot", "person", "pin", "neutral goal",
           "cup", "red toggle", "blue toggle", "yellow toggle", "red loader", "blue loader"]
HALVES = {0, 1, 2}
PIN, BLUE_GOAL, RED_TOGGLE, RED_LOADER = 7, 4, 10, 13
PIN_PAIRS = {(0, 2), (0, 1), (1, 2), (0, 0)}  # red/yellow, blue/yellow, blue/red, yellow/yellow
W, H = 1280, 800

# (batch, picture, line number in the label file), decided by looking at each box
DELETE_NOT_AN_OBJECT = [
    ("batch_1", "cam3_08601", 5), ("batch_2", "cam3_08661", 8),                    # dots on a white sign
    ("batch_3", "cam3_07921", 0), ("batch_3", "cam3_07921", 1), ("batch_3", "cam3_07921", 2),
    ("batch_3", "cam3_07921", 3), ("batch_4", "cam3_08561", 8), ("batch_4", "cam3_08561", 9),
    ("batch_1", "cam2_04681", 3), ("batch_4", "cam2_08071", 7),                    # orange cable
    ("batch_2", "cam1_01531", 3), ("batch_2", "cam2_03721", 1), ("batch_4", "cam3_06571", 3),  # dark, nothing
    ("batch_4", "cam1_04451", 9), ("batch_4", "cam2_08071", 21),                   # specks at the edge
    ("batch_1", "cam0_01521", 0),                                                  # outside the field
    ("batch_1", "cam0_03091", 12), ("batch_1", "cam3_05351", 3),                   # thin red stripe on the wall top
    ("batch_1", "cam3_00121", 5), ("batch_2", "cam1_03611", 6), ("batch_4", "cam3_03461", 41),  # yellow: no object
]
DELETE_NOT_A_PIN_HALF = [
    ("batch_1", "cam0_00011", 3), ("batch_1", "cam0_04651", 4), ("batch_1", "cam0_04651", 8),  # loader caps / bases
    ("batch_1", "cam3_08601", 4),
    ("batch_1", "cam0_06391", 1), ("batch_1", "cam0_06391", 3),                    # edge of a blue goal under a pin
    ("batch_4", "cam3_01451", 1),                                                  # base of the red loader
]
RELABEL = {
    ("batch_1", "cam0_03091", 3): BLUE_GOAL, ("batch_3", "cam0_08481", 3): BLUE_GOAL,
    ("batch_4", "cam3_08561", 7): BLUE_GOAL, ("batch_1", "cam1_06611", 1): BLUE_GOAL,
    ("batch_2", "cam3_08831", 3): BLUE_GOAL,
    ("batch_1", "cam0_04651", 7): RED_TOGGLE,
    ("batch_4", "cam3_01451", 2): RED_LOADER,                                     # whole loader labelled red goal
}


def load(path):
    out = []
    for line in open(path):
        if line.strip():
            c, x, y, w, h = line.split()
            out.append([int(c), float(x), float(y), float(w), float(h)])
    return out


def corners(b):
    _, x, y, w, h = b
    return (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H


def inside(half, pin, slack=0.02):
    _, hx, hy, _, _ = half
    _, px, py, pw, ph = pin
    return abs(hx - px) <= pw / 2 + slack and abs(hy - py) <= ph / 2 + slack


def pin_around(boxes, pad=2):
    x0 = min(corners(b)[0] for b in boxes) - pad
    y0 = min(corners(b)[1] for b in boxes) - pad
    x1 = max(corners(b)[2] for b in boxes) + pad
    y1 = max(corners(b)[3] for b in boxes) + pad
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    return [PIN, (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H]


def add_missing_pins(boxes):
    pins = [b for b in boxes if b[0] == PIN]
    orphans = [b for b in boxes if b[0] in HALVES and not any(inside(b, p) for p in pins)]
    pairs = []
    for i, a in enumerate(orphans):
        for b in orphans[i + 1:]:
            if tuple(sorted((a[0], b[0]))) not in PIN_PAIRS:
                continue
            ax0, ay0, ax1, ay1 = corners(a)
            bx0, by0, bx1, by1 = corners(b)
            gap = max(max(ax0, bx0) - min(ax1, bx1), max(ay0, by0) - min(ay1, by1))
            size = min(((ax1 - ax0) * (ay1 - ay0)) ** 0.5, ((bx1 - bx0) * (by1 - by0)) ** 0.5)
            ratio = (ax1 - ax0) * (ay1 - ay0) / max(1e-6, (bx1 - bx0) * (by1 - by0))
            if gap <= 0.15 * size and 0.2 <= ratio <= 5:
                pairs.append((gap / size, id(a), id(b), a, b))
    used, new = set(), []
    for _, ia, ib, a, b in sorted(pairs, key=lambda t: t[0]):
        if ia not in used and ib not in used:
            used |= {ia, ib}
            new.append(pin_around([a, b]))
    new += [pin_around([h]) for h in orphans if id(h) not in used]
    return new


def main(src, dst):
    deletes = {k: "deleted: not an object" for k in DELETE_NOT_AN_OBJECT}
    deletes.update({k: "deleted: not a pin half" for k in DELETE_NOT_A_PIN_HALF})
    changes = []
    for path in sorted(glob.glob(f"{src}/batch_*/fixed_labels/*.txt")):
        batch, name = path.split("/")[-3], os.path.basename(path)[:-4]
        kept = []
        for i, b in enumerate(load(path)):
            key = (batch, name, i)
            if key in deletes:
                changes.append((batch, name, deletes[key], CLASSES[b[0]], b))
                continue
            if key in RELABEL:
                changes.append((batch, name, f"relabelled -> {CLASSES[RELABEL[key]]}", CLASSES[b[0]], b))
                b[0] = RELABEL[key]
            x0, y0, x1, y1 = corners(b)
            if x1 - x0 < 6 or y1 - y0 < 6:
                changes.append((batch, name, "deleted: under 6 pixels", CLASSES[b[0]], b))
                continue
            kept.append(b)
        for p in add_missing_pins(kept):
            changes.append((batch, name, "added: pin box", "pin", p))
            kept.append(p)
        os.makedirs(f"{dst}/{batch}/labels", exist_ok=True)
        with open(f"{dst}/{batch}/labels/{name}.txt", "w") as f:
            f.writelines(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n" for b in kept)
    with open(f"{dst}/changes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["batch", "picture", "change", "class before", "box (class x y w h)"])
        for batch, name, what, cls, b in changes:
            w.writerow([batch, name, what, cls, " ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in b)])
    kinds = {}
    for _, _, what, _, _ in changes:
        kinds[what] = kinds.get(what, 0) + 1
    print(f"{len(changes)} changes:")
    for k, n in sorted(kinds.items(), key=lambda t: -t[1]):
        print(f"  {n:4d}  {k}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
