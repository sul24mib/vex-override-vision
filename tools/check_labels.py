#!/usr/bin/env python3
"""
Checks the hand-corrected labels from the Colab notebook: how many boxes of each class there are, and which
pictures probably have a labelling mistake, so people only re-check those instead of all of them.

Checks:
  halves with no pin box    a yellow/blue/red part whose centre is not inside any "pin" box
  pin box with no half      a "pin" box with no coloured half inside it
  tiny box                  a box under 6 pixels wide or tall (usually a mis-click)
  exact duplicate boxes     the same box saved twice

Input:
    <batches>/batch_*/fixed_labels/*.txt   the corrected YOLO labels (from Google Drive)
    <manifest>                             manifest.csv from make_label_batches.py (which pictures are test / hard)
Output: the report on screen.

Usage:
    python check_labels.py labels_from_drive_2026-11-03/label_batches label_batches/manifest.csv
"""
import collections
import csv
import glob
import os
import sys

CLASSES = ["yellow part", "blue part", "red part", "red goal", "blue goal", "robot", "person", "pin", "neutral goal",
           "cup", "red toggle", "blue toggle", "yellow toggle", "red loader", "blue loader"]
HALVES = {0, 1, 2}
PIN = 7
W, H = 1280, 800


def load(path):
    boxes = []
    for line in open(path):
        if line.strip():
            c, x, y, w, h = line.split()
            boxes.append((int(c), float(x), float(y), float(w), float(h)))
    return boxes


def inside(half, pin, slack=0.02):
    # the half's centre lies inside the pin box (a little slack, since boxes are drawn by hand)
    _, hx, hy, _, _ = half
    _, px, py, pw, ph = pin
    return abs(hx - px) <= pw / 2 + slack and abs(hy - py) <= ph / 2 + slack


def main(batches, manifest):
    kind = {r["file"][:-4]: r["kind"] for r in csv.DictReader(open(manifest))}
    counts = {"test": collections.Counter(), "hard": collections.Counter()}
    in_pictures, n_pictures = collections.Counter(), collections.Counter()
    flags, empty = collections.defaultdict(list), []
    for path in sorted(glob.glob(f"{batches}/batch_*/fixed_labels/*.txt")):
        name = os.path.basename(path)[:-4]
        where = f"{path.split('/')[-3]}/{name}"
        k = kind.get(name, "?")
        n_pictures[k] += 1
        boxes = load(path)
        if not boxes:
            empty.append(where)
        for c in {b[0] for b in boxes}:
            in_pictures[c] += 1
        for b in boxes:
            counts[k][b[0]] += 1
        pins = [b for b in boxes if b[0] == PIN]
        halves = [b for b in boxes if b[0] in HALVES]
        orphans = [h for h in halves if not any(inside(h, p) for p in pins)]
        lonely = [p for p in pins if not any(inside(h, p, 0) for h in halves)]
        tiny = [b for b in boxes if b[3] * W < 6 or b[4] * H < 6]
        keys = [(b[0],) + tuple(round(v, 3) for v in b[1:]) for b in boxes]
        dup = len(keys) - len(set(keys))
        for label, n in (("halves with no pin box", len(orphans)), ("pin box with no half inside", len(lonely)),
                         ("tiny box (under 6 px)", len(tiny)), ("exact duplicate boxes", dup)):
            if n:
                flags[label].append((where, n))

    print(f"pictures: {sum(n_pictures.values())} ({n_pictures['test']} test, {n_pictures['hard']} hard); "
          f"empty pictures: {len(empty)} {empty}")
    print(f"{'class':14s} {'boxes(test)':>11s} {'boxes(hard)':>11s} {'in #pictures':>12s}")
    for i, c in enumerate(CLASSES):
        print(f"{c:14s} {counts['test'][i]:11d} {counts['hard'][i]:11d} {in_pictures[i]:12d}")
    print("total boxes:", sum(counts["test"].values()) + sum(counts["hard"].values()))
    for label, found in flags.items():
        print(f"\n{label}: {len(found)} pictures, {sum(n for _, n in found)} boxes")
        print("   " + ", ".join(f"{p} ({n})" for p, n in sorted(found, key=lambda t: -t[1])))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
