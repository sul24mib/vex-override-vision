#!/usr/bin/env python3
"""
Adds boxes the hand labels missed, from a checked list. Writes a CLEANED COPY; the input labels are never changed.

The list (results/missing_boxes_checked.csv) holds one row per box: picture, class, x1 y1 x2 y2 (0-1) and why it
was added. Built on 2026-11-04: v2 was run on all 201 pictures; every box it was at least 50% sure of, with no box
of that class there in the hand labels, was looked at by eye, and only real objects were kept (90 of 117), plus the
big robot in front of camera 1 that was never boxed in 8 test pictures. Most are pin halves seen through the clear
half of a cup (visible by the team rule), halves and pins in piles, and cups lying on their side.

Input:  <src>/batch_*/labels/*.txt     (clean_labels.py output)
        <list>                          (picture, split, class, x1, y1, x2, y2, why)
Output: <dst>/batch_*/labels/*.txt     (same, with the boxes added)
        <dst>/changes.csv

Usage:
    python add_missing_boxes.py labels_clean_2026-11-03 vex-override-vision/results/missing_boxes_checked.csv \
        labels_clean_2026-11-04
"""
import csv
import glob
import os
import shutil
import sys

CLASSES = ["yellow part", "blue part", "red part", "red goal", "blue goal", "robot", "person", "pin", "neutral goal",
           "cup", "red toggle", "blue toggle", "yellow toggle", "red loader", "blue loader"]


def main():
    src, add_list, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("changes.csv"))
    paths = {os.path.basename(p)[:-4]: p for p in glob.glob(f"{dst}/batch_*/labels/*.txt")}
    rows = []
    for r in csv.DictReader(open(add_list)):
        x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
        with open(paths[r["picture"]], "a") as f:
            f.write(f"{CLASSES.index(r['class'])} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n")
        rows.append({"picture": r["picture"], "change": f"added {r['class']}", "box_x1y1x2y2": f"{x1} {y1} {x2} {y2}",
                     "why": r["why"]})
    with open(f"{dst}/changes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["picture", "change", "box_x1y1x2y2", "why"])
        w.writeheader()
        w.writerows(rows)
    print(f"added {len(rows)} boxes -> {dst}")


if __name__ == "__main__":
    main()
