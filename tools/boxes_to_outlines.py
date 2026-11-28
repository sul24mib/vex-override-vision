#!/usr/bin/env python3
"""
Turns the hand-drawn boxes into outlines (YOLO segmentation labels) with SAM 2, so nobody has to trace them.

Each box is the hint: SAM 2 finds the object inside it and returns its exact shape. The shape's outline is
saved as a polygon, which is what YOLO11-seg trains on. Three fixes for what SAM 2 gets wrong (checked by eye on
the flagged test outlines, 2026-11-04):
  - a whole pin's outline also takes in the outlines of its two halves (SAM 2 often traces one colour only)
  - a cup gets several outlines (SAM 2 in three ways, SAM 3 with --sam3) and keeps the one that best fills its
    box; SAM sees the floor through the clear half, so any one way fails on some cups
  - a compact object cut into pieces by something in front (pin behind a loader band, a goal) keeps all its
    pieces, joined into one shape, instead of only the biggest Classes and file names stay the same, so
build_v2_dataset.py makes the same train / val / test split from these labels.

Every object is also checked, so people only need to look at the doubtful ones:
  empty      SAM 2 found nothing; the box itself is saved as a 4-corner outline
  tiny       the outline covers under 15% of its box (often a see-through cup half)
  pieces     the object came out in several pieces (partly hidden); only the biggest piece is kept
  mismatch   the box and the outline's own box overlap less than half (loose box, or SAM 2 took the wrong thing)

Input:
    <labels>/batch_*/labels/*.txt     cleaned box labels (clean_labels.py)
    <images>/batch_*/images/*.jpg     the pictures
Output:
    <out>/batch_*/labels/*.txt        outline labels: class x1 y1 x2 y2 ... (0-1, YOLO-seg format)
    <out>/outlines.csv                one line per object: sizes, how well box and outline agree, flag
    <out>/summary.txt                 totals, flags per class, how tight the boxes are

Usage (Mac or Jetson; sam2.1_b.pt downloads on first use; sam3.pt is on the Jetson):
    python boxes_to_outlines.py labels_clean_2026-11-04 labels_from_drive_2026-11-03/label_batches \
        labels_seg_2026-11-04 --sam sam2.1_b.pt --sam3 sam3.pt
"""
import argparse
import collections
import csv
import glob
import os
import statistics
import time

import cv2
import numpy as np
from ultralytics.models.sam import SAM2Predictor

CLASSES = ["yellow part", "blue part", "red part", "red goal", "blue goal", "robot", "person", "pin", "neutral goal",
           "cup", "red toggle", "blue toggle", "yellow toggle", "red loader", "blue loader"]
# objects whose shape has no holes or arms, so pieces cut apart by something in front can be joined into one
COMPACT = {"pin", "cup", "red goal", "blue goal", "neutral goal", "red toggle", "blue toggle", "yellow toggle",
           "red loader", "blue loader"}


def read_boxes(path, W, H):
    boxes = []
    for line in open(path):
        v = line.split()
        if v:
            c, x, y, w, h = int(v[0]), *map(float, v[1:5])
            boxes.append((c, [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]))
    return boxes


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def masks_of(r, H, W):
    return r.masks.data.cpu().numpy().astype(bool) if r.masks is not None else np.zeros((0, H, W), bool)


def sam_masks(predictor, boxes, H, W):
    """One mask per box, in box order. SAM 2 leaves out a box where it finds nothing, so then ask box by box."""
    masks = masks_of(predictor(bboxes=boxes)[0], H, W)
    if len(masks) != len(boxes):
        one = [masks_of(predictor(bboxes=[b])[0], H, W) for b in boxes]
        masks = np.array([m[0] if len(m) else np.zeros((H, W), bool) for m in one])
    return masks


def along(b):
    """Two points on the box's long middle line, at 30% and 70%: one in each half of a cup."""
    x1, y1, x2, y2 = b
    return ([[x1 + f * (x2 - x1), (y1 + y2) / 2] for f in (0.3, 0.7)] if x2 - x1 >= y2 - y1
            else [[(x1 + x2) / 2, y1 + f * (y2 - y1)] for f in (0.3, 0.7)])


def box_area(b, H, W, grow=0.0):
    x1, y1, x2, y2 = b
    gx, gy = grow * (x2 - x1), grow * (y2 - y1)
    r = np.zeros((H, W), bool)
    r[max(0, int(y1 - gy)):min(H, int(np.ceil(y2 + gy))), max(0, int(x1 - gx)):min(W, int(np.ceil(x2 + gx)))] = True
    return r


def best_cup_masks(predictor, sam3, picture, boxes, cups, masks, H, W):
    """Cups are half clear plastic, which SAM sees the floor through, and no single way of asking works for all of
    them (checked by eye on the 227 test cups, 2026-11-04). Each cup gets several outlines: SAM 2 with the box, with
    the box and a point in each half, SAM 2's three alternative outlines, and SAM 3 with the box when it is given.
    The one that best fills the hand box without spilling out of it is kept (its overlap with the box), then
    anything more than 8% past the box edge is trimmed. About half of the test cups looked right before, about 28
    of 32 after."""
    sub = [boxes[k] for k in cups]
    options = [[masks[k]] for k in cups]
    two = masks_of(predictor(bboxes=sub, points=[along(b) for b in sub], labels=[[1, 1]] * len(sub))[0], H, W)
    alt = masks_of(predictor(bboxes=sub, multimask_output=True)[0], H, W)
    n = len(alt) // len(sub) if len(alt) % len(sub) == 0 else 0
    for j in range(len(sub)):
        if len(two) == len(sub):
            options[j].append(two[j])
        options[j] += list(alt[n * j:n * (j + 1)])
    if sam3 is not None:
        sam3.set_image(picture)
        s3 = masks_of(sam3(bboxes=sub)[0], H, W)
        if len(s3) == len(sub):
            for j in range(len(sub)):
                options[j].append(s3[j])
    for j, k in enumerate(cups):
        inside = box_area(boxes[k], H, W)
        fit = lambda m: (m & inside).sum() / max((m | inside).sum(), 1)
        masks[k] = max(options[j], key=fit) & box_area(boxes[k], H, W, grow=0.08)


def merge_pin_halves(boxes, masks):
    """A pin's outline must cover both of its halves, but SAM 2 often traces only one colour. Adds the outlines of
    the halves whose centre lies inside the pin's box (the rule check_labels.py uses). Returns how many pins grew
    by more than 30%."""
    grew = 0
    for k, (c, b) in enumerate(boxes):
        if c != CLASSES.index("pin"):
            continue
        before = masks[k].sum()
        for j, (cj, bj) in enumerate(boxes):
            if CLASSES[cj] in ("yellow part", "blue part", "red part") \
                    and b[0] <= (bj[0] + bj[2]) / 2 <= b[2] and b[1] <= (bj[1] + bj[3]) / 2 <= b[3]:
                masks[k] |= masks[j]
        grew += masks[k].sum() > 1.3 * before
    return grew


def outline(mask, join_pieces=False):
    """The mask as one polygon, and the share of the mask its biggest piece holds. Usually the biggest piece;
    with join_pieces (compact objects: pins, cups, goals, loaders, toggles) all pieces bigger than 5% of the mask
    are joined into one shape (their convex hull), so an object cut in two by something in front stays whole."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None, 0.0
    areas = [cv2.contourArea(c) for c in cnts]
    kept = max(areas) / max(sum(areas), 1.0)
    big = [c for c, a in zip(cnts, areas) if a >= 0.05 * sum(areas)]
    if join_pieces and len(big) > 1:
        shape = cv2.convexHull(np.vstack(big))
    else:
        shape = cnts[int(np.argmax(areas))]
    poly = cv2.approxPolyDP(shape, 1.0, True).reshape(-1, 2)
    return (poly if len(poly) >= 3 else None), kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("images")
    ap.add_argument("out")
    ap.add_argument("--sam", default="sam2.1_b.pt")
    ap.add_argument("--sam3", help="sam3.pt: also try SAM 3 for cups (best on the Jetson's GPU)")
    args = ap.parse_args()

    predictor = SAM2Predictor(overrides=dict(model=args.sam, save=False, verbose=False))
    sam3 = None
    if args.sam3:
        from ultralytics.models.sam import SAM3Predictor
        sam3 = SAM3Predictor(overrides=dict(model=args.sam3, save=False, verbose=False, half=True))
    rows, t0, pins_grew = [], time.time(), 0
    files = sorted(glob.glob(f"{args.labels}/batch_*/labels/*.txt"))
    for k, path in enumerate(files, 1):
        batch, name = path.split("/")[-3], os.path.basename(path)[:-4]
        picture = f"{args.images}/{batch}/images/{name}.jpg"
        H, W = cv2.imread(picture).shape[:2]
        boxes = read_boxes(path, W, H)
        masks = []
        if boxes:
            predictor.set_image(picture)
            masks = sam_masks(predictor, [b for _, b in boxes], H, W)
            cups = [k for k, (c, _) in enumerate(boxes) if CLASSES[c] == "cup"]
            if cups:
                best_cup_masks(predictor, sam3, picture, [b for _, b in boxes], cups, masks, H, W)
            pins_grew += merge_pin_halves(boxes, masks)
        lines = []
        for i, (c, b) in enumerate(boxes):
            mask = masks[i]
            poly, kept = outline(mask, join_pieces=CLASSES[c] in COMPACT)
            box_px = (b[2] - b[0]) * (b[3] - b[1])
            flag, agree = "", 0.0
            if poly is None:
                flag = "empty"
                poly = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]])
            else:
                x, y, w, h = cv2.boundingRect(poly.astype(np.int32))
                agree = iou(b, [x, y, x + w, y + h])
                if mask.sum() < 0.15 * box_px:
                    flag = "tiny"
                elif kept < 0.8:
                    flag = "pieces"
                elif agree < 0.5:
                    flag = "mismatch"
            poly = np.clip(poly, 0, [W - 1, H - 1])
            lines.append(f"{c} " + " ".join(f"{px / W:.5f} {py / H:.5f}" for px, py in poly))
            rows.append({"batch": batch, "picture": name, "object": i, "class": CLASSES[c],
                         "box_px": round(box_px), "outline_px": int(mask.sum()), "points": len(poly),
                         "box_vs_outline": round(agree, 3), "flag": flag})
        os.makedirs(f"{args.out}/{batch}/labels", exist_ok=True)
        with open(f"{args.out}/{batch}/labels/{name}.txt", "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        if k % 20 == 0 or k == len(files):
            print(f"{k}/{len(files)} pictures, {time.time() - t0:.0f} s", flush=True)

    with open(f"{args.out}/outlines.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    flags = collections.Counter(r["flag"] or "ok" for r in rows)
    by_class = collections.defaultdict(collections.Counter)
    agree = collections.defaultdict(list)
    for r in rows:
        by_class[r["class"]][r["flag"] or "ok"] += 1
        if r["flag"] != "empty":
            agree[r["class"]].append(r["box_vs_outline"])
    out = [f"{len(files)} pictures, {len(rows)} objects, {time.time() - t0:.0f} s",
           "flags: " + ", ".join(f"{k} {v}" for k, v in flags.most_common()),
           f"pin outlines widened by more than 30% to cover both halves: {pins_grew}", "",
           "how well each hand box matches the box around its outline (1 = exactly; 0.5 = graded as correct):",
           f"{'class':14s} {'objects':>7s} {'median':>7s} {'under 0.5':>9s}   flags"]
    for c in CLASSES:
        if by_class[c]:
            a = agree[c]
            doubt = ", ".join(f"{k} {v}" for k, v in by_class[c].most_common() if k != "ok")
            out.append(f"{c:14s} {sum(by_class[c].values()):7d} {statistics.median(a) if a else 0:7.2f} "
                       f"{sum(x < 0.5 for x in a):9d}   {doubt}")
    allv = [x for v in agree.values() for x in v]
    out.append(f"{'all':14s} {len(rows):7d} {statistics.median(allv):7.2f} {sum(x < 0.5 for x in allv):9d}")
    open(f"{args.out}/summary.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
