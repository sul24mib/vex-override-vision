#!/usr/bin/env python3
"""
The honest score for detector v1: compares v1's boxes with the people-corrected boxes on the 141 TEST pictures.

v1 only knows 5 classes (yellow/blue/red part, red goal, blue goal), so only those boxes are kept from the hand
labels; the 10 newer classes (pin, cup, toggles, ...) are left out, otherwise v1 would be blamed for classes it
was never taught.

Steps:
  1. copy the 141 test pictures + their corrected labels (classes 0-4 only) into <out>/images|labels/test
  2. write <out>/data.yaml
  3. run Ultralytics validation: for every hand box, did v1 draw a matching box (same class, overlap >= 50%)?

Usage (any machine with Ultralytics; the Mac's "yolo" conda environment works):
    YOLO_AUTOINSTALL=false python eval_v1_handtest.py labels_from_drive_2026-11-03/label_batches \
        label_batches/manifest.csv models/yolo11m_override_v1.pt handtest_v1classes
"""
import csv
import glob
import os
import shutil
import sys

from ultralytics import YOLO

V1_NAMES = ["yellow part", "blue part", "red part", "red goal", "blue goal"]


def main(batches, manifest, weights, out, device="mps"):
    kind = {r["file"][:-4]: r["kind"] for r in csv.DictReader(open(manifest))}
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(f"{out}/images/test")
    os.makedirs(f"{out}/labels/test")
    n = 0
    for path in glob.glob(f"{batches}/batch_*/fixed_labels/*.txt"):
        name = os.path.basename(path)[:-4]
        if kind.get(name) != "test":
            continue
        batch = os.path.dirname(os.path.dirname(path))
        shutil.copy(f"{batch}/images/{name}.jpg", f"{out}/images/test/{name}.jpg")
        keep = [l for l in open(path) if l.strip() and int(l.split()[0]) < len(V1_NAMES)]
        open(f"{out}/labels/test/{name}.txt", "w").write("".join(keep))
        n += 1
    out = os.path.abspath(out)
    with open(f"{out}/data.yaml", "w") as f:
        f.write(f"path: {out}\ntrain: images/test\nval: images/test\ntest: images/test\nnames:\n")
        f.writelines(f"  {i}: {c}\n" for i, c in enumerate(V1_NAMES))

    model = YOLO(weights)
    r = model.val(data=f"{out}/data.yaml", split="test", device=device, imgsz=640, batch=8, plots=False,
                  verbose=False, project=out, name="val", exist_ok=True)
    print(f"HONEST TEST (hand labels, {n} pictures): mAP50 {r.box.map50:.3f}  mAP50-95 {r.box.map:.3f}  "
          f"precision {r.box.mp:.3f}  recall {r.box.mr:.3f}")
    for i, c in enumerate(r.box.ap_class_index):
        p, rc, ap50, _ = r.box.class_result(i)
        print(f"  {model.names[int(c)]:12s} mAP50 {ap50:.3f}  precision {p:.3f}  recall {rc:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
