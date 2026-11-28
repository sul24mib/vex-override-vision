#!/usr/bin/env python3
"""
Builds the YOLO dataset for detector v2 from the 201 hand-corrected, cleaned pictures (15 classes).

Split by TIME (frame number), like build_dataset.py, so near-identical neighbouring frames never end up on both
sides: the latest --test pictures are the test set, the --val pictures just before them pick the best epoch,
everything earlier trains. The test pictures are all from the manifest's "test" set (the last part of the
recording), so v1 can be scored on exactly the same pictures.

Input:
    <labels>/batch_*/labels/*.txt     cleaned labels (clean_labels.py)
    <images>/batch_*/images/*.jpg     the pictures (the batch folders downloaded from Google Drive)
    <manifest>                        manifest.csv (which pictures are "test" / "hard")
Output:
    <out>/images/{train,val,test}/*.jpg, <out>/labels/{train,val,test}/*.txt, <out>/data.yaml, <out>/split.csv

Usage:
    python build_v2_dataset.py labels_clean_2026-11-03 labels_from_drive_2026-11-03/label_batches \
        label_batches/manifest.csv override_v2 --test 35 --val 20 --path /home/vex-mqp/four_cores/datasets/override_v2
"""
import argparse
import csv
import glob
import os
import shutil

CLASSES = ["yellow part", "blue part", "red part", "red goal", "blue goal", "robot", "person", "pin", "neutral goal",
           "cup", "red toggle", "blue toggle", "yellow toggle", "red loader", "blue loader"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("images")
    ap.add_argument("manifest")
    ap.add_argument("out")
    ap.add_argument("--test", type=int, default=35)
    ap.add_argument("--val", type=int, default=20)
    ap.add_argument("--path", help="where the dataset will live (written into data.yaml); default: <out>")
    args = ap.parse_args()

    kind = {r["file"][:-4]: r["kind"] for r in csv.DictReader(open(args.manifest))}
    pics = []
    for path in glob.glob(f"{args.labels}/batch_*/labels/*.txt"):
        batch, name = path.split("/")[-3], os.path.basename(path)[:-4]
        pics.append((int(name.split("_")[1]), name, batch, path))
    pics.sort()                                                  # by frame number = by time
    test = [p for p in pics if kind.get(p[1]) == "test"][-args.test:]
    rest = [p for p in pics if p not in test]
    split = {p[1]: "test" for p in test}
    split.update({p[1]: "val" for p in rest[-args.val:]})
    split.update({p[1]: "train" for p in rest[:-args.val]})

    shutil.rmtree(args.out, ignore_errors=True)
    for s in ("train", "val", "test"):
        os.makedirs(f"{args.out}/images/{s}")
        os.makedirs(f"{args.out}/labels/{s}")
    rows = []
    for frame, name, batch, path in pics:
        s = split[name]
        shutil.copy(f"{args.images}/{batch}/images/{name}.jpg", f"{args.out}/images/{s}/{name}.jpg")
        shutil.copy(path, f"{args.out}/labels/{s}/{name}.txt")
        rows.append({"picture": name, "frame": frame, "split": s, "kind": kind.get(name, "?")})
    with open(f"{args.out}/data.yaml", "w") as f:
        f.write(f"path: {args.path or os.path.abspath(args.out)}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n")
        f.writelines(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
    with open(f"{args.out}/split.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for s in ("train", "val", "test"):
        frames = [r["frame"] for r in rows if r["split"] == s]
        print(f"{s:5s}: {len(frames):3d} pictures, frames {min(frames)}-{max(frames)}")


if __name__ == "__main__":
    main()
