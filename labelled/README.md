# Labelled data: 201 hand-corrected Override field pictures

201 pictures (1280 × 800) from one field recording with the robot's 4-camera rig, with every game object boxed
by hand. Detector v2 was trained on these pictures.

**How they were labelled (2026-10-28 to 11-02).** `tools/make_label_batches.py` picked 141 test pictures, spread
evenly over the recording, and 60 "hard" pictures where v1 was least sure. It pre-drew v1's boxes on each one and
split them into 4 batches. The team then corrected every picture in the Colab notebook
(`labelling/VEX_labelling.ipynb`), which saved the labels to the team's shared Google Drive folder
(`VEX_MQP/Vex_labelling/label_batches`). The rules are in the main [README](../README.md#labelling-rules-v2-class-list-from-the-override-game-manual-v21).

## 15 classes

| id | class | id | class | id | class |
|---|---|---|---|---|---|
| 0 | yellow part | 5 | robot | 10 | red toggle |
| 1 | blue part | 6 | person | 11 | blue toggle |
| 2 | red part | 7 | pin | 12 | yellow toggle |
| 3 | red goal | 8 | neutral goal | 13 | red loader |
| 4 | blue goal | 9 | cup | 14 | blue loader |

Labels are in YOLO format: one `.txt` per picture, one line per object, `class x_centre y_centre width height`
(0–1, relative to the picture). The outline dataset uses YOLO polygons instead: `class x1 y1 x2 y2 ...`.

## What's in each folder

| Folder | What it is |
|---|---|
| [override_v2b/](override_v2b/) | **Ready to train (boxes).** The latest labels. Split by time so near-identical frames never land on both sides: 146 train, 20 val, 35 test (the last part of the recording, frames 9341–9811). `split.csv` lists each picture's split |
| [override_v2_seg/](override_v2_seg/) | **Ready to train (outlines).** The same pictures and split, with each box turned into an outline by SAM 2 (`tools/boxes_to_outlines.py`) |
| [source/manifest.csv](source/manifest.csv) | Which batch each picture was in, whether it's a test or hard picture, camera and frame number |
| [source/hand_corrected/](source/hand_corrected/) | Exactly what the team saved from the notebook, one folder per batch, plus each batch's `save_log.csv`. `classes.txt` gives the class order |
| [source/cleaned_2026-11-03/](source/cleaned_2026-11-03/) | After `tools/clean_labels.py`: boxes that aren't objects deleted, wrong classes fixed, mis-clicks under 6 px removed, and the missing pin boxes added around pin halves. `changes.csv` lists every change. **The v2 model was trained on these labels** |
| [source/cleaned_2026-11-04/](source/cleaned_2026-11-04/) | The 11-03 labels plus 90 missed boxes found by checking v2's guesses by eye, and the big robot in front of camera 1 (`tools/add_missing_boxes.py`, list in `results/missing_boxes_checked.csv`). 37 pictures differ from 11-03. These are the labels in `override_v2b/` |
| [source/outlines_2026-11-04/](source/outlines_2026-11-04/) | Quality report for the outlines: `summary.txt` (how well each outline matches its box, per class) and `outlines.csv` (every object) |

The images in `override_v2b/` and `override_v2_seg/` are identical files, so git stores them only once.

## Training on it

Pass the **full** path to `data.yaml`. A relative path makes Ultralytics look in its own datasets folder instead.

```bash
export YOLO_AUTOINSTALL=false   # stops Ultralytics from changing installed packages

# boxes (how v2 was trained)
python tools/train_yolo.py "$PWD/labelled/override_v2b/data.yaml" --model yolo11m.pt \
    --epochs 150 --patience 40 --name v2b

# outlines
yolo segment train model=yolo11m-seg.pt data="$PWD/labelled/override_v2_seg/data.yaml" epochs=150 imgsz=640
```

## Rebuilding the exact v2 training set

v2 used the same pictures and split as `override_v2b/`, but the 11-03 labels:

```bash
cp -R labelled/override_v2b override_v2
for f in override_v2/labels/*/*.txt; do
    cp labelled/source/cleaned_2026-11-03/batch_*/labels/"$(basename "$f")" "$f"
done
```

## Limits

- All 201 pictures come from **one recording**: same day, lighting and camera positions. A model trained here
  will score lower on a new recording, especially from a different camera angle.
- Some classes have very few boxes (yellow toggle 24, person 37, robot 51, blue goal 54 across all 201
  pictures in `override_v2b/`), so their test scores are not reliable.
