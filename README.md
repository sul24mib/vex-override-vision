# VEX U Override: game-object detection (WPI MQP)

Camera perception for our VEX U robot: find pins, cups, goals, toggles, loaders, robots and people on the
**Override** field, from the robot's 4-camera rig (Arducam Camarray → Raspberry Pi 5 → NVIDIA Jetson AGX Orin).

Status (Nov 2026): detector **v2** (15 classes) is trained on 146 hand-corrected pictures and runs at 18 sets of
4 pictures per second on the Jetson with TensorRT. The 201 hand-labelled pictures are in [labelled/](labelled/).
v1 was trained on automatic labels only. SAM 3 was tested as an automatic labeller.

## Pipeline
```
field recording (4 cameras, 20 fps)
  -> tools/colour_labels.py     draft labels from colour + a SAM 2 floor mask (no training)
  -> tools/build_dataset.py     split by TIME into train / val / test (70 / 10 / 20 %)
  -> tools/yolo_speed.py        pick a model size that is fast enough on the Jetson
  -> tools/train_yolo.py        train YOLO11 + score on the test split          = detector v1
  -> tools/eval_v1.sh           re-test v1, then run the SAM 3 test
  -> tools/make_label_batches.py  choose 201 pictures for people to correct (4 batches)
  -> labelling/VEX_labelling.ipynb  Colab notebook the team uses to correct the boxes
  -> tools/check_labels.py      flag pictures that probably have a labelling mistake
  -> tools/clean_labels.py      apply the decisions on the flagged boxes, add missing pin boxes
  -> tools/build_v2_dataset.py  split the 201 pictures by time: 146 train / 20 val / 35 test
  -> tools/train_yolo.py        train v2 (15 classes)                           = detector v2
  -> tools/eval_v1_handtest.py  v1's honest score on the hand-labelled test pictures
  -> tools/add_missing_boxes.py add boxes the people missed, checked by eye     = labelled/override_v2b
  -> tools/boxes_to_outlines.py turn the boxes into outlines with SAM 2         = labelled/override_v2_seg
```
`tools/run_labels_train.sh` runs the first five steps in one go on the Jetson.

## Files
| File | What it does |
|---|---|
| `tools/colour_labels.py` | Draft YOLO labels: HSV colour ranges for pin parts, SAM 2 floor mask to drop things outside the field |
| `tools/build_dataset.py` | Builds the YOLO dataset, split by time so near-identical frames don't leak into the test set |
| `tools/yolo_speed.py` | Speed test of YOLO11 n / s / m, PyTorch vs TensorRT, on the Jetson |
| `tools/train_yolo.py` | Trains the chosen model and scores it on the test split |
| `tools/detect_photos.py` | Earlier test: YOLO-World (finds objects named in words, no training) on a folder of pictures |
| `tools/sam3_test.py` + `run_sam3_test.sh` | SAM 3 with text prompts ("yellow pin", "robot", "goal", ...): boxes, counts and time per picture |
| `tools/eval_v1.sh` | Re-evaluates v1 on the test split, then runs the SAM 3 test |
| `tools/make_label_batches.py` | Picks 141 test pictures (evenly over time) + 60 hard training pictures (where v1 is least sure), pre-draws v1's boxes, splits into 4 batches |
| `labelling/make_notebook.py` | Writes `VEX_labelling.ipynb`: a Colab notebook that reads a batch from a shared Google Drive, lets a person fix the boxes, and saves YOLO labels back after every picture |
| `tools/check_labels.py` | Counts boxes per class and flags likely mistakes (halves with no pin box, pin boxes with no half, tiny boxes) |
| `tools/clean_labels.py` | Writes a cleaned copy of the hand labels: deletes non-objects and mis-clicks, fixes classes, adds missing pin boxes |
| `tools/build_v2_dataset.py` | Builds the v2 dataset from the cleaned labels, split by time |
| `tools/eval_v1_handtest.py` | Scores v1 against the hand labels on the 141 test pictures (its 5 classes only) |
| `tools/add_missing_boxes.py` | Adds the boxes in `results/missing_boxes_checked.csv` (v2's guesses, checked by eye) to a copy of the labels |
| `tools/boxes_to_outlines.py` | Turns each hand box into an outline with SAM 2, for YOLO11-seg |
| `models/yolo11m_override_v1.pt` | The v1 detector (YOLO11m, 5 classes) |
| `models/yolo11m_override_v2.pt` | The v2 detector (YOLO11m, 15 classes) |
| `labelled/` | The 201 hand-labelled pictures, ready to train on. See [labelled/README.md](labelled/README.md) |
| `results/` | Scores, training curves and example pictures for v1 and v2, the SAM 3 test, label checks |

## Results so far

### Speed on the Jetson AGX Orin (sets of 4 camera pictures per second)
| Model | Image size | PyTorch | TensorRT FP16 |
|---|---|---|---|
| YOLO11n | 640 | 30.6 | 40.0 |
| YOLO11s | 640 | 22.6 | 26.7 |
| YOLO11s | 416 | | 38.6 |
| YOLO11m (v2) | 640 | 11.7 | 18.0 |
| YOLO11m (v2) | 416 | 21.4 | 28.5 |

The target is 10 field updates per second with room to spare (15 sets/s), so v2 with TensorRT FP16 at 640 px fits.
FP16 costs no accuracy (mAP50 0.762 vs 0.747). Only the detector is timed; capture and the Pi → Jetson link come on top.

### Detector v2
YOLO11m, 640 px, 15 classes, trained on 146 hand-corrected pictures (the 2026-11-03 cleaned labels), best of 97
epochs. Scored on 35 hand-labelled test pictures (`results/yolo_v2/`):

| Test split | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| all 15 classes | 0.747 | 0.374 | 0.781 | 0.754 |

Per class mAP50: yellow part 0.642, blue part 0.575, red part 0.644, red goal 0.934, blue goal 0.124, robot 0.221,
person 0.978, pin 0.701, neutral goal 0.972, cup 0.717, red / blue / yellow toggle 0.995 / 0.925 / 0.995,
red / blue loader 0.878 / 0.905.

**Limits:** the test pictures come from the same recording as the training pictures (same day, lighting and
camera positions), so these scores are optimistic. Classes with under ~15 test boxes (blue goal, robot, person,
the toggles, blue loader) are too few to trust. The real test is a new recording from a different camera angle.

### Detector v1
YOLO11m, 640 px, 5 classes, trained 60 epochs on the automatic (colour + SAM 2) labels; about 10 ms per picture on the Jetson.

| Test | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| Against automatic labels (not its real accuracy) | 0.650 | 0.522 | 0.542 | 0.707 |
| **Against the hand labels, 141 pictures (honest)** | **0.350** | **0.285** | 0.535 | 0.421 |

v1 misses pins in shadow, stacked pins, cups and robots, and its "red goal" / "blue goal" boxes often land on red
or blue pins close to the camera.

### v1 vs v2 on the same 35 test pictures (v1's 5 classes)
| Class | v1 mAP50 | v2 mAP50 |
|---|---|---|
| yellow part | 0.487 | 0.642 |
| blue part | 0.503 | 0.575 |
| red part | 0.466 | 0.644 |
| red goal | 0.167 | 0.934 |
| blue goal | 0.000 | 0.124 (2 boxes, too few to judge) |
| **mean** | **0.325** | **0.584** |

### SAM 3 as an automatic labeller
8 field pictures, text prompts, about 0.8 s per picture on the Jetson.
- Good: people (0.95+ confidence), many loose pins.
- Bad: calls pin stacks and goals "robot", puts "clear plastic cup" on many things that are not cups, found 0 goals.
- Conclusion: SAM 3 does not know VEX game pieces well enough to replace people; useful for people and as a rough first draft.

## Labelling rules (v2 class list, from the Override game manual v2.1)
15 classes: `yellow part, blue part, red part, red goal, blue goal, robot, person, pin, neutral goal, cup,
red toggle, blue toggle, yellow toggle, red loader, blue loader`.
- Box everything you can see. Each **pin** gets a pin box plus one box per visible coloured **half**
  (each half scores on its own; the pin box tells the robot which halves belong together, for picking).
- Stacks: goal, each cup, each pin and its visible halves get separate boxes; nothing that is hidden.
- **Toggle**: one box around the bar; class = colour of its top face (yellow over red = yellow, blue over yellow = blue, red over blue = red).
- Pieces inside a **loader** are boxed like any other piece, plus one box around the loader.

## Running
On the Jetson (Ultralytics must not install packages: it once upgraded numpy and broke other tools):
```bash
export YOLO_AUTOINSTALL=false
yolo predict model=models/yolo11m_override_v2.pt source=<pictures> conf=0.25   # run v2 on pictures
python tools/train_yolo.py "$PWD/labelled/override_v2b/data.yaml" --model yolo11m.pt \
    --epochs 150 --patience 40 --name v2b                # train on the hand labels (full path to data.yaml)
bash tools/run_labels_train.sh                       # v1: automatic labels -> dataset -> training -> test
python tools/sam3_test.py <pictures> --out results/sam3_test   # needs access to the gated SAM 3 weights
```
Model weights for SAM 2 / SAM 3 / YOLO base models are downloaded by Ultralytics and are not in this repository.
