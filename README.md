# Bird or Not: Automated Tests for an Image Recognition Model

A project for testing the YOLO object detection model. The model looks at an image and answers one question: is there a bird in it? pytest compares the answer with the expected result, and a separate script calculates precision and recall across the whole image set.

## What is tested

- **Model:** [YOLO](https://docs.ultralytics.com/) by Ultralytics, weights file `yolo26n.pt`, pretrained on the 80 COCO classes.
- **Bird / not bird rule:** the answer is "bird" if at least one detected box meets both conditions:
  1. the class is `bird`;
  2. the confidence is at least **0.6**.
- If no box meets both conditions, or the model detects nothing, the answer is "not bird".
- The threshold can be passed as an argument: `is_a_bird(path, 0.8)`. The default, 0.6, is set at the top of `check_bird.py`.

## Project structure

```
bird_or_not/
├── check_bird.py              # is_a_bird(): image → True / False
├── metrics.py                 # TP / FP / TN / FN, precision and recall for a range of thresholds
├── try_robust.py              # draft: how answers change with darkening and blur
├── test_model/
│   └── test_bird_or_not.py    # parametrized test over all images
├── images/
│   ├── bird/                  # 35 images expected to be classified as "bird"
│   └── not_bird/              # 35 images expected to be classified as "not bird"
└── yolo26n.pt                 # model weights (downloaded on first run, not in the repository)
```

## Dataset and labels

The expected result is defined by the **folder**: every image in `images/bird/` should be recognized as a bird, and every image in `images/not_bird/` should not. To add a test case, put a `.jpg` image in the right folder. The test list is built from the folder contents, so no code changes are needed.

The set has 70 images, 35 in each folder.

| Group | Bird? | Examples | What it checks |
|---|---|---|---|
| Common birds | yes | woodpecker, great tit, pigeon, gull, chaffinch | baseline cases |
| Atypical birds | yes | penguin, toucan, pelican, crowned crane, guineafowl | unusual shapes and colors |
| Small or distant birds | yes | goldcrest, hummingbird, bird_far | small objects |
| Flocks | yes | gulls on a river, pigeons on a wall | many overlapping birds |
| Difficult scenes | yes | bird-night, bird_and_human, sparrow on a chair next to a hand | low light, other objects in the frame |
| Statues and figurines | no | stone, marble, bronze statues; wooden and ceramic figurines; origami | bird shape without a living bird |
| Feathers | no | feathers on sand, in water, in a forest | part of a bird |
| Shadows and silhouettes | no | bird shadow on a wall, vintage silhouette | outline only |
| Nests and eggs | no | empty nests, nests with eggs, quail eggs | bird context without a bird |
| Screens | no | phone screen, camera screen showing a birdhouse | image of an image |
| Drawings | no | owl drawing, bird drawings, paint_bird | drawn birds |
| Bird-related objects | no | birdhouse, empty cages | bird context without a bird |
| Other | no | airplane, butterfly, person in a bird costume, empty blue image | similar shapes, empty image |

**Requirement decision:** only a living bird counts as a bird. Drawings, statues, figurines, feathers, shadows, nests, eggs and images on screens are **not** birds.

### Image sources

All images are from [Pexels](https://www.pexels.com) and are used under the [Pexels License](https://www.pexels.com/license/). All images are resized to 800 px on the long side to keep the repository small. The resize changes some results; see [Robustness](#robustness).

## Setup and usage

Requires Python 3.10+.

```bash
python3 -m pip install ultralytics pytest
```

Run the tests:

```bash
python3 -m pytest -v --tb=short
```

Run a single test by image name:

```bash
python3 -m pytest -v -k penguin
```

Calculate metrics for thresholds 0.1 to 0.9:

```bash
python3 metrics.py
```

## Results

70 images, threshold 0.6: **57 passed, 13 failed.**

| | Model: "bird" | Model: "not bird" |
|---|---|---|
| **Bird present** | TP = 26 | FN = 9 |
| **No bird** | FP = 4 | TN = 31 |

- **Precision = 0.87:** 26 of 30 "bird" answers were correct.
- **Recall = 0.74:** 26 of 35 actual birds were found.

### Model errors found

Missed birds (FN):

| Image | Model output | Likely cause |
|---|---|---|
| sparrow_hand | `car 0.88`, `person 0.70`, no bird | small bird, large sharp objects in the background |
| java_sparrow | no detections | — |
| pigeons_wall | `bird` ×4, 0.30–0.41 | birds overlap, low confidence in each |
| toucan | `bird 0.44` | unusual shape |
| warbler | `bird 0.47` | small bird |
| dunnock | `bird 0.48` | small bird |
| goldcrest | `bird 0.57` | small bird |
| budgie | `bird 0.57` | — |
| bird_far | `bird 0.59` | small bird far from the camera |

False birds (FP):

| Image | Model output |
|---|---|
| feather_sand | `bird 0.75` |
| feather_forest | `bird 0.71` |
| statue_eagle | `bird 0.68` |
| statue_bronze_crane | `bird 0.60` |

Feathers and statues are detected as birds with confidence above most real birds. No threshold can separate them: these are limitations of the model, not of the threshold.

### Threshold sweep

The same 70 images, evaluated at thresholds from 0.1 to 0.9. F1 = 2 × precision × recall / (precision + recall).

| Threshold | TP | FP | TN | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 0.1–0.3 | 33 | 7 | 28 | 2 | 0.83 | 0.94 | 0.88 |
| **0.4** | **33** | **5** | **30** | **2** | **0.87** | **0.94** | **0.90** |
| 0.5 | 29 | 5 | 30 | 6 | 0.85 | 0.83 | 0.84 |
| 0.6 | 26 | 4 | 31 | 9 | 0.87 | 0.74 | 0.80 |
| 0.7 | 24 | 2 | 33 | 11 | 0.92 | 0.69 | 0.79 |
| 0.8 | 21 | 0 | 35 | 14 | 1.00 | 0.60 | 0.75 |
| 0.9 | 3 | 0 | 35 | 32 | 1.00 | 0.09 | 0.16 |

- **0.4 gives the best balance:** recall 0.94 at the same precision as 0.6.
- **Above 0.6** precision grows only slowly, while recall drops fast.
- **0.8** is the only threshold without false positives, but it misses 40% of birds.
- On the earlier 10-image set, 0.6–0.7 looked best. The larger set changed the conclusion.

**Threshold decision:** the default stays at 0.6 for now. The sweep shows that 0.4 is a better choice if missing a bird costs more than a false alarm. The final choice depends on the product requirement, not on the test results alone.

**Note on low thresholds:** YOLO discards boxes with confidence below 0.25 by default (the `conf` argument of the model call). Thresholds 0.1 and 0.2 therefore give the same result as 0.25, and the sweep says nothing about the 0.1–0.25 range.

### Robustness

A robust model should give the same answer after small changes to the image that do not change its content.

**Resolution.** Resizing the images to 800 px changed several answers:

| Image | Original size | 800 px |
|---|---|---|
| dunnock | `bird 0.67` | `bird 0.48`, now FN |
| warbler | `bird 0.67` | `bird 0.47`, now FN |
| java_sparrow | `bird 0.32` | no detections |
| bird_far | `kite 0.65`, no bird | `bird 0.59` |
| statue_eagle | `bird 0.54` | `bird 0.68`, now FP |
| statue_bronze_crane | `bird 0.73` | `bird 0.60` |

Small birds are the most sensitive to resolution.

**Darkening and blur** (manual check in `try_robust.py`, 800 px images):

| Change | woodpecker (0.84) | long_tailed_tit (0.67) |
|---|---|---|
| brightness × 0.5 / 0.3 / 0.2 | bird | bird |
| brightness × 0.1 | not bird | bird |
| Gaussian blur, radius 2 | bird | bird |
| Gaussian blur, radius 7 | not bird | not bird |

The model handles darkening well, down to an almost black image. Blur breaks it quickly: at radius 7 both birds are lost while still easy to recognize by eye. Higher confidence on the original image does not mean higher robustness: the woodpecker is lost at brightness 0.1, the tit is not.

### Test code error found and fixed

The first version of `is_a_bird()` evaluated only the highest-confidence box. On `bird_and_human` the model returned `person 0.91` first and `bird 0.84` second, so the test reported a false negative that the model did not make. After switching to checking all boxes, recall on the 10-image set went from 0.6 to 0.8 with the same model.

### Limitations

- 70 images is still a small set: one image changes recall by about 3%.
- Several birds sit close to the threshold (`bird_far` 0.59, `goldcrest` and `budgie` 0.57). A small change in the image or the threshold flips the result.
- The robustness check covers two images so far; automated tests over the whole set are in progress.

## Roadmap

- [x] Evaluate all detected boxes, not just the first one
- [x] Expand the dataset
- [x] Measure how precision and recall change across thresholds
- [ ] Add F1 to `metrics.py`
- [ ] Automated robustness tests: darkening and blur over the whole set
- [ ] Lower YOLO's internal `conf` limit so that thresholds below 0.25 are actually tested
- [ ] Tests for LLM and RAG
