# Bird or Not: Automated Tests for an Image Recognition Model

A project for testing the YOLO object detection model. The model looks at an image and answers one question: is there a bird in it? pytest compares the answer with the expected result, and a separate script calculates precision and recall across the whole image set.

## What is tested

- **Model:** [YOLO](https://docs.ultralytics.com/) by Ultralytics, weights file `yolo26n.pt`, pretrained on the 80 COCO classes.
- **Bird / not bird rule:** the answer is "bird" if at least one detected box meets both conditions:
  1. the class is `bird`;
  2. the confidence is at least **0.6**.
- If no box meets both conditions, or the model detects nothing, the answer is "not bird".

## Project structure

```
bird_or_not/
├── check_bird.py          # is_a_bird(): image → True / False
├── test_bird_or_not.py    # parametrized test over all images
├── metrics.py             # counts TP / FP / TN / FN, calculates precision and recall
├── images/
│   ├── bird/              # images expected to be classified as "bird"
│   └── not_bird/          # images expected to be classified as "not bird"
└── yolo26n.pt             # model weights (downloaded on first run, not in the repository)
```

## Dataset and labels

The expected result is defined by the **folder**: every image in `images/bird/` should be recognized as a bird, and every image in `images/not_bird/` should not. To add a test case, put a `.jpg` image in the right folder. The test list is built from the folder contents, so no code changes are needed.

| Image | Bird? | What it checks |
|---|---|---|
| bird | yes | baseline case |
| bird-night | yes | low light |
| bird_and_human | yes | bird and people in the same frame |
| bird_far | yes | small bird far from the camera |
| penguin | yes | atypical bird |
| airplane | no | similar shape in the sky |
| blue | no | empty image, the model should detect nothing |
| butterfly | no | "butterfly" is not among the COCO classes |
| human_is_bird | no | person in a bird costume |
| paint_bird | no | drawing of a bird |

**Requirement decision:** a drawing of a bird is **not** counted as a bird.

### Image sources

All images are from [Pexels](https://www.pexels.com) and are used under the [Pexels License](https://www.pexels.com/license/). The photographer's name is part of each file name.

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

Calculate metrics:

```bash
python3 metrics.py
```

## Results

10 images, threshold 0.6:

| | Model: "bird" | Model: "not bird" |
|---|---|---|
| **Bird present** | TP = 4 | FN = 1 |
| **No bird** | FP = 0 | TN = 5 |

- **Precision = 1.0:** all 4 "bird" answers were correct.
- **Recall = 0.8:** 4 of 5 actual birds were found.

### Model errors found

| Image | Expected | Model output | Error type |
|---|---|---|---|
| bird_far | bird | `kite 0.65`, `boat 0.34`, no bird detected | FN |

### Test code error found and fixed

The first version of `is_a_bird()` evaluated only the highest-confidence box. On `bird_and_human` the model returned `person 0.91` first and `bird 0.84` second, so the test reported a false negative that the model did not make. After switching to checking all boxes, recall went from 0.6 to 0.8 with the same model.

### Limitations

- The dataset is small: one image changes recall by 20%, so the results are preliminary.
- `butterfly` passed only narrowly: the model detected it as `bird 0.59`, just below the 0.6 threshold. A slightly lower threshold would turn it into a false positive.
- The drawing test depends on the drawing style. An earlier drawing in the set was detected as `bird 0.89`; the current one produces no detections.

## Roadmap

- [x] Evaluate all detected boxes, not just the first one
- [ ] Expand the dataset
- [ ] Measure how precision and recall change across thresholds
- [ ] Tests for LLM and RAG
