# Bird or Not: Automated Tests for an Image Recognition Model

A project for testing the YOLO object detection model. The model looks at an image and answers one question: is there a bird in it? pytest compares the answer with the expected result, and a separate script calculates precision and recall across the whole image set.

## What is tested

- **Model:** [YOLO](https://docs.ultralytics.com/) by Ultralytics, weights file `yolo26n.pt`.
- **Bird / not bird rule:** the answer is "bird" only if both conditions are met:
  1. the class of the highest-confidence box is `bird`;
  2. the confidence is at least **0.6**.
- If the model detects no objects, the answer is "not bird".

## Project structure

```
bird_or_not/
├── check_bird.py          # is_a_bird(): image → True / False
├── test_bird_or_not.py    # parametrized test over all images
├── metrics.py             # counts TP / FP / TN / FN, calculates precision and recall
├── images/
│   ├── bird/              # images expected to be classified as "bird"
│   └── not_bird/          # images expected to be classified as "not bird"
└── yolo26n.pt             # model weights (downloaded on first run)
```

## Dataset and labels

The expected result is defined by the **folder**: every image in `images/bird/` should be recognized as a bird, and every image in `images/not_bird/` should not. To add a test case, put an image in the right folder. No code changes are needed.

| Image | Bird? | What it checks |
|---|---|---|
| bird | yes | baseline case |
| bird_far | yes | small bird far from the camera |
| bird_in_night | yes | low light |
| human_and_bird | yes | bird next to a person |
| penguin | yes | atypical bird |
| airplane | no | similar shape in the sky |
| blue, dark_blue | no | empty image, the model should detect nothing |
| butterfly | no | "butterfly" is not among the 80 COCO classes the model was trained on |
| human_in_bird | no | person in a bird costume |
| paint_bird | no | drawing of a bird |

**Requirement decision:** a drawing of a bird is **not** counted as a bird.

### Preparing the images

The images are not included in this repository because of copyright. To run the tests, build your own set:

1. Put images that contain a bird in `images/bird/` and images without one in `images/not_bird/`.
2. Use `.jpg` files. Other formats (`.webp`, `.avif`) should be converted first.
3. Cover the cases from the table above: a baseline bird, hard-to-detect birds (far away, low light, unusual species), and look-alikes that are not birds (aircraft, insects, costumes, drawings).
4. Free-to-use images are available on [Unsplash](https://unsplash.com), [Pexels](https://www.pexels.com) and [Wikimedia Commons](https://commons.wikimedia.org) (check the license of each file).

The test list is built from the folder contents, so new images are picked up automatically. Results will differ from the ones below if your images differ.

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
python3 -m pytest -v -k paint
```

Calculate metrics:

```bash
python3 metrics.py
```

## Results

11 images, threshold 0.6:

| | Model: "bird" | Model: "not bird" |
|---|---|---|
| **Bird present** | TP = 4 | FN = 1 |
| **No bird** | FP = 1 | TN = 5 |

- **Precision = 0.8:** 4 of 5 "bird" answers were correct.
- **Recall = 0.8:** 4 of 5 actual birds were found.

### Model errors found

| Image | Expected | Model output | Error type |
|---|---|---|---|
| human_and_bird | bird | `person 0.92`, no bird detected | FN |
| paint_bird | not bird | `bird 0.89` | FP |

### Limitations

- The dataset is small: a single image shifts a metric by 20%, so the results are preliminary.
- Only the highest-confidence box is evaluated. If an image contains a person and a bird and the person is detected with higher confidence, the answer is "not bird".
- `butterfly` passed, but the model labeled it `kite` rather than recognizing it correctly.

## Roadmap

- [ ] Expand the dataset
- [ ] Evaluate all detected boxes, not just the first one
- [ ] Measure how precision and recall change across thresholds
- [ ] Tests for LLM and RAG
# bird_or_not
# bird_or_not
