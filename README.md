# CV Task 3 — Rock-Paper-Scissors with MediaPipe Hand Landmarks

Real-time hand gesture recognition (CSC4230 Computer Vision, Task 3).
Play rock-paper-scissors against the computer using your webcam.

## Pipeline

webcam frame → **MediaPipe Hand Landmarker** (21 points) → **14 geometric features** (our own design) → **Random Forest** → rock / paper / scissors → live game

| Part | What it does |
|---|---|
| A · Data | TensorFlow *Rock Paper Scissors* dataset (2520 train + 372 test images) |
| B · Features | 21 landmarks → 14 shape features: finger openness (5), finger bend angles (5), fingertip spread (4) |
| C · Train | Random Forest, classification report, confusion matrix, feature importance |
| D · Live | Live move recognition + a game with a 3-2-1 countdown, the computer's move as a picture, and a score |

The features are distances and angles divided by palm size, so they don't change when the hand moves, gets closer/farther, or switches between left and right.

## Setup

Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Download and unzip both into `Data/`:
- [rps.zip](https://storage.googleapis.com/download.tensorflow.org/data/rps.zip) → `Data/rps/`
- [rps-test-set.zip](https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip) → `Data/rps-test-set/`

## Run

Open `rock_paper_scissors.ipynb`, select the `.venv` kernel, Run All.
The hand model downloads automatically. Webcam windows close with **q** or the window's **X**.

## Results

- Hand found in 2849 / 2892 images (missed ones are mostly rock: a fist looks less like a hand)
- Test accuracy: **100%** on the dataset's test set (computer-generated hands; real webcam hands may score lower)
