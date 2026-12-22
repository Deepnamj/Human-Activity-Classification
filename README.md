# Human Activity Classification Using Pose Estimation

A computer vision and deep learning project that detects and classifies human activities as **STANDING** or **WALKING** using images, recorded videos and live webcam input.

## Technologies Used

- Python
- YOLOv8n-Pose – Human detection and pose estimation
- PyTorch – Custom neural-network classification
- OpenCV – Image and video processing
- NumPy – Numerical feature processing
- Scikit-learn – Model evaluation
- Matplotlib – Result visualisation

## How It Works

1. YOLOv8n-Pose detects people and extracts 17 body keypoints.
2. The keypoints are converted into 51 numerical features.
3. A custom PyTorch neural network classifies the pose.
4. For video and webcam inputs, motion analysis tracks body movement across frames and takes over from the pose classifier once enough visible leg history is collected.
5. For webcam input it displays a live preview; for all inputs it saves annotated outputs (plus a `.csv` prediction log for video and webcam runs).

## Project Structure

```text
Human-Activity-Classification/
├── data/
├── models/
│   ├── yolov8n-pose.pt
│   └── pose_classifier.pt
├── results/
│   ├── confusion_matrix.png
│   └── metrics.json
├── videos/
├── outputs/
├── src/
│   ├── infer.py
│   ├── model.py
│   ├── motion.py
│   ├── pose.py
│   └── train.py
├── Training.ipynb
├── subject_groups.csv
└── requirements.txt
```

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/Deepnamj/Human-Activity-Classification.git
cd Human-Activity-Classification
```

**2. Create and activate a virtual environment**

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Ensure both model files are available in the `models/` directory (`yolov8n-pose.pt` pretrained and `pose_classifier.pt` trained).**

## Run the Project

Ensure the `outputs/` folder exists before running inference.

**Video input:**

```bash
python src/infer.py --source videos\input.mp4 --output outputs\result.mp4
```

**Webcam input:**

```bash
python src/infer.py --source 0 --output outputs\live.mp4
```

**Image input:**

```bash
python src/infer.py --source videos\photo.jpg --output outputs\photo_result.jpg
```

Press `q` to stop the webcam preview. Video and webcam runs also save a `.csv` log next to the output video (e.g. `outputs\result.csv`).

## Training

The classifier was originally trained on Google Colab using `Training.ipynb` (which contains Colab-specific file upload/download cells). A local, VS Code-ready training and evaluation script is provided at `src/train.py`:

```bash
python src/train.py --data data
```

This overwrites `models/pose_classifier.pt`, `results/metrics.json`, and `results/confusion_matrix.png`.

## Model Performance

- Test dataset: 196 images
- Test accuracy: **95.9%**
- Classes: Standing and Walking

**Unseen-person (leave-one-clothing-group-out) accuracy:**

| Group | Images | Accuracy |
| --- | ---: | ---: |
| `beige_top` | 14 | 100.0% |
| `dark_clothing` | 79 | 86.1% |
| `grey_shirt` | 125 | 100.0% |
| `lime_shirt` | 38 | 100.0% |
| `olive_shirt` | 140 | 92.9% |

*Note: Test accuracy is based on still-image evaluation and does not represent measured video or webcam accuracy.*

## Dataset

[Human Activity Detection – Roboflow Universe](https://universe.roboflow.com/ss-wq1cw/human-activity-detection-hrscm)

Dataset licence: CC BY 4.0.

## Future Improvements

- Add more human activity classes.
- Improve generalisation across people and camera angles.
- Enhance tracking and real-time performance.
- Evaluate using labelled video datasets.

## Author

Developed as a computer vision and deep learning project exploring human pose estimation and activity classification.
