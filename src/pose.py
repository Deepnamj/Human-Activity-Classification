"""Person detection, pose keypoints and the pose feature vector."""
from pathlib import Path
import numpy as np
from ultralytics import YOLO

WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "yolov8n-pose.pt"
# COCO keypoint order: pairs that swap when an image is mirrored
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def load_pose_model():
    return YOLO(str(WEIGHTS))


def largest_person(model, frame):
    """Return (box_xyxy, keypoints[17,3]) for the largest person, or None."""
    r = model.predict(frame, conf=0.3, verbose=False)[0]
    if len(r.boxes) == 0:
        return None
    b = r.boxes.xyxy.cpu().numpy()
    i = int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))
    return b[i], r.keypoints.data.cpu().numpy()[i]


def features(kp, box):
    """Position and scale independent description of one pose (51 values)."""
    hip = kp[[11, 12], :2].mean(axis=0)
    height = max(float(box[3] - box[1]), 1.0)
    xy = (kp[:, :2] - hip) / height
    return np.concatenate([xy, kp[:, 2:3]], axis=1).astype(np.float32).ravel()


def mirror(feat):
    f = feat.reshape(17, 3)[FLIP].copy()
    f[:, 0] *= -1
    return f.ravel()
