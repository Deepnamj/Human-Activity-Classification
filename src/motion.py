"""Per-person tracking and the motion cue used to call walking on video."""
from collections import deque

import numpy as np

LEGS = [13, 14, 15, 16]  # knees and ankles


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Track:
    def __init__(self, tid, window):
        self.id, self.box, self.missed = tid, None, 0
        self.history = deque(maxlen=window)
        self.label = None
        self.votes = 0

    def add(self, box, kp):
        self.box, self.missed = box, 0
        hip = kp[[11, 12], :2].mean(axis=0)
        visible = bool((kp[LEGS, 2] > 0.5).all())
        self.history.append((hip, kp[LEGS, :2] - hip, box[3] - box[1], visible))

    def motion(self):
        """(leg movement, hip travel), both relative to body height. None if not enough data."""
        usable = [h for h in self.history if h[3]]
        if len(usable) < self.history.maxlen // 2:
            return None
        height = np.median([h[2] for h in usable])
        legs = np.stack([h[1] for h in usable]) / height
        hips = np.stack([h[0] for h in usable]) / height
        third = max(len(hips) // 3, 1)
        travel = np.linalg.norm(np.median(hips[-third:], 0) - np.median(hips[:third], 0))
        return float(legs.std(axis=0).mean()), float(travel)


class Tracker:
    def __init__(self, window):
        self.window, self.tracks, self.next_id = window, [], 1

    def update(self, detections):
        """detections: list of (box, keypoints). Returns matched (track, keypoints)."""
        free, out = list(self.tracks), []
        for box, kp in detections:
            best = max(free, key=lambda t: iou(t.box, box), default=None)
            if best is None or iou(best.box, box) < 0.3:
                best = Track(self.next_id, self.window)
                self.next_id += 1
                self.tracks.append(best)
            else:
                free.remove(best)
            best.add(box, kp)
            out.append((best, kp))
        for t in free:
            t.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.window]
        return out
