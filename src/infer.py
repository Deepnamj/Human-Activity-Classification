"""Run inference. Usage: 

If your video is videos\walk1.mp4:
python src/infer.py --source videos\walk1.mp4 --output outputs\walk1_result.mp4

For the live webcam:
python src/infer.py --source 0 --output outputs\live.mp4

For a single image:
python src/infer.py --source videos\photo.jpg --output outputs\photo_result.jpg

--source may be a video file, a webcam index such as 0, or a single image.
"""
"""Run inference. Usage: python src/infer.py --source video.mp4 --output out.mp4

--source may be a video file, a webcam index such as 0, or a single image.
"""
import argparse
import csv
from pathlib import Path

import cv2
import torch

from model import CLASSES, build, predict
from motion import Tracker
from pose import features, load_pose_model

ROOT = Path(__file__).resolve().parents[1]
WINDOW_SECONDS = 0.75
LEG_MOTION = 0.012    # std of knee and ankle position, as a fraction of body height
HIP_TRAVEL = 0.10     # hip displacement across the window, as a fraction of body height
COLOURS = {"standing": (60, 180, 75), "walking": (0, 140, 255)}


def classify(track, kp, net):
    """Return (label, what decided it). Motion wins; pose is used until history exists."""
    moving = track.motion()
    if moving is None:
        p = predict(net, features(kp, track.box))[0]
        return CLASSES[int(p > 0.5)], "pose"
    wanted = CLASSES[int(moving[0] > LEG_MOTION or moving[1] > HIP_TRAVEL)]
    if track.label is None or wanted == track.label:
        track.label, track.votes = wanted, 0
    else:
        track.votes += 1          # need 3 frames in a row before switching
        if track.votes >= 3:
            track.label, track.votes = wanted, 0
    return track.label, "motion"


def draw(frame, box, text, colour):
    x1, y1, x2, y2 = map(int, box)
    s = max(frame.shape[0] / 900, 0.45)
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, s, 2)
    y = max(y1, h + 10)
    cv2.rectangle(frame, (x1, y - h - 10), (x1 + w + 6, y), colour, -1)
    cv2.putText(frame, text, (x1 + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", default="output.mp4")
    args = ap.parse_args()

    detector = load_pose_model()
    net = build()
    net.load_state_dict(torch.load(ROOT / "models" / "pose_classifier.pt", weights_only=True))
    net.eval()

    if args.source.lower().endswith((".jpg", ".jpeg", ".png")):
        frame = cv2.imread(args.source)
        r = detector.predict(frame, conf=0.4, verbose=False)[0]
        for box, kp in zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()):
            p = float(predict(net, features(kp, box))[0])
            label = CLASSES[int(p > 0.5)]
            print(label, f"P(walking)={p:.2f}")
            draw(frame, box, label.upper(), COLOURS[label])
        cv2.imwrite(args.output if args.output != "output.mp4" else "output.jpg", frame)
        return

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    tracker = Tracker(max(int(round(fps * WINDOW_SECONDS)), 4))
    log = csv.writer(open(Path(args.output).with_suffix(".csv"), "w", newline=""))
    log.writerow(["frame", "person", "label", "decided_by"])

    live = args.source.isdigit()
    if live:
        print("Press q in the preview window to stop.")

    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = detector.predict(frame, conf=0.4, verbose=False)[0]
        detections = list(zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()))
        for track, kp in tracker.update(detections):
            label, how = classify(track, kp, net)
            log.writerow([n, track.id, label, how])
            draw(frame, track.box, f"{label.upper()} #{track.id}", COLOURS[label])
        out.write(frame)
        n += 1
        if live:
            cv2.imshow("Preview - press q to stop", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    out.release()
    if live:
        cv2.destroyAllWindows()
    print(f"{n} frames written to {args.output}")


if __name__ == "__main__":
    main()