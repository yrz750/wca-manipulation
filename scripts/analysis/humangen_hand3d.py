"""Per-frame 3D hand landmarks of the HumanGen RoboTwin human videos (MediaPipe HandLandmarker), for estimating the
human hand's orientation at grasp / release (design v4: can ego data supply the contact field "how"?).

Per frame and detected hand: handedness, image landmarks (pixels of the original video), world landmarks (metres,
origin at the hand centre, camera-aligned axes: x right, y down, z away from the camera).
Runs in its own venv (mediapipe, opencv, numpy); no repository imports.

  python -I scripts/analysis/humangen_hand3d.py --videos <extracted root> --config <ICL_config_robotwin.json> \
      --model <hand_landmarker.task> --out <dir> --workers 24 [--limit N]
Writes <out>/<sample_id>.npz: img (T, 2, 21, 2), world (T, 2, 21, 3), det (T, 2) bool, score (T, 2), fps, size (w, h);
slot 0 / 1 = the hand on the image's left / right half (by wrist x; the MediaPipe handedness label is not used).
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def run(job):
    sid, video, model, out = job
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
    opts = HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=model), running_mode=RunningMode.VIDEO,
                                 num_hands=2, min_hand_detection_confidence=0.3, min_tracking_confidence=0.3)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    img_l, wld_l, det_l, sc_l = [], [], [], []
    size = None
    with HandLandmarker.create_from_options(opts) as lm:
        t = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            size = (w, h)
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                                      int(t * 1000 / fps))
            img, wld = np.zeros((2, 21, 2), np.float32), np.zeros((2, 21, 3), np.float32)
            det, sc = np.zeros(2, bool), np.zeros(2, np.float32)
            hands = []
            for k, lms in enumerate(res.hand_landmarks):
                p = np.array([[q.x * w, q.y * h] for q in lms], np.float32)
                q3 = np.array([[q.x, q.y, q.z] for q in res.hand_world_landmarks[k]], np.float32)
                hands.append((p, q3, float(res.handedness[k][0].score)))
            hands.sort(key=lambda x: x[0][0, 0])  # by wrist x
            if len(hands) == 1:
                slots = [0 if hands[0][0][0, 0] < w / 2 else 1]
            else:
                slots = list(range(len(hands)))
            for s, (p, q3, score) in zip(slots, hands):
                img[s], wld[s], det[s], sc[s] = p, q3, True, score
            img_l.append(img), wld_l.append(wld), det_l.append(det), sc_l.append(sc)
            t += 1
    np.savez_compressed(Path(out) / f"{sid}.npz", img=np.stack(img_l), world=np.stack(wld_l), det=np.stack(det_l),
                        score=np.stack(sc_l), fps=fps, size=np.array(size))
    return sid, len(img_l), np.stack(det_l).mean(0).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    jobs, seen = [], set()
    for s in json.load(open(args.config))["samples"]:
        sid = int(s["sample_id"])
        v = Path(args.videos) / s["human_video_path"].replace("icl_raw_data/", "")
        if sid in seen or not v.exists() or (Path(args.out) / f"{sid}.npz").exists():
            continue
        seen.add(sid)
        jobs.append((sid, str(v), args.model, args.out))
    jobs = jobs[:args.limit] if args.limit else jobs
    print(f"{len(jobs)} videos", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (sid, n, det) in enumerate(ex.map(run, jobs)):
            if i % 50 == 0:
                print(i, sid, n, "frames, detected", np.round(det, 2), flush=True)


if __name__ == "__main__":
    main()
