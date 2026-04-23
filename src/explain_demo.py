"""Sangam Canvas explainer scene.

This auxiliary demo renders a state image sequence inside a live silhouette
and lets an operator reveal glowing touch targets for the participant.
"""

import argparse
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp

# =========================================
# Basic utils
# =========================================

cv2.setUseOptimized(True)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "explain_demo.json"


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def now_ms() -> int:
    return int(time.time() * 1000)


def natural_key(path: str):
    """Natural sort so 2.jpg < 10.jpg."""
    name = os.path.basename(path)
    parts = re.split(r'(\d+)', name)
    key = []
    for p in parts:
        key.append(int(p) if p.isdigit() else p.lower())
    return key


def list_images_sorted(folder: str) -> List[str]:
    files = []
    for name in os.listdir(folder):
        ext = os.path.splitext(name)[1].lower()
        if ext in IMG_EXTS:
            files.append(os.path.join(folder, name))
    files.sort(key=natural_key)
    return files


def resolve_config_path(value: Optional[str], config_dir: Path) -> str:
    """Resolve asset paths relative to the JSON config that references them."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = config_dir / path
    return str(path.resolve())


def letterbox(img: np.ndarray, target_wh: Tuple[int, int]) -> np.ndarray:
    """Fit image into target (w,h) keeping aspect ratio, padded with black."""
    target_w, target_h = target_wh
    h, w = img.shape[:2]
    if h == 0 or w == 0 or target_w == 0 or target_h == 0:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0:y0+new_h, x0:x0+new_w] = resized
    return canvas


def stretch(img: np.ndarray, target_wh: Tuple[int, int]) -> np.ndarray:
    target_w, target_h = target_wh
    if target_w <= 0 or target_h <= 0:
        return img
    return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)


def odd_kernel(k: int) -> int:
    if k <= 0:
        return 0
    return k if k % 2 == 1 else k + 1


def parse_color_to_bgr(color):
    if isinstance(color, (list, tuple)) and len(color) == 3:
        r, g, b = [int(x) for x in color]
        return (b, g, r)
    if isinstance(color, str):
        s = color.strip().lower()
        named = {
            "black": (0, 0, 0), "white": (255, 255, 255), "red": (0, 0, 255),
            "green": (0, 255, 0), "blue": (255, 0, 0), "yellow": (0, 255, 255),
            "cyan": (255, 255, 0), "magenta": (255, 0, 255), "orange": (0, 165, 255),
            "purple": (128, 0, 128), "gray": (128, 128, 128)
        }
        if s in named:
            return named[s]
        if s.startswith("#") and len(s) == 7:
            r = int(s[1:3], 16); g = int(s[3:5], 16); b = int(s[5:7], 16)
            return (b, g, r)
    return (255, 255, 255)


# =========================================
# Image cache + prefetch
# =========================================

@lru_cache(maxsize=512)
def load_image_cached(path: str, target_w: int, target_h: int, fit_to_screen: bool) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)
    return stretch(img, (target_w, target_h)) if fit_to_screen else letterbox(img, (target_w, target_h))


class ImagePrefetcher:
    def __init__(self, max_workers=1):
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.pending = set()
        self._lock = threading.Lock()

    def prefetch_paths(self, paths: List[str], w: int, h: int, fit: bool):
        for p in paths:
            key = (p, w, h, fit)
            with self._lock:
                if key in self.pending:
                    continue
                self.pending.add(key)
            self.executor.submit(self._load, p, w, h, fit, key)

    def _load(self, path, w, h, fit, key):
        try:
            _ = load_image_cached(path, w, h, fit)
        finally:
            with self._lock:
                self.pending.discard(key)

    def close(self):
        try:
            self.executor.shutdown(wait=False)
        except Exception:
            pass


# =========================================
# MediaPipe trackers & mask builders
# =========================================

mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
H = mp_hands.HandLandmark


class HandsTracker:
    def __init__(self, max_num_hands=1, input_width=320, every_n=1):
        self.hands = mp_hands.Hands(static_image_mode=False,
                                    max_num_hands=int(max_num_hands),
                                    min_detection_confidence=0.5,
                                    min_tracking_confidence=0.5)
        self.input_width = int(input_width)
        self.every_n = max(1, int(every_n))
        self._counter = 0
        self._last_hands = []

    def process(self, bgr_frame: np.ndarray):
        self._counter += 1
        if self.every_n > 1 and (self._counter % self.every_n != 0):
            return self._last_hands

        if self.input_width > 0:
            h, w = bgr_frame.shape[:2]
            scale = self.input_width / max(1, w)
            new_h = max(1, int(h * scale))
            small = cv2.resize(bgr_frame, (self.input_width, new_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        else:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        res = self.hands.process(rgb)
        hands = []
        if res.multi_hand_landmarks and res.multi_handedness:
            for handedness, lm in zip(res.multi_handedness, res.multi_hand_landmarks):
                pts = [(lm.landmark[i].x, lm.landmark[i].y) for i in range(21)]
                hands.append({"label": handedness.classification[0].label, "points": pts})
        self._last_hands = hands
        return hands


class PoseTracker:
    def __init__(self, smooth_landmarks: bool, enable_segmentation: bool, model_complexity: int, input_width: int, every_n: int):
        self.pose = mp_pose.Pose(static_image_mode=False,
                                 model_complexity=int(model_complexity),
                                 enable_segmentation=enable_segmentation,
                                 smooth_landmarks=smooth_landmarks,
                                 min_detection_confidence=0.5,
                                 min_tracking_confidence=0.5)
        self.enable_seg = enable_segmentation
        self.input_width = int(input_width)
        self.every_n = max(1, int(every_n))
        self._counter = 0
        self._last_lm = None
        self._last_seg = None

    def infer(self, bgr_frame: np.ndarray):
        self._counter += 1
        if self.every_n > 1 and (self._counter % self.every_n != 0):
            return self._last_lm, self._last_seg

        if self.input_width > 0:
            h, w = bgr_frame.shape[:2]
            scale = self.input_width / max(1, w)
            new_h = max(1, int(h * scale))
            small = cv2.resize(bgr_frame, (self.input_width, new_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        else:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        res = self.pose.process(rgb)
        lm = None
        seg = None
        if res.pose_landmarks:
            lms = res.pose_landmarks.landmark
            lm = [(float(l.x), float(l.y), float(l.visibility)) for l in lms]
        if self.enable_seg and hasattr(res, "segmentation_mask") and res.segmentation_mask is not None:
            seg = np.array(res.segmentation_mask, dtype=np.float32)

        self._last_lm, self._last_seg = lm, seg
        return lm, seg


class AsyncPoseWorker:
    """Runs MediaPipe Pose (geom or segmentation) in a worker thread at up to max_fps."""
    def __init__(self,
                 smooth_landmarks: bool,
                 model_complexity_geom: int,
                 model_complexity_seg: int,
                 input_width_geom: int,
                 input_width_seg: int,
                 every_n: int,
                 use_geometric_initial: bool,
                 max_fps: int):
        self.geom = PoseTracker(smooth_landmarks=smooth_landmarks,
                                enable_segmentation=False,
                                model_complexity=model_complexity_geom,
                                input_width=input_width_geom,
                                every_n=every_n)
        self.seg = PoseTracker(smooth_landmarks=smooth_landmarks,
                               enable_segmentation=True,
                               model_complexity=model_complexity_seg,
                               input_width=input_width_seg,
                               every_n=every_n)
        self._use_geometric = bool(use_geometric_initial)
        self._max_fps = int(max_fps)

        self._latest_frame = None
        self._last_lm = None
        self._last_seg = None

        self._lock = threading.Lock()
        self._evt = threading.Event()
        self._running = False
        self._thread = None

    def set_mode(self, use_geometric: bool):
        with self._lock:
            self._use_geometric = bool(use_geometric)

    def set_max_fps(self, max_fps: int):
        with self._lock:
            self._max_fps = int(max_fps)

    def post_frame(self, frame: np.ndarray):
        with self._lock:
            self._latest_frame = frame
        self._evt.set()

    def get_results(self):
        with self._lock:
            return self._last_lm, self._last_seg

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        if not self._running:
            return
        self._running = False
        self._evt.set()
        try:
            if self._thread is not None:
                self._thread.join(timeout=1.0)
        except Exception:
            pass
        self._thread = None

    def _loop(self):
        last_ts = 0.0
        while self._running:
            self._evt.wait(0.05)
            self._evt.clear()

            with self._lock:
                max_fps = self._max_fps
            if max_fps > 0:
                min_dt = 1.0 / max_fps
                now = time.perf_counter()
                dt = now - last_ts
                if dt < min_dt:
                    time.sleep(min_dt - dt)

            with self._lock:
                frame = self._latest_frame
                self._latest_frame = None
                use_geom = self._use_geometric

            if frame is None:
                continue

            if use_geom:
                lm, _ = self.geom.infer(frame)
                with self._lock:
                    self._last_lm = lm
            else:
                lm, seg = self.seg.infer(frame)
                with self._lock:
                    self._last_lm = lm
                    self._last_seg = seg

            last_ts = time.perf_counter()


# =========================================
# Mask builders
# =========================================

def to_px(xy: Tuple[float, float], w: int, h: int, mirror: bool) -> Tuple[float, float]:
    x, y = xy
    if mirror:
        x = 1.0 - x
    return float(clamp(x, 0.0, 1.0) * w), float(clamp(y, 0.0, 1.0) * h)


def seg_rect(mask: np.ndarray, p1: Tuple[float, float], p2: Tuple[float, float], width: float):
    x1, y1 = p1; x2, y2 = p2
    dx, dy = (x2 - x1), (y2 - y1)
    L = np.hypot(dx, dy)
    if L < 1e-3:
        cv2.circle(mask, (int(round(x1)), int(round(y1))), int(round(width/2)), 255, -1)
        return
    nx, ny = -dy / L, dx / L
    hw = width / 2.0
    ox, oy = nx * hw, ny * hw
    poly = np.array([[x1 + ox, y1 + oy], [x1 - ox, y1 - oy], [x2 - ox, y2 - oy], [x2 + ox, y2 + oy]], dtype=np.int32)
    cv2.fillConvexPoly(mask, poly, 255)


def dist_px(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return float(np.hypot(a[0]-b[0], a[1]-b[1]))


def estimate_body_scale_and_widths(lm_pose, w: int, h: int, mirror: bool):
    def have(idx) -> bool:
        i = idx.value if hasattr(idx, "value") else int(idx)
        return (i < len(lm_pose)) and (lm_pose[i][2] > 0.4)

    def p(idx) -> Tuple[float, float]:
        x, y, _ = lm_pose[idx.value if hasattr(idx, "value") else int(idx)]
        return to_px((x, y), w, h, mirror)

    import mediapipe as _mp
    cands = []
    shoulder_w = None
    hip_w = None
    if have(_mp.solutions.pose.PoseLandmark.LEFT_SHOULDER) and have(_mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER):
        ls, rs = p(_mp.solutions.pose.PoseLandmark.LEFT_SHOULDER), p(_mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER)
        shoulder_w = dist_px(ls, rs); cands.append(shoulder_w)
    if have(_mp.solutions.pose.PoseLandmark.LEFT_HIP) and have(_mp.solutions.pose.PoseLandmark.RIGHT_HIP):
        lh, rh = p(_mp.solutions.pose.PoseLandmark.LEFT_HIP), p(_mp.solutions.pose.PoseLandmark.RIGHT_HIP)
        hip_w = dist_px(lh, rh); cands.append(hip_w)

    top_pts, bot_pts = [], []
    if have(_mp.solutions.pose.PoseLandmark.LEFT_SHOULDER):  top_pts.append(p(_mp.solutions.pose.PoseLandmark.LEFT_SHOULDER))
    if have(_mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER): top_pts.append(p(_mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER))
    if have(_mp.solutions.pose.PoseLandmark.LEFT_HIP):       bot_pts.append(p(_mp.solutions.pose.PoseLandmark.LEFT_HIP))
    if have(_mp.solutions.pose.PoseLandmark.RIGHT_HIP):      bot_pts.append(p(_mp.solutions.pose.PoseLandmark.RIGHT_HIP))
    if top_pts and bot_pts:
        top_c = (float(np.mean([t[0] for t in top_pts])), float(np.mean([t[1] for t in top_pts])))
        bot_c = (float(np.mean([b[0] for b in bot_pts])), float(np.mean([b[1] for b in bot_pts])))
        cands.append(dist_px(top_c, bot_c))

    s = float(np.median(cands)) if cands else 0.15 * min(w, h)

    def cw(val, lo, hi): return float(clamp(val, lo, hi))
    shoulder_w_est = shoulder_w if shoulder_w is not None else s
    hip_w_est = hip_w if hip_w is not None else s

    widths = {
        "torso": cw(0.55 * (shoulder_w_est + hip_w_est) * 0.5, 16.0, min(w, h) * 0.6),
        "neck":  cw(0.25 * shoulder_w_est, 8.0, min(w, h) * 0.18),
        "upper_arm": cw(0.22 * shoulder_w_est, 8.0, min(w, h) * 0.2),
        "forearm":   cw(0.20 * shoulder_w_est, 8.0, min(w, h) * 0.18),
        "thigh": cw(0.28 * hip_w_est, 10.0, min(w, h) * 0.25),
        "shin":  cw(0.26 * hip_w_est, 10.0, min(w, h) * 0.22),
        "palm":  cw(0.60 * shoulder_w_est * 0.25, 6.0, min(w, h) * 0.12),
        "finger":cw(0.25 * shoulder_w_est * 0.25, 4.0, min(w, h) * 0.10),
        "head_axes_x": cw(0.45 * shoulder_w_est * 0.5, 10.0, min(w, h) * 0.25),
        "head_axes_y": cw(0.70 * shoulder_w_est * 0.5, 12.0, min(w, h) * 0.30),
    }

    centers = {}
    if top_pts and bot_pts:
        centers["torso_top"] = (float(np.mean([t[0] for t in top_pts])), float(np.mean([t[1] for t in top_pts])))
        centers["torso_bot"] = (float(np.mean([b[0] for b in bot_pts])), float(np.mean([b[1] for b in bot_pts])))
    return widths, centers, have, p


def build_person_rect_mask(lm_pose, hands, w: int, h: int, mirror: bool,
                           soft_edges_px: int, close_px: int, hands_in_mask: bool,
                           include_torso: bool,
                           include_legs: bool,
                           include_arms: bool,
                           include_head: bool,
                           connect_head_neck: bool) -> np.ndarray:
    """Geometric mask with independently-toggleable parts."""
    mask = np.zeros((h, w), dtype=np.uint8)
    if lm_pose is None:
        return mask.astype(np.float32)

    import mediapipe as _mp
    widths, centers, have, p = estimate_body_scale_and_widths(lm_pose, w, h, mirror)

    # Torso (optional)
    if include_torso and ("torso_top" in centers and "torso_bot" in centers):
        seg_rect(mask, centers["torso_top"], centers["torso_bot"], widths["torso"])

    # Arms
    if include_arms:
        if have(_mp.solutions.pose.PoseLandmark.LEFT_SHOULDER) and have(_mp.solutions.pose.PoseLandmark.LEFT_ELBOW):
            seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.LEFT_SHOULDER), p(_mp.solutions.pose.PoseLandmark.LEFT_ELBOW), widths["upper_arm"])
        if have(_mp.solutions.pose.PoseLandmark.LEFT_ELBOW) and have(_mp.solutions.pose.PoseLandmark.LEFT_WRIST):
            seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.LEFT_ELBOW), p(_mp.solutions.pose.PoseLandmark.LEFT_WRIST), widths["forearm"])
        if have(_mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER) and have(_mp.solutions.pose.PoseLandmark.RIGHT_ELBOW):
            seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER), p(_mp.solutions.pose.PoseLandmark.RIGHT_ELBOW), widths["upper_arm"])
        if have(_mp.solutions.pose.PoseLandmark.RIGHT_ELBOW) and have(_mp.solutions.pose.PoseLandmark.RIGHT_WRIST):
            seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.RIGHT_ELBOW), p(_mp.solutions.pose.PoseLandmark.RIGHT_WRIST), widths["forearm"])

    # Legs (optional)
    if include_legs:
        if have(_mp.solutions.pose.PoseLandmark.LEFT_HIP) and have(_mp.solutions.pose.PoseLandmark.LEFT_KNEE):
            seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.LEFT_HIP), p(_mp.solutions.pose.PoseLandmark.LEFT_KNEE), widths["thigh"])
        if have(_mp.solutions.pose.PoseLandmark.LEFT_KNEE) and have(_mp.solutions.pose.PoseLandmark.LEFT_ANKLE):
            seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.LEFT_KNEE), p(_mp.solutions.pose.PoseLandmark.LEFT_ANKLE), widths["shin"])
        if have(_mp.solutions.pose.PoseLandmark.RIGHT_HIP) and have(_mp.solutions.pose.PoseLandmark.RIGHT_KNEE):
            seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.RIGHT_HIP), p(_mp.solutions.pose.PoseLandmark.RIGHT_KNEE), widths["thigh"])
        if have(_mp.solutions.pose.PoseLandmark.RIGHT_KNEE) and have(_mp.solutions.pose.PoseLandmark.RIGHT_ANKLE):
            seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.RIGHT_KNEE), p(_mp.solutions.pose.PoseLandmark.RIGHT_ANKLE), widths["shin"])

    # Head (with fallback + optional neck link)
    head_center = None
    angle = 0.0
    if include_head:
        ear_pts = []
        if have(_mp.solutions.pose.PoseLandmark.LEFT_EAR):  ear_pts.append(p(_mp.solutions.pose.PoseLandmark.LEFT_EAR))
        if have(_mp.solutions.pose.PoseLandmark.RIGHT_EAR): ear_pts.append(p(_mp.solutions.pose.PoseLandmark.RIGHT_EAR))
        if ear_pts:
            cx = float(np.mean([e[0] for e in ear_pts])); cy = float(np.mean([e[1] for e in ear_pts]))
            head_center = (cx, cy)
            if len(ear_pts) == 2:
                dx = ear_pts[1][0] - ear_pts[0][0]; dy = ear_pts[1][1] - ear_pts[0][1]
                angle = np.degrees(np.arctan2(dy, dx))
        else:
            if have(_mp.solutions.pose.PoseLandmark.NOSE):
                head_center = p(_mp.solutions.pose.PoseLandmark.NOSE)
            else:
                eye_pts = []
                if have(_mp.solutions.pose.PoseLandmark.LEFT_EYE):  eye_pts.append(p(_mp.solutions.pose.PoseLandmark.LEFT_EYE))
                if have(_mp.solutions.pose.PoseLandmark.RIGHT_EYE): eye_pts.append(p(_mp.solutions.pose.PoseLandmark.RIGHT_EYE))
                if eye_pts:
                    cx = float(np.mean([e[0] for e in eye_pts])); cy = float(np.mean([e[1] for e in eye_pts]))
                    head_center = (cx, cy)

        if head_center is not None:
            axes = (int(widths["head_axes_x"]), int(widths["head_axes_y"]))
            cv2.ellipse(mask, (int(head_center[0]), int(head_center[1])), axes, angle, 0, 360, 255, -1)

            if connect_head_neck:
                shoulder_pts = []
                if have(_mp.solutions.pose.PoseLandmark.LEFT_SHOULDER):  shoulder_pts.append(p(_mp.solutions.pose.PoseLandmark.LEFT_SHOULDER))
                if have(_mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER): shoulder_pts.append(p(_mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER))
                if shoulder_pts:
                    sh_cx = float(np.mean([s[0] for s in shoulder_pts])); sh_cy = float(np.mean([s[1] for s in shoulder_pts]))
                    seg_rect(mask, (sh_cx, sh_cy), head_center, max(8.0, widths["neck"] * 0.7))  # slimmer neck

    # Optional hands/ fingers thickening inside mask (for nicer silhouette)
    if hands_in_mask and include_arms and hands:
        idxs = [H.THUMB_CMC, H.INDEX_FINGER_MCP, H.MIDDLE_FINGER_MCP, H.RING_FINGER_MCP, H.PINKY_MCP]
        for hand in hands:
            pts = hand.get("points", [])
            if len(pts) != 21:
                continue
            wrist = to_px(pts[H.WRIST.value], w, h, mirror)
            idx = to_px(pts[H.INDEX_FINGER_MCP.value], w, h, mirror)
            pky = to_px(pts[H.PINKY_MCP.value], w, h, mirror)
            palm_w = max(6.0, dist_px(idx, pky) * 0.60)
            finger_w = max(4.0, dist_px(idx, pky) * 0.25)
            for mcp in idxs:
                seg_rect(mask, wrist, to_px(pts[mcp.value], w, h, mirror), palm_w)
            chains = [
                [H.THUMB_CMC, H.THUMB_MCP, H.THUMB_IP, H.THUMB_TIP],
                [H.INDEX_FINGER_MCP, H.INDEX_FINGER_PIP, H.INDEX_FINGER_DIP, H.INDEX_FINGER_TIP],
                [H.MIDDLE_FINGER_MCP, H.MIDDLE_FINGER_PIP, H.MIDDLE_FINGER_DIP, H.MIDDLE_FINGER_TIP],
                [H.RING_FINGER_MCP, H.RING_FINGER_PIP, H.RING_FINGER_DIP, H.RING_FINGER_TIP],
                [H.PINKY_MCP, H.PINKY_PIP, H.PINKY_DIP, H.PINKY_TIP],
            ]
            for chain in chains:
                for a, b in zip(chain[:-1], chain[1:]):
                    pa = to_px(pts[a.value], w, h, mirror)
                    pb = to_px(pts[b.value], w, h, mirror)
                    seg_rect(mask, pa, pb, finger_w)

    if close_px > 0:
        k = odd_kernel(close_px)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if soft_edges_px > 0:
        s = odd_kernel(soft_edges_px)
        if s > 1:
            mask = cv2.GaussianBlur(mask, (s, s), 0)

    return (mask.astype(np.float32) / 255.0)


def build_segmentation_mask(seg_raw: np.ndarray, w: int, h: int, mirror: bool,
                            soft_edges_px: int) -> np.ndarray:
    if seg_raw is None:
        return np.zeros((h, w), dtype=np.float32)
    m = np.clip(seg_raw, 0.0, 1.0)
    if mirror:
        m = cv2.flip(m, 1)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    if soft_edges_px > 0:
        s = odd_kernel(soft_edges_px)
        if s > 1:
            m = cv2.GaussianBlur(m, (s, s), 0)
    return m.astype(np.float32)


def subtract_torso_legs_from_mask(mask_f: np.ndarray, lm_pose, w: int, h: int, mirror: bool,
                                  remove_torso: bool, remove_legs: bool) -> np.ndarray:
    """For segmentation: remove torso/legs using geometric rectangles."""
    if lm_pose is None or (not remove_torso and not remove_legs):
        return mask_f
    import mediapipe as _mp
    widths, centers, have, p = estimate_body_scale_and_widths(lm_pose, w, h, mirror)
    rm = np.zeros((h, w), dtype=np.uint8)

    # Torso
    if remove_torso and ("torso_top" in centers and "torso_bot" in centers):
        seg_rect(rm, centers["torso_top"], centers["torso_bot"], widths["torso"])

    # Legs
    if remove_legs:
        if have(_mp.solutions.pose.PoseLandmark.LEFT_HIP) and have(_mp.solutions.pose.PoseLandmark.LEFT_KNEE):
            seg_rect(rm, p(_mp.solutions.pose.PoseLandmark.LEFT_HIP), p(_mp.solutions.pose.PoseLandmark.LEFT_KNEE), widths["thigh"])
        if have(_mp.solutions.pose.PoseLandmark.LEFT_KNEE) and have(_mp.solutions.pose.PoseLandmark.LEFT_ANKLE):
            seg_rect(rm, p(_mp.solutions.pose.PoseLandmark.LEFT_KNEE), p(_mp.solutions.pose.PoseLandmark.LEFT_ANKLE), widths["shin"])
        if have(_mp.solutions.pose.PoseLandmark.RIGHT_HIP) and have(_mp.solutions.pose.PoseLandmark.RIGHT_KNEE):
            seg_rect(rm, p(_mp.solutions.pose.PoseLandmark.RIGHT_HIP), p(_mp.solutions.pose.PoseLandmark.RIGHT_KNEE), widths["thigh"])
        if have(_mp.solutions.pose.PoseLandmark.RIGHT_KNEE) and have(_mp.solutions.pose.PoseLandmark.RIGHT_ANKLE):
            seg_rect(rm, p(_mp.solutions.pose.PoseLandmark.RIGHT_KNEE), p(_mp.solutions.pose.PoseLandmark.RIGHT_ANKLE), widths["shin"])

    # Subtract
    rm = cv2.GaussianBlur(rm, (odd_kernel(5), odd_kernel(5)), 0)
    mask_u8 = (np.clip(mask_f, 0.0, 1.0) * 255).astype(np.uint8)
    inv_rm = cv2.bitwise_not(rm)
    mask_u8 = cv2.bitwise_and(mask_u8, inv_rm)
    return (mask_u8.astype(np.float32) / 255.0)


def composite_with_mask(layer1: np.ndarray, layer2: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """mask in [0..1] or uint8 [0..255]."""
    if layer2 is None or mask is None:
        return layer1
    if mask.dtype != np.uint8:
        mask_u8 = (np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        mask_u8 = mask
    inv = cv2.bitwise_not(mask_u8)
    mask3 = cv2.merge([mask_u8, mask_u8, mask_u8])
    inv3 = cv2.merge([inv, inv, inv])
    a = cv2.multiply(layer1, inv3, scale=1.0/255.0)
    b = cv2.multiply(layer2, mask3, scale=1.0/255.0)
    return cv2.add(a, b)


# =========================================
# Fancy orbs (slow pulse + drifting aura)
# =========================================

def sin01(x: float) -> float:
    return 0.5 * (1.0 + np.sin(x))


def draw_pretty_orb(canvas: np.ndarray,
                    cx: int, cy: int,
                    color_bgr: Tuple[int, int, int],
                    t_ms: int,
                    base_r: int, max_r: int,
                    pulse_ms: int,
                    drift_dx: float, drift_dy: float):
    """
    Multi-layer orb:
      - outer aura (low intensity, larger, drifting)
      - mid halo (medium intensity)
      - bright core
    All drawn inside a tight ROI for performance.
    """
    h, w = canvas.shape[:2]
    t = t_ms / 1000.0

    # Slow pulse
    p = sin01((t_ms % max(1, pulse_ms)) * (2.0 * np.pi / max(1.0, pulse_ms)))
    r_core = int(round(base_r + 0.35 * (max_r - base_r) * p))
    r_halo = int(round(base_r + 0.80 * (max_r - base_r) * p))
    r_aura = int(round(max_r + 8 + 6 * np.sin(2.0 * np.pi * 0.35 * t)))

    # Drift center
    cx2 = int(round(cx + drift_dx))
    cy2 = int(round(cy + drift_dy))

    R = max(r_aura, r_halo, r_core) + 6
    x0 = max(0, cx2 - R); y0 = max(0, cy2 - R)
    x1 = min(w, cx2 + R); y1 = min(h, cy2 + R)
    if x1 <= x0 or y1 <= y0:
        return

    roi = canvas[y0:y1, x0:x1]
    roi_h, roi_w = roi.shape[:2]
    ox, oy = cx2 - x0, cy2 - y0

    # Build grayscale layers
    aura = np.zeros((roi_h, roi_w), dtype=np.uint8)
    halo = np.zeros((roi_h, roi_w), dtype=np.uint8)
    core = np.zeros((roi_h, roi_w), dtype=np.uint8)

    cv2.circle(aura, (ox, oy), max(4, r_aura), 70, -1, lineType=cv2.LINE_AA)
    cv2.circle(halo, (ox, oy), max(3, r_halo), 160, -1, lineType=cv2.LINE_AA)
    cv2.circle(core, (ox, oy), max(2, r_core), 255, -1, lineType=cv2.LINE_AA)

    # Blur for softness (kernels dependent on radius)
    k_a = odd_kernel(max(5, (r_aura // 2) | 1))
    k_h = odd_kernel(max(5, (r_halo // 3) | 1))
    k_c = odd_kernel(3)

    aura  = cv2.GaussianBlur(aura, (k_a, k_a), 0)
    halo  = cv2.GaussianBlur(halo, (k_h, k_h), 0)
    core  = cv2.GaussianBlur(core, (k_c, k_c), 0)

    # Tint & composite: aura (35%), halo (75%), core (100%)
    b, g, r = color_bgr
    def tint(gray, mult):
        lay = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
        lay[..., 0] = (gray.astype(np.uint16) * int(b * mult)) // 255
        lay[..., 1] = (gray.astype(np.uint16) * int(g * mult)) // 255
        lay[..., 2] = (gray.astype(np.uint16) * int(r * mult)) // 255
        return lay

    lay_a = tint(aura, 0.35)
    lay_h = tint(halo, 0.75)
    lay_c = tint(core, 1.00)

    tmp = cv2.add(roi, lay_a)
    tmp = cv2.add(tmp, lay_h)
    tmp = cv2.add(tmp, lay_c)

    # Subtle white rim for sparkle
    cv2.circle(tmp, (ox, oy), max(2, r_core), (255, 255, 255), 1, cv2.LINE_AA)

    canvas[y0:y1, x0:x1] = tmp


def collect_touch_points_px(hands: List[dict], w: int, h: int, mirror: bool) -> List[Tuple[float, float]]:
    if not hands:
        return []
    idxs = [H.INDEX_FINGER_TIP, H.MIDDLE_FINGER_TIP, H.THUMB_TIP]
    pts = []
    for hand in hands:
        for idx in idxs:
            u, v = hand["points"][idx.value]
            x, y = to_px((u, v), w, h, mirror)
            pts.append((x, y))
    return pts


# =========================================
# Config
# =========================================

@dataclass
class SpotCfg:
    x: float
    y: float
    color: str


@dataclass
class Config:
    # IO / window
    camera_index: int = 0
    window_title: str = "Intro - Gujarat Inside Silhouette"
    fullscreen: bool = True
    output_width: int = 1920
    output_height: int = 1080
    fit_to_screen: bool = True
    cap_width: int = 640
    cap_height: int = 360

    # Control / mask (geom defaults: only head + arms)
    mirror_input: bool = True
    mask_geometric: bool = True       # press T to toggle geom <-> seg
    hands_in_mask: bool = True
    geom_include_torso: bool = False
    geom_include_legs: bool = False
    geom_include_arms: bool = True
    geom_include_head: bool = True
    geom_connect_head_neck: bool = False
    mask_soft_edges_px: int = 3
    mask_close_px: int = 3
    mask_ema: float = 0.0

    # Trackers & perf
    hands_max_num: int = 1
    hands_input_width: int = 256
    hands_every_n_frames: int = 1
    pose_model_complexity_geom: int = 0
    pose_model_complexity_seg: int = 0
    pose_input_width_geom: int = 256
    pose_input_width_seg: int = 256
    pose_every_n_frames: int = 1
    pose_max_fps: int = 30            # smooth overlay

    # Slideshow (inside mask)
    overlay_folder: str = "GJ"
    overlay_images_per_sec: float = 30.0
    overlay_use_crossfade: bool = True
    prefetch_margin: int = 8

    # Spots
    spots: List[SpotCfg] = None
    spot_glow_base_radius_px: int = 18
    spot_glow_max_radius_px: int = 48
    spot_pulse_ms: int = 2200               # slower pulse
    spot_touch_radius_px: int = 96
    spot_aura_shift_px: int = 10            # max random drift in px
    spot_appear_sound_file: str = "spot_appear.mp3"
    spot_disappear_sound_file: str = "spot_disappear.mp3"
    spot_sound_volume: float = 0.9


def load_config(path: str) -> Config:
    config_path = Path(path).expanduser().resolve()
    config_dir = config_path.parent

    with config_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    def _get(k, d): return raw.get(k, d)

    # Spots
    spots_raw = raw.get("spots", [])
    spots = []
    for s in spots_raw:
        x = float(s["x"]); y = float(s["y"])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(f"Spot coords must be normalized in [0,1], got ({x},{y}).")
        spots.append(SpotCfg(x=x, y=y, color=str(s.get("color", "cyan"))))

    # Validate overlay folder
    folder = resolve_config_path(_get("overlay_folder", "GJ"), config_dir)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"overlay_folder not found: {folder}")
    if not list_images_sorted(folder):
        raise ValueError(f"No images found in overlay_folder: {folder}")

    return Config(
        camera_index=int(_get("camera_index", 0)),
        window_title=str(_get("window_title", "Intro - Gujarat Inside Silhouette")),
        fullscreen=bool(_get("fullscreen", True)),
        output_width=int(_get("output_width", 1920)),
        output_height=int(_get("output_height", 1080)),
        fit_to_screen=bool(_get("fit_to_screen", True)),
        cap_width=int(_get("cap_width", 640)),
        cap_height=int(_get("cap_height", 360)),

        mirror_input=bool(_get("mirror_input", True)),
        mask_geometric=bool(_get("mask_geometric", True)),
        hands_in_mask=bool(_get("hands_in_mask", True)),

        geom_include_torso=bool(_get("geom_include_torso", False)),
        geom_include_legs=bool(_get("geom_include_legs", False)),
        geom_include_arms=bool(_get("geom_include_arms", True)),
        geom_include_head=bool(_get("geom_include_head", True)),
        geom_connect_head_neck=bool(_get("geom_connect_head_neck", False)),

        mask_soft_edges_px=int(_get("mask_soft_edges_px", 3)),
        mask_close_px=int(_get("mask_close_px", 3)),
        mask_ema=float(_get("mask_ema", 0.0)),

        hands_max_num=int(_get("hands_max_num", 1)),
        hands_input_width=int(_get("hands_input_width", 256)),
        hands_every_n_frames=int(_get("hands_every_n_frames", 1)),
        pose_model_complexity_geom=int(_get("pose_model_complexity_geom", 0)),
        pose_model_complexity_seg=int(_get("pose_model_complexity_seg", 0)),
        pose_input_width_geom=int(_get("pose_input_width_geom", 256)),
        pose_input_width_seg=int(_get("pose_input_width_seg", 256)),
        pose_every_n_frames=int(_get("pose_every_n_frames", 1)),
        pose_max_fps=int(_get("pose_max_fps", 30)),

        overlay_folder=folder,
        overlay_images_per_sec=float(_get("overlay_images_per_sec", 30.0)),
        overlay_use_crossfade=bool(_get("overlay_use_crossfade", True)),
        prefetch_margin=int(_get("prefetch_margin", 8)),

        spots=spots,
        spot_glow_base_radius_px=int(_get("spot_glow_base_radius_px", 18)),
        spot_glow_max_radius_px=int(_get("spot_glow_max_radius_px", 48)),
        spot_pulse_ms=int(_get("spot_pulse_ms", 2200)),
        spot_touch_radius_px=int(_get("spot_touch_radius_px", 96)),
        spot_aura_shift_px=int(_get("spot_aura_shift_px", 10)),
        spot_appear_sound_file=resolve_config_path(_get("spot_appear_sound_file", "spot_appear.mp3"), config_dir),
        spot_disappear_sound_file=resolve_config_path(_get("spot_disappear_sound_file", "spot_disappear.mp3"), config_dir),
        spot_sound_volume=float(_get("spot_sound_volume", 0.9)),
    )


# =========================================
# Simple SFX (only for spots)
# =========================================

class SwitchSound:
    """Tiny wrapper: pygame preferred, playsound fallback. Used only for spot SFX."""
    def __init__(self, path="", enabled=True, volume=0.9):
        self.enabled = bool(enabled and path)
        self.path = path
        self._backend = None
        self._pg = None
        self._sound = None
        self._playsound = None
        self._volume = float(clamp(volume, 0.0, 1.0))
        self._cache = {}
        if not self.enabled:
            return
        try:
            import pygame
            pygame.mixer.init()
            self._pg = pygame
            try:
                self._sound = pygame.mixer.Sound(self.path)
                self._sound.set_volume(self._volume)
                self._cache[self.path] = self._sound
            except Exception:
                self._sound = None
            self._backend = "pygame"
            return
        except Exception:
            self._backend = None
        try:
            from playsound import playsound as _playsound
            self._playsound = _playsound
            self._backend = "playsound"
        except Exception:
            self._backend = None  # silent

    def play(self, path: Optional[str] = None):
        if not self.enabled or self._backend is None:
            return
        eff_path = path or self.path
        try:
            if self._backend == "pygame" and self._pg is not None:
                snd = self._cache.get(eff_path)
                if snd is None:
                    snd = self._pg.mixer.Sound(eff_path)
                    snd.set_volume(self._volume)
                    self._cache[eff_path] = snd
                snd.play()
            elif self._backend == "playsound" and self._playsound is not None:
                import threading
                threading.Thread(target=self._playsound, args=(eff_path,), kwargs={}, daemon=True).start()
        except Exception:
            pass

    def close(self):
        pass


# =========================================
# Main - intro only
# =========================================

def main():
    parser = argparse.ArgumentParser(
        description="Run the Sangam Canvas explainer scene."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to the JSON config file.",
    )
    parser.add_argument("--width", type=int, default=None, help="Override output width.")
    parser.add_argument("--height", type=int, default=None, help="Override output height.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_w = args.width if args.width else cfg.output_width
    out_h = args.height if args.height else cfg.output_height

    # Camera
    cap = cv2.VideoCapture(cfg.camera_index)
    if cfg.cap_width > 0:  cap.set(cv2.CAP_PROP_FRAME_WIDTH,  cfg.cap_width)
    if cfg.cap_height > 0: cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.cap_height)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {cfg.camera_index}")

    # Trackers
    hands_tracker = HandsTracker(max_num_hands=cfg.hands_max_num,
                                 input_width=cfg.hands_input_width,
                                 every_n=cfg.hands_every_n_frames)

    pose_worker = AsyncPoseWorker(
        smooth_landmarks=False,
        model_complexity_geom=cfg.pose_model_complexity_geom,
        model_complexity_seg=cfg.pose_model_complexity_seg,
        input_width_geom=cfg.pose_input_width_geom,
        input_width_seg=cfg.pose_input_width_seg,
        every_n=cfg.pose_every_n_frames,
        use_geometric_initial=cfg.mask_geometric,
        max_fps=cfg.pose_max_fps
    )
    pose_worker.start()

    # SFX for spots only
    sfx_appear = SwitchSound(cfg.spot_appear_sound_file, enabled=bool(cfg.spot_appear_sound_file), volume=cfg.spot_sound_volume)
    sfx_disappear = SwitchSound(cfg.spot_disappear_sound_file, enabled=bool(cfg.spot_disappear_sound_file), volume=cfg.spot_sound_volume)

    # Window
    cv2.namedWindow(cfg.window_title, cv2.WINDOW_NORMAL)
    if cfg.fullscreen:
        try:
            cv2.setWindowProperty(cfg.window_title, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        except Exception:
            pass
    else:
        cv2.resizeWindow(cfg.window_title, out_w, out_h)

    # Load overlay images (Gujarat)
    overlay_paths = list_images_sorted(cfg.overlay_folder)
    n_imgs = len(overlay_paths)
    if n_imgs == 0:
        raise RuntimeError("No images found for overlay.")

    # Prefetcher
    prefetch = ImagePrefetcher()

    # Spots runtime state (+ drifting aura params)
    spots_state = []
    if cfg.spots:
        for sp in cfg.spots:
            spots_state.append({
                "spot": sp,
                "active": False,
                "gone": False,
                "appear_ms": 0,
                # aura drift params (random per spot)
                "phase_a": random.uniform(0, 2*np.pi),
                "phase_b": random.uniform(0, 2*np.pi),
                "freq_a": random.uniform(0.12, 0.30),  # Hz
                "freq_b": random.uniform(0.12, 0.30)   # Hz
            })
    next_spot_idx = 0

    start_ts = now_ms()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            # Run trackers (hands + pose)
            hands = hands_tracker.process(frame)
            pose_worker.post_frame(frame)
            lm_pose, seg_raw = pose_worker.get_results()

            # Build mask (geom OR seg, with torso/leg removal as needed)
            if cfg.mask_geometric:
                mask = build_person_rect_mask(
                    lm_pose, hands if cfg.hands_in_mask else None,
                    out_w, out_h, cfg.mirror_input,
                    cfg.mask_soft_edges_px, cfg.mask_close_px, cfg.hands_in_mask,
                    include_torso=cfg.geom_include_torso,
                    include_legs=cfg.geom_include_legs,
                    include_arms=cfg.geom_include_arms,
                    include_head=cfg.geom_include_head,
                    connect_head_neck=cfg.geom_connect_head_neck
                ) if lm_pose is not None else None
            else:
                mask = build_segmentation_mask(seg_raw, out_w, out_h, cfg.mirror_input, cfg.mask_soft_edges_px) if seg_raw is not None else None
                # Remove torso/legs from segmentation if disabled
                if mask is not None:
                    mask = subtract_torso_legs_from_mask(
                        mask, lm_pose, out_w, out_h, cfg.mirror_input,
                        remove_torso=not cfg.geom_include_torso,
                        remove_legs=not cfg.geom_include_legs
                    )

            # Black background
            layer1 = np.zeros((out_h, out_w, 3), dtype=np.uint8)

            # Overlay inside silhouette: slideshow from Gujarat.
            elapsed = (now_ms() - start_ts) / 1000.0
            ips = max(0.1, float(cfg.overlay_images_per_sec))
            prog = elapsed * ips
            i0 = int(np.floor(prog)) % n_imgs
            i1 = (i0 + 1) % n_imgs
            frac = float(prog - np.floor(prog))

            layer2 = np.zeros_like(layer1)
            if cfg.overlay_use_crossfade and i0 != i1:
                img0 = load_image_cached(overlay_paths[i0], out_w, out_h, cfg.fit_to_screen)
                img1 = load_image_cached(overlay_paths[i1], out_w, out_h, cfg.fit_to_screen)
                cv2.addWeighted(img1, frac, img0, 1.0 - frac, 0.0, layer2)
            else:
                layer2[:] = load_image_cached(overlay_paths[i0], out_w, out_h, cfg.fit_to_screen)

            # Prefetch ring around indices
            idxs = list(range(i0 - cfg.prefetch_margin, i1 + cfg.prefetch_margin + 1))
            pf_paths = [overlay_paths[k % n_imgs] for k in idxs]
            prefetch.prefetch_paths(pf_paths, out_w, out_h, cfg.fit_to_screen)

            # Composite
            canvas = layer1
            if mask is not None:
                mask_u8 = (np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)
                canvas = composite_with_mask(layer1, layer2, mask_u8)

            # Draw active spots (fancy glow) + touch to hide
            if spots_state:
                nowm = now_ms()
                t_sec = nowm / 1000.0
                # Draw
                for st in spots_state:
                    if not st["active"] or st["gone"]:
                        continue
                    sp = st["spot"]
                    cx = int(sp.x * out_w); cy = int(sp.y * out_h)
                    color_bgr = parse_color_to_bgr(sp.color)

                    # drifting aura (small random wander)
                    amp = float(cfg.spot_aura_shift_px)
                    dx = amp * np.sin(2.0 * np.pi * st["freq_a"] * t_sec + st["phase_a"])
                    dy = amp * np.cos(2.0 * np.pi * st["freq_b"] * t_sec + st["phase_b"])

                    draw_pretty_orb(canvas, cx, cy, color_bgr,
                                    nowm,
                                    cfg.spot_glow_base_radius_px,
                                    cfg.spot_glow_max_radius_px,
                                    cfg.spot_pulse_ms,
                                    dx, dy)

                # Touch detection (index/middle/thumb tips)
                if hands:
                    touch_pts = collect_touch_points_px(hands, out_w, out_h, cfg.mirror_input)
                    if touch_pts:
                        R = float(cfg.spot_touch_radius_px)
                        R2 = R * R
                        for st in spots_state:
                            if not st["active"] or st["gone"]:
                                continue
                            sp = st["spot"]
                            cx = sp.x * out_w; cy = sp.y * out_h
                            touched = any(((px - cx) ** 2 + (py - cy) ** 2) <= R2 for (px, py) in touch_pts)
                            if touched:
                                st["active"] = False
                                st["gone"] = True
                                sfx_disappear.play(cfg.spot_disappear_sound_file)

            # Show
            cv2.imshow(cfg.window_title, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')):
                break
            elif key in (ord('t'), ord('T')):
                cfg.mask_geometric = not cfg.mask_geometric
                pose_worker.set_mode(cfg.mask_geometric)
            elif key in (ord('k'), ord('K')):
                if next_spot_idx < len(spots_state):
                    st = spots_state[next_spot_idx]
                    st["active"] = True
                    st["gone"] = False
                    st["appear_ms"] = now_ms()
                    next_spot_idx += 1
                    sfx_appear.play(cfg.spot_appear_sound_file)

    finally:
        cap.release()
        cv2.destroyAllWindows()
        try:
            pose_worker.stop()
        except Exception:
            pass
        try:
            sfx_appear.close()
            sfx_disappear.close()
        except Exception:
            pass
        prefetch.close()


if __name__ == "__main__":
    # Keys: Q = quit, T = Geom/Seg mask, K = reveal next orb
    main()
