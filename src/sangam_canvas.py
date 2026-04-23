"""Sangam Canvas interactive region player.

This is the production entry point for the installation. A webcam-tracked
right wrist selects one of the configured screen regions and scrubs through
that region's image sequence. In wrist mode, a live pose mask can reveal a
second region inside the participant's silhouette.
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

# ---------- OpenCV speed tweaks ----------
cv2.setUseOptimized(True)

# =========================================
# Utilities
# =========================================

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "sangam_canvas.json"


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


def ensure_non_overlapping(rects: List[Tuple[float, float, float, float]]):
    """Raise if any rectangles overlap; touching edges is okay."""
    def overlap(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)
    n = len(rects)
    for i in range(n):
        for j in range(i + 1, n):
            if overlap(rects[i], rects[j]):
                raise ValueError(f"Configured regions {i} and {j} overlap; they must be disjoint.")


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
    """Stretch image to exactly target (w,h); may distort aspect."""
    target_w, target_h = target_wh
    if target_w <= 0 or target_h <= 0:
        return img
    return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)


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


def triangular_fade_alpha(elapsed_ms: int, total_ms: int) -> float:
    """0 -> 1 -> 0 over total_ms (triangle wave)."""
    if total_ms <= 0 or elapsed_ms < 0 or elapsed_ms > total_ms:
        return 0.0
    t = elapsed_ms / total_ms
    return 1.0 - abs(2.0 * t - 1.0)


def odd_kernel(k: int) -> int:
    if k <= 0:
        return 0
    return k if k % 2 == 1 else k + 1


def landmark_index(idx) -> int:
    return idx.value if hasattr(idx, "value") else int(idx)


def parse_cv2_font(name: str) -> int:
    """
    Convert a string like "HERSHEY_SIMPLEX" or "HERSHEY_TRIPLEX|ITALIC"
    into an OpenCV font face constant.
    """
    base = str(name or "").upper().strip()
    italic = False
    if "ITALIC" in base:
        italic = True
        base = base.replace("ITALIC", "")
        base = base.replace("|", "").strip()

    mapping = {
        "HERSHEY_PLAIN": cv2.FONT_HERSHEY_PLAIN,
        "HERSHEY_SIMPLEX": cv2.FONT_HERSHEY_SIMPLEX,
        "HERSHEY_DUPLEX": cv2.FONT_HERSHEY_DUPLEX,
        "HERSHEY_COMPLEX": cv2.FONT_HERSHEY_COMPLEX,
        "HERSHEY_TRIPLEX": cv2.FONT_HERSHEY_TRIPLEX,
        "HERSHEY_COMPLEX_SMALL": cv2.FONT_HERSHEY_COMPLEX_SMALL,
        "HERSHEY_SCRIPT_SIMPLEX": cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
        "HERSHEY_SCRIPT_COMPLEX": cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
    }
    face = mapping.get(base, cv2.FONT_HERSHEY_SIMPLEX)
    if italic:
        face |= cv2.FONT_ITALIC
    return face


def draw_center_text_alpha(dst: np.ndarray, text: str, alpha: float,
                           *, font: int, font_scale: float,
                           text_thickness: int, outline_thickness: int):
    """
    Centered text with alpha blend. White text with a red outline.
    Thickness of the white fill and red outline are independently controllable.
    """
    if alpha <= 0.0 or not text:
        return
    overlay = dst.copy()
    h, w = dst.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, font, float(font_scale), int(max(1, text_thickness)))
    x = (w - tw) // 2
    y = (h + th) // 2

    # Red outline
    if outline_thickness > 0:
        cv2.putText(overlay, text, (x, y), font, float(font_scale),
                    (0, 0, 255), int(outline_thickness), cv2.LINE_AA)
    # White fill
    cv2.putText(overlay, text, (x, y), font, float(font_scale),
                (255, 255, 255), int(max(1, text_thickness)), cv2.LINE_AA)
    cv2.addWeighted(overlay, float(clamp(alpha, 0.0, 1.0)), dst, 1.0 - float(clamp(alpha, 0.0, 1.0)), 0, dst)


def composite_with_mask(layer1: np.ndarray, layer2: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Faster integer compositing using mask in [0..1] or uint8 [0..255].
    dst = layer1 * (1 - a) + layer2 * a
    """
    if layer2 is None:
        return layer1
    if mask is None:
        return layer1
    if mask.dtype != np.uint8:
        m = np.clip(mask, 0.0, 1.0)
        mask_u8 = (m * 255.0).astype(np.uint8)
    else:
        mask_u8 = mask
    inv = cv2.bitwise_not(mask_u8)
    mask3 = cv2.merge([mask_u8, mask_u8, mask_u8])
    inv3 = cv2.merge([inv, inv, inv])
    a = cv2.multiply(layer1, inv3, scale=1.0/255.0)
    b = cv2.multiply(layer2, mask3, scale=1.0/255.0)
    out = cv2.add(a, b)
    return out


def build_center_text_mask(w: int, h: int, text: str, font: int, font_scale: float,
                           text_thickness: int, outline_thickness: int) -> np.ndarray:
    """Returns uint8 mask where the rendered text occupies 255-valued pixels."""
    mask = np.zeros((h, w), dtype=np.uint8)
    if not text:
        return mask
    (tw, th), _ = cv2.getTextSize(text, font, float(font_scale), int(max(1, text_thickness)))
    x = (w - tw) // 2
    y = (h + th) // 2
    if outline_thickness > 0:
        cv2.putText(mask, text, (x, y), font, float(font_scale), 255, int(outline_thickness), cv2.LINE_AA)
    cv2.putText(mask, text, (x, y), font, float(font_scale), 255, int(max(1, text_thickness)), cv2.LINE_AA)
    return mask

# =========================================
# Data & config
# =========================================

@dataclass
class Region:
    name: str
    folder: str
    x1: float
    y1: float
    x2: float
    y2: float
    image_paths: List[str]
    switch_sound_file: Optional[str] = None


@dataclass
class Config:
    mirror_input: bool = True
    use_crossfade: bool = True
    fade_ms: int = 1000
    ema_smoothing: float = 0.4
    mouse_control: bool = False  # Start in mouse mode if true
    camera_index: int = 0
    window_title: str = "Region Image Player"
    debug_overlay: bool = True
    fullscreen: bool = True

    # Output
    output_width: int = 1280
    output_height: int = 720
    fit_to_screen: bool = False

    # Camera capture (perf)
    cap_width: int = 960
    cap_height: int = 540

    # Pose/Hands perf knobs
    hands_max_num: int = 1
    hands_input_width: int = 320
    hands_every_n_frames: int = 1

    pose_model_complexity_geom: int = 0
    pose_model_complexity_seg: int = 1
    pose_input_width_geom: int = 352
    pose_input_width_seg: int = 352
    pose_every_n_frames: int = 2
    pose_max_fps: int = 12

    # Mask
    mask_geometric: bool = True
    use_pose_mask: bool = True
    mask_soft_edges_px: int = 7
    mask_close_px: int = 5
    mask_ema: float = 0.0
    pose_smooth_landmarks: bool = False
    enable_alt_layer: bool = True

    # Outline (person mask outline)
    mask_draw_outline: bool = True
    mask_outline_color: str = "white"
    mask_outline_thickness: int = 4

    # Fingers in geometric mode
    hands_in_mask: bool = True

    # Overlay text controls (region switch title)
    overlay_font: str = "HERSHEY_SIMPLEX"
    overlay_font_scale: float = 2.0
    overlay_font_thickness: int = 5        # white fill thickness
    overlay_outline_thickness: int = 6      # red border thickness

    # Switch sound (mp3) on region change
    switch_sound_enabled: bool = True
    switch_sound_file: str = "switch.mp3"
    switch_sound_volume: float = 0.9

    # Intro screen + music
    intro_enabled: bool = False
    intro_region_name: Optional[str] = None
    intro_region_index: Optional[int] = None
    intro_duration_ms: int = 0
    intro_fade_ms: int = 800
    intro_images_per_sec: float = 30.0
    intro_use_crossfade: bool = True
    intro_text: str = "TITLE"
    intro_font: str = "HERSHEY_TRIPLEX"
    intro_font_scale: float = 1.0
    intro_text_thickness: int = 2
    intro_outline_thickness: int = 5

    intro_music_enabled: bool = False
    intro_music_file: str = ""
    intro_music_volume: float = 0.9
    intro_music_loop: bool = False

    # Image prefetch
    prefetch_margin: int = 8

    # UI FPS meter
    fps_smoothing: float = 0.9

    regions: List[Region] = None


def load_config(path: str) -> Config:
    config_path = Path(path).expanduser().resolve()
    config_dir = config_path.parent

    with config_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    regions = []
    rects = []
    for r in raw["regions"]:
        x1, y1, x2, y2 = float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError(f"Region '{r['name']}' coords must be in [0,1] and x1<x2, y1<y2.")
        rects.append((x1, y1, x2, y2))
        folder = resolve_config_path(r["folder"], config_dir)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Region '{r['name']}' folder not found: {folder}")
        paths = list_images_sorted(folder)
        if not paths:
            raise ValueError(f"Region '{r['name']}' has no images in folder: {folder}")
        sfx_value = r.get("switch_sound_file") if isinstance(r, dict) else None
        sfx = resolve_config_path(sfx_value, config_dir) if sfx_value else None
        regions.append(Region(r["name"], folder, x1, y1, x2, y2, paths, sfx))

    ensure_non_overlapping(rects)

    def _get(k, default):
        return raw.get(k, default)

    intro = raw.get("intro", {})

    def _intro(k, default):
        return intro.get(k, raw.get(f"intro_{k}", default))

    return Config(
        mirror_input=bool(_get("mirror_input", True)),
        use_crossfade=bool(_get("use_crossfade", True)),
        mouse_control=bool(_get("mouse_control", False)),
        fade_ms=int(_get("fade_ms", 1000)),
        ema_smoothing=float(_get("ema_smoothing", 0.4)),
        camera_index=int(_get("camera_index", 0)),
        window_title=str(_get("window_title", "Region Image Player")),
        debug_overlay=bool(_get("debug_overlay", True)),
        fullscreen=bool(_get("fullscreen", True)),

        output_width=int(_get("output_width", 1280)),
        output_height=int(_get("output_height", 720)),
        fit_to_screen=bool(_get("fit_to_screen", False)),

        cap_width=int(_get("cap_width", 960)),
        cap_height=int(_get("cap_height", 540)),

        hands_max_num=int(_get("hands_max_num", 1)),
        hands_input_width=int(_get("hands_input_width", 320)),
        hands_every_n_frames=int(_get("hands_every_n_frames", 1)),

        pose_model_complexity_geom=int(_get("pose_model_complexity_geom", 0)),
        pose_model_complexity_seg=int(_get("pose_model_complexity_seg", 1)),
        pose_input_width_geom=int(_get("pose_input_width_geom", 352)),
        pose_input_width_seg=int(_get("pose_input_width_seg", 352)),
        pose_every_n_frames=int(_get("pose_every_n_frames", 2)),
        pose_max_fps=int(_get("pose_max_fps", 12)),

        mask_geometric=bool(_get("mask_geometric", True)),
        use_pose_mask=bool(_get("use_pose_mask", True)),
        mask_soft_edges_px=int(_get("mask_soft_edges_px", 7)),
        mask_close_px=int(_get("mask_close_px", 5)),
        mask_ema=float(_get("mask_ema", 0.0)),
        pose_smooth_landmarks=bool(_get("pose_smooth_landmarks", False)),
        enable_alt_layer=bool(_get("enable_alt_layer", True)),

        mask_draw_outline=bool(_get("mask_draw_outline", True)),
        mask_outline_color=_get("mask_outline_color", "white"),
        mask_outline_thickness=int(_get("mask_outline_thickness", 4)),

        hands_in_mask=bool(_get("hands_in_mask", True)),

        overlay_font=str(_get("overlay_font", "HERSHEY_SIMPLEX")),
        overlay_font_scale=float(_get("overlay_font_scale", 2.0)),
        overlay_font_thickness=int(_get("overlay_font_thickness", 5)),
        overlay_outline_thickness=int(_get("overlay_outline_thickness", 6)),

        switch_sound_enabled=bool(_get("switch_sound_enabled", True)),
        switch_sound_file=resolve_config_path(_get("switch_sound_file", "switch.mp3"), config_dir),
        switch_sound_volume=float(_get("switch_sound_volume", 0.9)),

        intro_enabled=bool(_intro("enabled", False)),
        intro_region_name=_intro("region_name", None),
        intro_region_index=int(_intro("region_index", -1)) if _intro("region_index", None) is not None else None,
        intro_duration_ms=int(_intro("duration_ms", 0)),
        intro_fade_ms=int(_intro("fade_ms", 800)),
        intro_images_per_sec=float(_intro("images_per_sec", 30.0)),
        intro_use_crossfade=bool(_intro("use_crossfade", True)),
        intro_text=str(_intro("text", "TITLE")),
        intro_font=str(_intro("font", "HERSHEY_TRIPLEX")),
        intro_font_scale=float(_intro("font_scale", 1.0)),
        intro_text_thickness=int(_intro("text_thickness", 2)),
        intro_outline_thickness=int(_intro("outline_thickness", 5)),

        intro_music_enabled=bool(_intro("music_enabled", _get("intro_music_enabled", False))),
        intro_music_file=resolve_config_path(_intro("music_file", _get("intro_music_file", "")), config_dir),
        intro_music_volume=float(_intro("music_volume", _get("intro_music_volume", 0.9))),
        intro_music_loop=bool(_intro("music_loop", _get("intro_music_loop", False))),

        prefetch_margin=int(_get("prefetch_margin", 8)),
        fps_smoothing=float(_get("fps_smoothing", 0.9)),
        regions=regions
    )


# =========================================
# Image cache + async prefetch
# =========================================

@lru_cache(maxsize=512)
def load_image_cached(path: str, target_w: int, target_h: int, fit_to_screen: bool) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)
    return stretch(img, (target_w, target_h)) if fit_to_screen else letterbox(img, (target_w, target_h))


class ImagePrefetcher:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1)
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
# Regions
# =========================================

def point_in_region(x: float, y: float, r: Region) -> bool:
    return r.x1 <= x <= r.x2 and r.y1 <= y <= r.y2


def find_region(x: float, y: float, regions: List[Region]) -> Optional[Region]:
    for r in regions:
        if point_in_region(x, y, r):
            return r
    return None


def region_t_x(x: float, r: Region) -> float:
    return clamp((x - r.x1) / max(1e-6, (r.x2 - r.x1)), 0.0, 1.0)


def image_indices_for_t(t: float, count: int) -> Tuple[int, int, float]:
    if count <= 0:
        return 0, 0, 0.0
    fidx = t * (count - 1)
    i0 = int(np.floor(fidx))
    i1 = min(i0 + 1, count - 1)
    frac = float(fidx - i0)
    return i0, i1, frac


def pick_alt_region(current: Optional[Region], regions: List[Region]) -> Optional[Region]:
    pool = [r for r in regions if r is not current]
    return random.choice(pool) if pool else None


# =========================================
# MediaPipe trackers (downscaled + frame-skipping)
# =========================================

mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose

H = mp_hands.HandLandmark


class HandsTracker:
    def __init__(self, max_num_hands=1, input_width=320, every_n=1):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=int(max_num_hands),
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.input_width = int(input_width)
        self.every_n = max(1, int(every_n))
        self._counter = 0
        self._last_right = None
        self._last_hands = []

    def process(self, bgr_frame: np.ndarray):
        self._counter += 1
        if self.every_n > 1 and (self._counter % self.every_n != 0):
            return self._last_right, self._last_hands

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
        right_wrist = None
        if res.multi_hand_landmarks and res.multi_handedness:
            for handedness, lm in zip(res.multi_handedness, res.multi_hand_landmarks):
                label = handedness.classification[0].label  # 'Left'/'Right'
                pts = [(lm.landmark[i].x, lm.landmark[i].y) for i in range(21)]
                hands.append({"label": label, "points": pts})
                if label.lower() == "right":
                    wpt = lm.landmark[H.WRIST]
                    right_wrist = (float(wpt.x), float(wpt.y))
        if right_wrist is None and hands:
            wpt = hands[0]["points"][H.WRIST.value]
            right_wrist = (float(wpt[0]), float(wpt[1]))

        self._last_right, self._last_hands = right_wrist, hands
        return right_wrist, hands


class PoseTracker:
    def __init__(self, smooth_landmarks: bool, enable_segmentation: bool, model_complexity: int, input_width: int, every_n: int):
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=int(model_complexity),
            enable_segmentation=enable_segmentation,
            smooth_landmarks=smooth_landmarks,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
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


# =========================================
# Pose worker (background thread with max-FPS)
# =========================================

class AsyncPoseWorker:
    """
    Runs MediaPipe Pose (geom or segmentation) in a worker thread at up to max_fps.
    - post_frame(frame): push latest frame (non-blocking).
    - set_mode(use_geometric: bool).
    - set_max_fps(int).
    - get_results(): returns (lm_pose, seg_raw).
    """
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

            # Throttle to max_fps
            max_fps = 0
            with self._lock:
                max_fps = self._max_fps
            if max_fps > 0:
                min_dt = 1.0 / max_fps
                now = time.perf_counter()
                if (now - last_ts) < min_dt:
                    # Not yet time to run another inference
                    time.sleep(min_dt - (now - last_ts))
                # continue to try once per min_dt

            frame = None
            use_geom = True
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
# Geometric person mask (oval + rectangles)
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
        i = landmark_index(idx)
        return (i < len(lm_pose)) and (lm_pose[i][2] > 0.4)

    def p(idx) -> Tuple[float, float]:
        x, y, _ = lm_pose[landmark_index(idx)]
        return to_px((x, y), w, h, mirror)

    cands = []
    shoulder_w = None
    hip_w = None

    # shoulder width
    import mediapipe as _mp
    if have(_mp.solutions.pose.PoseLandmark.LEFT_SHOULDER) and have(_mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER):
        ls, rs = p(_mp.solutions.pose.PoseLandmark.LEFT_SHOULDER), p(_mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER)
        shoulder_w = dist_px(ls, rs); cands.append(shoulder_w)
    # hip width
    if have(_mp.solutions.pose.PoseLandmark.LEFT_HIP) and have(_mp.solutions.pose.PoseLandmark.RIGHT_HIP):
        lh, rh = p(_mp.solutions.pose.PoseLandmark.LEFT_HIP), p(_mp.solutions.pose.PoseLandmark.RIGHT_HIP)
        hip_w = dist_px(lh, rh); cands.append(hip_w)

    # torso length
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
                           soft_edges_px: int, close_px: int, hands_in_mask: bool) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if lm_pose is None:
        return mask.astype(np.float32)

    import mediapipe as _mp
    widths, centers, have, p = estimate_body_scale_and_widths(lm_pose, w, h, mirror)

    # Torso + neck
    if "torso_top" in centers and "torso_bot" in centers:
        seg_rect(mask, centers["torso_top"], centers["torso_bot"], widths["torso"])
        if have(_mp.solutions.pose.PoseLandmark.NOSE):
            nose = p(_mp.solutions.pose.PoseLandmark.NOSE)
            neck_top = (centers["torso_top"][0] * 0.6 + nose[0] * 0.4,
                        centers["torso_top"][1] * 0.6 + nose[1] * 0.4)
            seg_rect(mask, neck_top, centers["torso_top"], widths["neck"])

    # Arms
    if have(_mp.solutions.pose.PoseLandmark.LEFT_SHOULDER) and have(_mp.solutions.pose.PoseLandmark.LEFT_ELBOW):
        seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.LEFT_SHOULDER), p(_mp.solutions.pose.PoseLandmark.LEFT_ELBOW), widths["upper_arm"])
    if have(_mp.solutions.pose.PoseLandmark.LEFT_ELBOW) and have(_mp.solutions.pose.PoseLandmark.LEFT_WRIST):
        seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.LEFT_ELBOW), p(_mp.solutions.pose.PoseLandmark.LEFT_WRIST), widths["forearm"])
    if have(_mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER) and have(_mp.solutions.pose.PoseLandmark.RIGHT_ELBOW):
        seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER), p(_mp.solutions.pose.PoseLandmark.RIGHT_ELBOW), widths["upper_arm"])
    if have(_mp.solutions.pose.PoseLandmark.RIGHT_ELBOW) and have(_mp.solutions.pose.PoseLandmark.RIGHT_WRIST):
        seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.RIGHT_ELBOW), p(_mp.solutions.pose.PoseLandmark.RIGHT_WRIST), widths["forearm"])

    # Legs
    if have(_mp.solutions.pose.PoseLandmark.LEFT_HIP) and have(_mp.solutions.pose.PoseLandmark.LEFT_KNEE):
        seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.LEFT_HIP), p(_mp.solutions.pose.PoseLandmark.LEFT_KNEE), widths["thigh"])
    if have(_mp.solutions.pose.PoseLandmark.LEFT_KNEE) and have(_mp.solutions.pose.PoseLandmark.LEFT_ANKLE):
        seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.LEFT_KNEE), p(_mp.solutions.pose.PoseLandmark.LEFT_ANKLE), widths["shin"])
    if have(_mp.solutions.pose.PoseLandmark.RIGHT_HIP) and have(_mp.solutions.pose.PoseLandmark.RIGHT_KNEE):
        seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.RIGHT_HIP), p(_mp.solutions.pose.PoseLandmark.RIGHT_KNEE), widths["thigh"])
    if have(_mp.solutions.pose.PoseLandmark.RIGHT_KNEE) and have(_mp.solutions.pose.PoseLandmark.RIGHT_ANKLE):
        seg_rect(mask, p(_mp.solutions.pose.PoseLandmark.RIGHT_KNEE), p(_mp.solutions.pose.PoseLandmark.RIGHT_ANKLE), widths["shin"])

    # Head oval
    ear_pts = []
    if have(_mp.solutions.pose.PoseLandmark.LEFT_EAR):  ear_pts.append(p(_mp.solutions.pose.PoseLandmark.LEFT_EAR))
    if have(_mp.solutions.pose.PoseLandmark.RIGHT_EAR): ear_pts.append(p(_mp.solutions.pose.PoseLandmark.RIGHT_EAR))
    if ear_pts:
        cx = float(np.mean([e[0] for e in ear_pts])); cy = float(np.mean([e[1] for e in ear_pts]))
        if len(ear_pts) == 2:
            dx = ear_pts[1][0] - ear_pts[0][0]; dy = ear_pts[1][1] - ear_pts[0][1]
            angle = np.degrees(np.arctan2(dy, dx))
        else:
            angle = 0.0
        axes = (int(widths["head_axes_x"]), int(widths["head_axes_y"]))
        cv2.ellipse(mask, (int(cx), int(cy)), axes, angle, 0, 360, 255, -1)

    # Fingers & palm
    if hands_in_mask and hands:
        for hand in hands:
            pts = hand["points"]
            if len(pts) != 21: continue
            idx = to_px(pts[H.INDEX_FINGER_MCP.value], w, h, mirror)
            pky = to_px(pts[H.PINKY_MCP.value], w, h, mirror)
            wrist = to_px(pts[H.WRIST.value], w, h, mirror)
            palm_w = max(6.0, dist_px(idx, pky) * 0.60)
            finger_w = max(4.0, dist_px(idx, pky) * 0.25)
            for mcp in [H.THUMB_CMC, H.INDEX_FINGER_MCP, H.MIDDLE_FINGER_MCP, H.RING_FINGER_MCP, H.PINKY_MCP]:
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


# =========================================
# Segmentation mask (Pose)
# =========================================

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


# =========================================
# Switch sound (lightweight SFX)
# =========================================

class SwitchSound:
    """
    Plays a short SFX (e.g., 'switch.mp3') asynchronously on region change.
    Prefers pygame.mixer; falls back to playsound in a background thread.
    """
    def __init__(self, path="switch.mp3", enabled=True, volume=0.9):
        self.enabled = bool(enabled)
        self.path = path
        self._backend = None
        self._pg = None
        self._sound = None
        self._playsound = None
        self._volume = float(clamp(volume, 0.0, 1.0))
        self._cache = {}

        if not self.enabled:
            return

        # Preferred: pygame
        try:
            import pygame
            if not pygame.mixer.get_init():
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

        # Fallback: playsound (no volume control)
        try:
            from playsound import playsound as _playsound
            self._playsound = _playsound
            self._backend = "playsound"
        except Exception:
            self._backend = None
            print("Switch sound disabled: install 'pygame' or 'playsound' to enable SFX.")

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
        if self._backend == "pygame" and self._pg is not None:
            try:
                self._pg.mixer.quit()
            except Exception:
                pass


class MusicPlayer:
    """One-shot intro music; pygame.mixer.music or playsound fallback."""
    def __init__(self, enabled=True, volume=0.9):
        self.enabled = bool(enabled)
        self._backend = None
        self._pg = None
        self._playsound = None
        self._volume = float(clamp(volume, 0.0, 1.0))
        if not self.enabled:
            return
        try:
            import pygame
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            self._pg = pygame
            self._pg.mixer.music.set_volume(self._volume)
            self._backend = "pygame"
        except Exception:
            self._backend = None
        if self._backend is None:
            try:
                from playsound import playsound as _playsound
                self._playsound = _playsound
                self._backend = "playsound"
            except Exception:
                self._backend = None
                print("Intro music disabled: install 'pygame' or 'playsound'.")

    def play(self, path: str, loop: bool = False):
        if not self.enabled or self._backend is None or not path:
            return
        try:
            if self._backend == "pygame" and self._pg is not None:
                self._pg.mixer.music.load(path)
                self._pg.mixer.music.set_volume(self._volume)
                self._pg.mixer.music.play(-1 if loop else 0)
            elif self._backend == "playsound" and self._playsound is not None:
                import threading
                threading.Thread(target=self._playsound, args=(path,), kwargs={}, daemon=True).start()
        except Exception:
            pass

    def stop(self):
        if self._backend == "pygame" and self._pg is not None:
            try:
                self._pg.mixer.music.stop()
            except Exception:
                pass


# =========================================
# Main loop
# =========================================

def main():
    parser = argparse.ArgumentParser(
        description="Run the Sangam Canvas interactive installation."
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

    cap = cv2.VideoCapture(cfg.camera_index)
    # Lower capture resolution (perf)
    if cfg.cap_width > 0:  cap.set(cv2.CAP_PROP_FRAME_WIDTH,  cfg.cap_width)
    if cfg.cap_height > 0: cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.cap_height)
    # Reduce capture latency if supported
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
        smooth_landmarks=cfg.pose_smooth_landmarks,
        model_complexity_geom=cfg.pose_model_complexity_geom,
        model_complexity_seg=cfg.pose_model_complexity_seg,
        input_width_geom=cfg.pose_input_width_geom,
        input_width_seg=cfg.pose_input_width_seg,
        every_n=cfg.pose_every_n_frames,
        use_geometric_initial=cfg.mask_geometric,
        max_fps=cfg.pose_max_fps
    )

    # Switch sound
    switch_sfx = SwitchSound(path=cfg.switch_sound_file,
                             enabled=cfg.switch_sound_enabled,
                             volume=cfg.switch_sound_volume)
    music = MusicPlayer(enabled=cfg.intro_music_enabled,
                        volume=cfg.intro_music_volume)

    # UI
    cv2.namedWindow(cfg.window_title, cv2.WINDOW_NORMAL)
    if cfg.fullscreen:
        try:
            cv2.setWindowProperty(
                cfg.window_title,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN,
            )
        except Exception:
            cv2.resizeWindow(cfg.window_title, out_w, out_h)
    else:
        cv2.resizeWindow(cfg.window_title, out_w, out_h)

    # Mouse tracking state (normalized 0..1)
    mouse_state = {"x": None, "y": None}

    def _on_mouse(event, x, y, flags, param):
        if event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN):
            try:
                # getWindowImageRect: returns (x, y, w, h)
                _, _, win_w, win_h = cv2.getWindowImageRect(cfg.window_title)
            except Exception:
                win_w, win_h = out_w, out_h
            if win_w <= 0 or win_h <= 0:
                win_w, win_h = out_w, out_h
            mx = clamp(x / float(win_w), 0.0, 1.0)
            my = clamp(y / float(win_h), 0.0, 1.0)
            mouse_state["x"], mouse_state["y"] = mx, my

    cv2.setMouseCallback(cfg.window_title, _on_mouse)

    # State
    ema_x = None; ema_y = None
    mouse_mode = bool(cfg.mouse_control)  # start from config
    current_region: Optional[Region] = None
    region_change_start_ms: Optional[int] = None
    region_change_name: str = ""
    alt_region: Optional[Region] = None
    debug_overlay = cfg.debug_overlay
    use_pose_mask = cfg.use_pose_mask
    use_geometric = cfg.mask_geometric
    ema_mask: Optional[np.ndarray] = None  # float [0,1]

    # FPS meter
    fps_smooth = None
    t_prev = time.perf_counter()

    # Intro
    in_intro = bool(cfg.intro_enabled)
    intro_start_ms = now_ms()
    intro_force_fade_out = False
    intro_started_music = False

    intro_region: Optional[Region] = None
    if in_intro and cfg.regions:
        if cfg.intro_region_name:
            for r in cfg.regions:
                if r.name == cfg.intro_region_name:
                    intro_region = r
                    break
        if intro_region is None and cfg.intro_region_index is not None and 0 <= cfg.intro_region_index < len(cfg.regions):
            intro_region = cfg.regions[cfg.intro_region_index]
        if intro_region is None:
            intro_region = cfg.regions[0]
    intro_text_mask = None

    def start_pose_worker_if_needed():
        if (not mouse_mode) and use_pose_mask:
            pose_worker.set_mode(use_geometric)
            pose_worker.set_max_fps(cfg.pose_max_fps)
            pose_worker.start()

    if not in_intro:
        start_pose_worker_if_needed()

    prefetch = ImagePrefetcher()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            # FPS meter
            t_now = time.perf_counter()
            dt = max(1e-6, t_now - t_prev)
            fps = 1.0 / dt
            t_prev = t_now
            if fps_smooth is None:
                fps_smooth = fps
            else:
                a = clamp(cfg.fps_smoothing, 0.0, 0.99)
                fps_smooth = a * fps_smooth + (1.0 - a) * fps

            if in_intro and intro_region is not None:
                if cfg.intro_music_enabled and cfg.intro_music_file and (not intro_started_music):
                    music.play(cfg.intro_music_file, loop=cfg.intro_music_loop)
                    intro_started_music = True

                elapsed = (now_ms() - intro_start_ms) / 1000.0
                n = len(intro_region.image_paths)
                ips = max(0.1, float(cfg.intro_images_per_sec))
                prog = elapsed * ips
                i0 = int(np.floor(prog)) % n
                i1 = (i0 + 1) % n
                frac = float(prog - np.floor(prog))

                bg = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                if cfg.intro_use_crossfade and i0 != i1:
                    img0 = load_image_cached(intro_region.image_paths[i0], out_w, out_h, cfg.fit_to_screen)
                    img1 = load_image_cached(intro_region.image_paths[i1], out_w, out_h, cfg.fit_to_screen)
                    cv2.addWeighted(img1, frac, img0, 1.0 - frac, 0.0, bg)
                else:
                    bg[:] = load_image_cached(intro_region.image_paths[i0], out_w, out_h, cfg.fit_to_screen)

                idxs = list(range(max(0, i0 - cfg.prefetch_margin), min(n, i1 + cfg.prefetch_margin + 1)))
                pf_paths = [intro_region.image_paths[k % n] for k in idxs]
                prefetch.prefetch_paths(pf_paths, out_w, out_h, cfg.fit_to_screen)

                if intro_text_mask is None:
                    intro_text_mask = build_center_text_mask(
                        out_w, out_h,
                        cfg.intro_text,
                        parse_cv2_font(cfg.intro_font),
                        cfg.intro_font_scale,
                        cfg.intro_text_thickness,
                        cfg.intro_outline_thickness
                    )
                inside = (intro_text_mask.astype(np.float32) / 255.0)

                total = int(cfg.intro_duration_ms)
                fade_ms = max(0, int(cfg.intro_fade_ms))
                nowm = now_ms()
                tms = nowm - intro_start_ms

                if total == 0:
                    text_alpha = clamp(tms / float(max(1, fade_ms)), 0.0, 1.0) if tms < fade_ms else 1.0
                    if intro_force_fade_out:
                        tfo = nowm - intro_force_fade_out
                        g_alpha = 1.0 - clamp(tfo / float(max(1, fade_ms)), 0.0, 1.0)
                        if g_alpha <= 0.0:
                            in_intro = False
                            music.stop()
                            start_pose_worker_if_needed()
                            continue
                    else:
                        g_alpha = 1.0
                else:
                    if fade_ms * 2 >= total:
                        half = total // 2
                        if tms <= half:
                            text_alpha = clamp(tms / float(max(1, half)), 0.0, 1.0)
                            g_alpha = 1.0
                        else:
                            text_alpha = 1.0
                            g_alpha = clamp((total - tms) / float(max(1, total - half)), 0.0, 1.0)
                    else:
                        if tms <= fade_ms:
                            text_alpha = clamp(tms / float(max(1, fade_ms)), 0.0, 1.0)
                            g_alpha = 1.0
                        elif tms < (total - fade_ms):
                            text_alpha = 1.0
                            g_alpha = 1.0
                        else:
                            text_alpha = 1.0
                            g_alpha = clamp((total - tms) / float(max(1, fade_ms)), 0.0, 1.0)

                    if tms >= total:
                        in_intro = False
                        music.stop()
                        start_pose_worker_if_needed()
                        continue

                overlay_alpha = g_alpha * (1.0 - text_alpha * inside)
                out = (bg.astype(np.float32) * (1.0 - overlay_alpha[..., None])).astype(np.uint8)

                cv2.imshow(cfg.window_title, out)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q')):
                    break
                if total == 0 and key in (ord('a'), ord('A')) and not intro_force_fade_out:
                    intro_force_fade_out = now_ms()
                continue

            hands = []  # default if we don't run hands in this frame

            # ---- Control source: mouse or right wrist (MediaPipe)
            if mouse_mode:
                if mouse_state["x"] is not None and mouse_state["y"] is not None:
                    wx, wy = float(mouse_state["x"]), float(mouse_state["y"])
                    if ema_x is None: ema_x, ema_y = wx, wy
                    else:
                        a = clamp(cfg.ema_smoothing, 0.0, 0.99)
                        ema_x = a*ema_x + (1.0 - a)*wx
                        ema_y = a*ema_y + (1.0 - a)*wy
            else:
                # Hands (downscaled + optional skipping)
                right_wrist, hands = hands_tracker.process(frame)
                if right_wrist is not None:
                    wx, wy = right_wrist
                    if cfg.mirror_input: wx = 1.0 - wx
                    if ema_x is None: ema_x, ema_y = wx, wy
                    else:
                        a = clamp(cfg.ema_smoothing, 0.0, 0.99)
                        ema_x = a*ema_x + (1.0 - a)*wx
                        ema_y = a*ema_y + (1.0 - a)*wy

                # Feed frame to pose worker (async) only if mask enabled
                if use_pose_mask:
                    pose_worker.post_frame(frame)

            # ---- Resolve region from control point
            region_now = find_region(ema_x, ema_y, cfg.regions) if (ema_x is not None and ema_y is not None) else None

            if region_now is not current_region:
                if region_now is not None:
                    region_change_start_ms = now_ms()
                    region_change_name = region_now.name
                    # Only set alt_region when actually needed/used
                    if (not mouse_mode) and use_pose_mask and cfg.enable_alt_layer:
                        alt_region = pick_alt_region(region_now, cfg.regions)
                    else:
                        alt_region = None
                    sfx_path = region_now.switch_sound_file or cfg.switch_sound_file
                    switch_sfx.play(sfx_path)
                else:
                    region_change_start_ms = None
                    region_change_name = ""
                    alt_region = None
                current_region = region_now

            # Compute relative t in CURRENT region
            t_rel = None
            if current_region is not None and ema_x is not None:
                t_rel = region_t_x(ema_x, current_region)
            elif ema_x is not None:
                t_rel = clamp(ema_x, 0.0, 1.0)

            # ---- Layer 1 (current region)
            layer1 = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            if current_region is not None and t_rel is not None:
                n1 = len(current_region.image_paths)
                i0, i1, frac = image_indices_for_t(t_rel, n1)
                if cfg.use_crossfade and i0 != i1:
                    img0 = load_image_cached(current_region.image_paths[i0], out_w, out_h, cfg.fit_to_screen)
                    img1 = load_image_cached(current_region.image_paths[i1], out_w, out_h, cfg.fit_to_screen)
                    cv2.addWeighted(img1, frac, img0, 1.0 - frac, 0.0, layer1)
                else:
                    layer1[:] = load_image_cached(current_region.image_paths[i0], out_w, out_h, cfg.fit_to_screen)

                # Prefetch around indices (reduce IO spikes)
                idxs = list(range(max(0, i0 - cfg.prefetch_margin), min(n1, i1 + cfg.prefetch_margin + 1)))
                pf_paths = [current_region.image_paths[k] for k in idxs]
                prefetch.prefetch_paths(pf_paths, out_w, out_h, cfg.fit_to_screen)

            # ---- Layer 2 (alt region) ONLY when used
            layer2 = None
            if (not mouse_mode) and use_pose_mask and cfg.enable_alt_layer and (alt_region is not None) and (t_rel is not None):
                layer2 = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                n2 = len(alt_region.image_paths)
                j0, j1, frac2 = image_indices_for_t(t_rel, n2)
                if cfg.use_crossfade and j0 != j1:
                    img0 = load_image_cached(alt_region.image_paths[j0], out_w, out_h, cfg.fit_to_screen)
                    img1 = load_image_cached(alt_region.image_paths[j1], out_w, out_h, cfg.fit_to_screen)
                    cv2.addWeighted(img1, frac2, img0, 1.0 - frac2, 0.0, layer2)
                else:
                    layer2[:] = load_image_cached(alt_region.image_paths[j0], out_w, out_h, cfg.fit_to_screen)

                idxs2 = list(range(max(0, j0 - cfg.prefetch_margin), min(n2, j1 + cfg.prefetch_margin + 1)))
                pf_paths2 = [alt_region.image_paths[k] for k in idxs2]
                prefetch.prefetch_paths(pf_paths2, out_w, out_h, cfg.fit_to_screen)

            canvas = layer1.copy()

            # ---- Mask (geometric OR segmentation), with EMA, async pose
            if (not mouse_mode) and use_pose_mask and (layer2 is not None):
                lm_pose, seg_raw = pose_worker.get_results()

                if use_geometric:
                    if lm_pose is not None:
                        mask = build_person_rect_mask(lm_pose, hands if cfg.hands_in_mask else None,
                                                      out_w, out_h, cfg.mirror_input,
                                                      cfg.mask_soft_edges_px, cfg.mask_close_px, cfg.hands_in_mask)
                    else:
                        mask = None
                else:
                    mask = build_segmentation_mask(seg_raw, out_w, out_h, cfg.mirror_input, cfg.mask_soft_edges_px) if seg_raw is not None else None

                if mask is not None:
                    if cfg.mask_ema > 0.0:
                        if ema_mask is None: ema_mask = mask
                        else:
                            a = clamp(cfg.mask_ema, 0.0, 0.99)
                            ema_mask = a*ema_mask + (1.0 - a)*mask
                    else:
                        ema_mask = mask

                if ema_mask is not None:
                    mask_u8 = (np.clip(ema_mask, 0.0, 1.0) * 255.0).astype(np.uint8)
                    canvas = composite_with_mask(layer1, layer2, mask_u8)

            # ---- Outline (person mask)
            if (not mouse_mode) and use_pose_mask and ema_mask is not None and cfg.mask_draw_outline and cfg.mask_outline_thickness > 0:
                mask_u8 = (ema_mask * 255).astype(np.uint8)
                _, mask_bin = cv2.threshold(mask_u8, 40, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                outline_bgr = parse_color_to_bgr(cfg.mask_outline_color)
                cv2.drawContours(canvas, contours, -1, outline_bgr, int(cfg.mask_outline_thickness), lineType=cv2.LINE_AA)

            # ---- Region title fade (white text with red border)
            if region_change_start_ms is not None and region_change_name:
                elapsed = now_ms() - region_change_start_ms
                if 0 <= elapsed <= cfg.fade_ms:
                    alpha = triangular_fade_alpha(elapsed, cfg.fade_ms)
                    draw_center_text_alpha(
                        canvas,
                        region_change_name,
                        alpha,
                        font=parse_cv2_font(cfg.overlay_font),
                        font_scale=cfg.overlay_font_scale,
                        text_thickness=cfg.overlay_font_thickness,
                        outline_thickness=cfg.overlay_outline_thickness
                    )
                elif elapsed > cfg.fade_ms:
                    region_change_start_ms = None

            # ---- Debug overlay (with FPS)
            if debug_overlay:
                preview_wi, preview_hi = 320, 180
                preview = np.zeros((preview_hi, preview_wi, 3), dtype=np.uint8)
                for r in cfg.regions:
                    x1 = int(r.x1 * preview_wi); y1 = int(r.y1 * preview_hi)
                    x2 = int(r.x2 * preview_wi); y2 = int(r.y2 * preview_hi)
                    color = (60, 180, 255) if r is not current_region else (0, 255, 0)
                    cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(preview, r.name, (x1 + 6, y1 + 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
                if ema_x is not None and ema_y is not None:
                    px = int(clamp(ema_x, 0.0, 1.0) * preview_wi)
                    py = int(clamp(ema_y, 0.0, 1.0) * preview_hi)
                    cv2.circle(preview, (px, py), 6, (0, 255, 0), -1)
                mode_txt = "Geom" if use_geometric else "Seg"
                ctrl_txt = "Mouse" if mouse_mode else "Wrist"
                cv2.putText(preview, f"Ctrl: {ctrl_txt}", (8, preview_hi - 46),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1, cv2.LINE_AA)
                cv2.putText(preview, f"MaskMode: {mode_txt}", (8, preview_hi - 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1, cv2.LINE_AA)
                if fps_smooth is not None:
                    cv2.putText(preview, f"FPS: {fps_smooth:.1f}", (8, preview_hi - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1, cv2.LINE_AA)
                ph, pw = preview.shape[:2]
                canvas[10:10+ph, 10:10+pw] = preview

            cv2.imshow(cfg.window_title, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')): break
            elif key in (ord('d'), ord('D')): debug_overlay = not debug_overlay
            elif key in (ord('m'), ord('M')):
                mouse_mode = not mouse_mode
                ema_mask = None
                if mouse_mode:
                    pose_worker.stop()
                    alt_region = None
                else:
                    if use_pose_mask:
                        start_pose_worker_if_needed()
            elif key in (ord('p'), ord('P')):  # Pose-mask toggle
                use_pose_mask = not use_pose_mask
                ema_mask = None
                if not use_pose_mask:
                    pose_worker.stop()
                    alt_region = None
                else:
                    if not mouse_mode:
                        start_pose_worker_if_needed()
            elif key in (ord('r'), ord('R')):
                if current_region is not None and (not mouse_mode) and use_pose_mask and cfg.enable_alt_layer:
                    alt_region = pick_alt_region(current_region, cfg.regions)
            elif key in (ord('t'), ord('T')):
                use_geometric = not use_geometric
                ema_mask = None  # avoid cross-mode trails
                if not mouse_mode and use_pose_mask:
                    pose_worker.set_mode(use_geometric)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        try:
            switch_sfx.close()
        except Exception:
            pass
        try:
            music.stop()
        except Exception:
            pass
        try:
            pose_worker.stop()
        except Exception:
            pass
        prefetch.close()


if __name__ == "__main__":
    random.seed()
    # Controls:
    #   M - toggle Wrist <-> Mouse control (mouse mode disables pose/Layer 2)
    #   P - toggle pose-mask blending (wrist mode; async pose worker)
    #   D - toggle debug overlay (shows FPS)
    #   R - pick alt region (wrist mode only, if enable_alt_layer=true)
    #   T - toggle geometric/segmentation mask mode
    #   Q - quit
    main()
