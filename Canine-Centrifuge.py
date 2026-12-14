"""
canine_centrifuge.py  -  wet-dog shake analysis in ONE self-contained file.

Run from IDLE (macOS): open this file, edit VIDEO_PATH below, press F5.

Stages (all in this file):
  1. Calibration      - torso box -> D_px (the only length scale) + virtual control boundary
  2. Frequency        - Farneback flow in torso ROI -> scipy.fft.rfft -> dominant shake frequency
  3. Droplets         - MOG2 + contour/circularity filters -> speed [torso widths/s] + shedding curve
  4. Dashboard        - dark-mode 3-panel FuncAnimation (MP4 if ffmpeg is installed, else GIF)

Requires: pip3 install opencv-python numpy scipy matplotlib   (and `brew install ffmpeg` for MP4)
"""
# =============================================================================
#  USER SETTINGS  -  edit these, then press F5
# =============================================================================
VIDEO_PATH = "/Users/trevordavenport/Downloads/14173020_1920_1080_24fps.mp4"   # <-- change me

TORSO_ROI = None        # e.g. (700, 300, 500, 500) = (x, y, w, h) in pixels; None -> pick interactively
AUTO_ROI = False        # True -> GrabCut guess instead of the drag-a-box window (ignored if TORSO_ROI set)
CAL_FRAME = 0           # clean pre-shake frame used for calibration
START_FRAME = 0         # first frame analyzed (start ~0.5 s = 60 frames BEFORE the shake)
END_FRAME = None        # last frame (exclusive); None = end of video

MAKE_DASHBOARD = True
OUTPUT_FORMAT = "mp4"   # "mp4" (needs ffmpeg) or "gif"
VIZ_STRIDE = 1          # render every Nth analyzed frame (raise to 2-5 for a quick preview)
VIZ_WIDTH = 960         # preview width of the video panel in pixels
OUT_FPS = 24            # playback fps of the output animation
OUTPUT_DIR = None       # None -> "canine_centrifuge_output" next to the video
# Fine-tuning (frequency band, droplet filters, ...) lives in the Config dataclass further down.
# =============================================================================

import csv
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # render off-screen; safe alongside IDLE's Tk
import matplotlib.pyplot as plt
import imageio_ffmpeg
plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

from matplotlib import animation, font_manager, gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
from scipy.fft import rfft, rfftfreq
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, detrend, sosfiltfilt


# =============================================================================
#  CONFIG (fine-tuning)
# =============================================================================

@dataclass
class Config:
    # ---- timing ---------------------------------------------------------
    capture_fps: float = 120.0      # TRUE capture rate (dt = 1/capture_fps). NOT the 24 fps playback rate.
    benchmark_hz: float = 4.5       # Dickerson et al. (2012) benchmark, as specified for this project

    # ---- calibration ----------------------------------------------------
    diameter_mode: str = "min"      # how D_px comes from the bbox: "min" | "width" | "height"
    offset_frac: float = 0.08       # control-boundary offset outside torso bbox, as a fraction of D_px

    # ---- frequency tracker ----------------------------------------------
    flow_scale: float = 0.5         # downscale ROI before Farneback (speed + larger effective capture range)
    signal: str = "omega"            # "auto" | "u" (horizontal) | "v" (vertical) | "omega" (twist about ROI center)
    f_band: tuple = (1.5, 15.0)     # Hz range searched for the dominant peak
    hp_hz: float = 1.0              # high-pass on integrated displacement (removes drift)
    zero_pad: int = 8               # FFT zero-padding factor (interpolates the peak, does not add true resolution)

    # ---- droplet tracker ------------------------------------------------
    warmup_frames: int = 10         # frames fed to MOG2 before detections are trusted
    mog_history: int = 120
    mog_var_threshold: float = 16.0
    polarity: str = "bright"        # droplets "bright" vs learned background, or "any"
    min_brightness_delta: int = 25  # gray-level difference vs. MOG2 background image
    min_area_px: float = 12.0
    max_area_frac: float = 0.01     # max droplet area as a fraction of D_px^2
    min_circularity: float = 0.65   # 4*pi*A / P^2  (streaks / merged blobs fail this)
    max_aspect: float = 2.0         # extra streak guard from minAreaRect
    max_disp_frac: float = 0.5      # max droplet travel per frame, as a fraction of D_px
    max_gap: int = 2                # frames a track may coast without a detection
    min_track_len: int = 3          # detections needed before a track counts as a real droplet
    speed_steps: int = 5            # ejection speed = median of the first N step speeds


# =============================================================================
#  VIDEO HELPERS
# =============================================================================

@dataclass
class VideoMeta:
    path: str
    width: int
    height: int
    n_frames: int
    playback_fps: float


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {path}")
    meta = VideoMeta(
        path=str(path),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        playback_fps=float(cap.get(cv2.CAP_PROP_FPS)),
    )
    return cap, meta


def read_frame(cap, idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, frame = cap.read()
    if not ok:
        raise IOError(f"Could not read frame {idx}")
    return frame


class FrameReader:
    """Sequential-friendly random access returning downscaled RGB frames (for the dashboard)."""

    def __init__(self, path, out_width):
        self.cap = cv2.VideoCapture(str(path))
        self.out_width = out_width
        self._next = 0
        self._last = None

    def get(self, idx):
        if idx != self._next:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = self.cap.read()
        if not ok:
            return self._last
        self._next = idx + 1
        h, w = frame.shape[:2]
        size = (self.out_width, int(round(h * self.out_width / w)))
        rgb = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        self._last = rgb
        return rgb

    def release(self):
        self.cap.release()


# =============================================================================
#  1. CALIBRATION
# =============================================================================

@dataclass
class Calibration:
    bbox: tuple          # (x, y, w, h) torso box in full-res pixels
    D_px: float          # baseline torso diameter [px]
    offset_px: float     # control boundary offset [px]
    cal_frame: int
    frame_size: tuple    # (W, H)

    @property
    def boundary(self):
        """Control boundary rectangle (x, y, w, h)."""
        x, y, w, h = self.bbox
        o = self.offset_px
        return (x - o, y - o, w + 2 * o, h + 2 * o)

    def inside_torso(self, cx, cy):
        x, y, w, h = self.bbox
        return x <= cx <= x + w and y <= cy <= y + h

    def inside_boundary(self, cx, cy):
        x, y, w, h = self.boundary
        return x <= cx <= x + w and y <= cy <= y + h

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @staticmethod
    def load(path):
        d = json.loads(Path(path).read_text())
        d["bbox"] = tuple(d["bbox"])
        d["frame_size"] = tuple(d["frame_size"])
        return Calibration(**d)


def diameter_from_bbox(w, h, mode="min"):
    return {"min": min(w, h), "width": w, "height": h}[mode]


def interactive_select(frame, max_display_w=1400):
    """Drag a box around the torso (barrel only - exclude head, legs, tail). ENTER accepts."""
    s = min(1.0, max_display_w / frame.shape[1])
    disp = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
    win = "Select TORSO box (drag, ENTER = accept, C = cancel)"
    r = cv2.selectROI(win, disp, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    for _ in range(5):          # macOS quirk: pump the event loop so the window actually closes
        cv2.waitKey(1)
    x, y, w, h = [int(round(v / s)) for v in r]
    if w == 0 or h == 0:
        raise RuntimeError("No ROI selected.")
    return (x, y, w, h)


def auto_detect_torso(frame):
    """
    Rough automated guess via GrabCut seeded with the central 70% of the frame.
    Returns the bbox of the largest foreground blob - this includes head/legs, so treat it as a
    starting point; interactive selection of the barrel alone is more accurate.
    """
    s = 480.0 / frame.shape[1]
    small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    H, W = small.shape[:2]
    rect = (int(0.15 * W), int(0.15 * H), int(0.70 * W), int(0.70 * H))
    mask = np.zeros((H, W), np.uint8)
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(small, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise RuntimeError("Auto-detection found nothing; use interactive selection.")
    x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    return tuple(int(v / s) for v in (x, y, w, h))


def build_calibration(frame, bbox, cfg, cal_frame=0):
    H, W = frame.shape[:2]
    x, y, w, h = bbox
    D = float(diameter_from_bbox(w, h, cfg.diameter_mode))
    return Calibration(bbox=(int(x), int(y), int(w), int(h)), D_px=D,
                       offset_px=cfg.offset_frac * D, cal_frame=int(cal_frame), frame_size=(W, H))


def draw_calibration(frame, cal):
    """Debug overlay: torso box (cyan), control boundary (yellow), D_px label."""
    out = frame.copy()
    x, y, w, h = cal.bbox
    bx, by, bw, bh = [int(round(v)) for v in cal.boundary]
    cv2.rectangle(out, (x, y), (x + w, y + h), (255, 208, 57), 3)
    cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (61, 211, 255), 2)
    cv2.putText(out, f"D_px = {cal.D_px:.0f}", (x, max(30, y - 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# =============================================================================
#  2. FREQUENCY TRACKER
# =============================================================================

# ---------------------------------------------------------------- spectral helpers
def power_spectrum(x, dt, zero_pad=8):
    """Hann-windowed one-sided power spectrum of x. Returns (freqs [Hz], power)."""
    x = np.asarray(x, float)
    n = len(x)
    w = np.hanning(n)
    nfft = 1 << int(np.ceil(np.log2(max(n * zero_pad, 16))))
    X = rfft((x - x.mean()) * w, n=nfft)
    amp = 2.0 * np.abs(X) / w.sum()
    return rfftfreq(nfft, dt), amp ** 2


def find_peak(freqs, power, band):
    """Dominant peak in `band` with parabolic (log-power) refinement. Returns (f_peak, snr)."""
    m = (freqs >= band[0]) & (freqs <= band[1])
    if not m.any():
        return float("nan"), 0.0
    idx = int(np.argmax(np.where(m, power, -np.inf)))
    f = freqs[idx]
    if 0 < idx < len(freqs) - 1:
        a, b, c = np.log(power[idx - 1] + 1e-30), np.log(power[idx] + 1e-30), np.log(power[idx + 1] + 1e-30)
        den = a - 2 * b + c
        if den != 0:
            f += 0.5 * (a - c) / den * (freqs[1] - freqs[0])
    snr = power[idx] / (np.median(power[m]) + 1e-30)
    return float(f), float(snr)


def _to_displacement(vel, dt, hp_hz):
    d = detrend(np.cumsum(vel), type="linear")
    if hp_hz and len(d) > 40:
        sos = butter(3, hp_hz, btype="highpass", fs=1.0 / dt, output="sos")
        d = sosfiltfilt(sos, d)
    return d


# ---------------------------------------------------------------- result container
@dataclass
class FrequencyResult:
    dt: float
    t: np.ndarray                  # [s] capture-time axis
    waveform: np.ndarray           # chosen displacement signal in plot units
    unit: str                      # label for `waveform`
    signal_name: str
    freqs: np.ndarray
    power: np.ndarray
    f_peak: float                  # measured dominant frequency [Hz]
    snr: float
    benchmark_hz: float
    band: tuple
    zero_pad: int
    candidates: dict = field(default_factory=dict)   # name -> (f_peak, snr)

    @property
    def pct_diff(self):
        return 100.0 * (self.f_peak - self.benchmark_hz) / self.benchmark_hz

    def live_spectrum(self, k, min_samples=24):
        """Causal spectrum of waveform[:k+1] (what a live display would have seen at frame k)."""
        if k + 1 < min_samples:
            return None
        return power_spectrum(self.waveform[: k + 1], self.dt, self.zero_pad)

    def summary(self):
        return (f"Dominant shake frequency: {self.f_peak:.2f} Hz  (signal '{self.signal_name}', SNR {self.snr:.1f})\n"
                f"Benchmark (Dickerson et al. 2012): {self.benchmark_hz:.2f} Hz  ->  {self.pct_diff:+.1f}% difference\n"
                f"Candidates: " + ", ".join(f"{k}={v[0]:.2f} Hz (SNR {v[1]:.1f})" for k, v in self.candidates.items()))


# ---------------------------------------------------------------- tracker
class OscillationTracker:
    def __init__(self, cal, cfg, frame_shape):
        H, W = frame_shape[:2]
        x, y, w, h = cal.bbox
        self.x0, self.y0 = max(0, x), max(0, y)
        self.x1, self.y1 = min(W, x + w), min(H, y + h)
        rw, rh = self.x1 - self.x0, self.y1 - self.y0
        s = cfg.flow_scale
        sw, sh = max(16, int(rw * s)), max(16, int(rh * s))
        self.size = (sw, sh)
        self.sx, self.sy = rw / sw, rh / sh          # scaled-px -> original-px
        xs = (np.arange(sw) + 0.5) / sw * rw - rw / 2
        ys = (np.arange(sh) + 0.5) / sh * rh - rh / 2
        self.X, self.Y = np.meshgrid(xs, ys)         # px from ROI center
        self.den = float(np.sum(self.X ** 2 + self.Y ** 2))
        self.cal, self.cfg = cal, cfg
        self.prev = None
        self.vel = {"u": [], "v": [], "omega": []}

    def update(self, frame_bgr):
        g = cv2.cvtColor(frame_bgr[self.y0:self.y1, self.x0:self.x1], cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(cv2.resize(g, self.size, interpolation=cv2.INTER_AREA), (5, 5), 0)
        if self.prev is None:
            u = v = om = 0.0
        else:
            flow = cv2.calcOpticalFlowFarneback(self.prev, g, None, 0.5, 4, 25, 3, 5, 1.2, 0)
            fu, fv = flow[..., 0] * self.sx, flow[..., 1] * self.sy
            u, v = float(fu.mean()), float(fv.mean())
            om = float((self.X * fv - self.Y * fu).sum() / self.den)   # rad/frame
        self.prev = g
        self.vel["u"].append(u); self.vel["v"].append(v); self.vel["omega"].append(om)

    def finalize(self):
        cfg = self.cfg
        dt = 1.0 / cfg.capture_fps
        n = len(self.vel["u"])
        D = self.cal.D_px
        cands = {}
        for name, vl in self.vel.items():
            d = _to_displacement(np.asarray(vl), dt, cfg.hp_hz)
            f, p = power_spectrum(d, dt, cfg.zero_pad)
            fpk, snr = find_peak(f, p, cfg.f_band)
            cands[name] = (d, f, p, fpk, snr)
        name = cfg.signal if cfg.signal != "auto" else max(cands, key=lambda k: cands[k][4])
        d, f, p, fpk, snr = cands[name]
        if name == "omega":
            wave, unit = np.degrees(d), "twist angle [deg]"
        else:
            wave, unit = d / D, "displacement [torso widths]"
        return FrequencyResult(dt=dt, t=np.arange(n) * dt, waveform=wave, unit=unit, signal_name=name,
                               freqs=f, power=p, f_peak=fpk, snr=snr, benchmark_hz=cfg.benchmark_hz,
                               band=cfg.f_band, zero_pad=cfg.zero_pad,
                               candidates={k: (v[3], v[4]) for k, v in cands.items()})


# =============================================================================
#  3. DROPLET TRACKER
# =============================================================================

@dataclass
class Detection:
    tid: int
    cx: float
    cy: float
    r: float          # equivalent radius [px]
    area: float
    vx: float         # [px/s]
    vy: float


@dataclass
class Track:
    tid: int
    frames: list = field(default_factory=list)
    pts: list = field(default_factory=list)
    radii: list = field(default_factory=list)
    areas: list = field(default_factory=list)
    missed: int = 0
    alive: bool = True
    cross_frame: int = None

    def predict(self, k):
        if len(self.pts) >= 2:
            v = (np.array(self.pts[-1]) - np.array(self.pts[-2])) / (self.frames[-1] - self.frames[-2])
        else:
            v = np.zeros(2)
        return np.array(self.pts[-1]) + v * (k - self.frames[-1])


@dataclass
class DropletResults:
    n: int
    dt: float
    D_px: float
    frame_dets: list                 # per frame: [Detection] (confirmed tracks only)
    shed_volume_px3: np.ndarray      # V_px crossing the boundary at each frame
    crossing_area_px: np.ndarray     # droplet pixel area crossing the boundary at each frame
    cumulative_pct: np.ndarray       # 0-100 %
    speed_D_per_s: np.ndarray        # mean droplet speed per frame [torso widths/s] (nan if none)
    running_mean_speed: np.ndarray   # cumulative mean of all droplet speeds so far [torso widths/s]
    ejection_speeds_D_per_s: list    # one per confirmed track
    n_confirmed: int
    n_crossed: int

    def time_to_pct(self, pct):
        idx = np.nonzero(self.cumulative_pct >= pct)[0]
        return float(idx[0] * self.dt) if len(idx) else float("nan")

    def summary(self):
        es = np.array(self.ejection_speeds_D_per_s) if self.ejection_speeds_D_per_s else np.array([np.nan])
        return (f"Confirmed droplet tracks: {self.n_confirmed}  (crossed boundary: {self.n_crossed})\n"
                f"Ejection speed: mean {np.nanmean(es):.1f}, median {np.nanmedian(es):.1f} torso-widths/s\n"
                f"Shedding: t10 = {self.time_to_pct(10):.3f} s, t50 = {self.time_to_pct(50):.3f} s, "
                f"t90 = {self.time_to_pct(90):.3f} s")


class DropletTracker:
    def __init__(self, cal, cfg):
        self.cal, self.cfg = cal, cfg
        self.dt = 1.0 / cfg.capture_fps
        self.mog = cv2.createBackgroundSubtractorMOG2(history=cfg.mog_history,
                                                      varThreshold=cfg.mog_var_threshold,
                                                      detectShadows=False)
        self.tracks, self.next_id = [], 0
        self.max_area = cfg.max_area_frac * cal.D_px ** 2
        self.close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    # ------------------------------------------------------------ detection
    def _detect(self, gray):
        cfg = self.cfg
        fg = self.mog.apply(gray) > 127
        bg = self.mog.getBackgroundImage()
        if bg is not None and bg.size:
            diff = gray.astype(np.int16) - bg.astype(np.int16)
            if cfg.polarity == "bright":
                fg &= diff > cfg.min_brightness_delta
            else:
                fg &= np.abs(diff) > cfg.min_brightness_delta
        mask = fg.astype(np.uint8) * 255
        x, y, w, h = self.cal.bbox
        mask[max(0, y):y + h, max(0, x):x + w] = 0                  # ignore fur motion
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_k)  # fill specular holes
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out = []
        for c in cnts:
            A = cv2.contourArea(c)
            if A < cfg.min_area_px or A > self.max_area:
                continue
            P = cv2.arcLength(c, True)
            if P <= 0 or 4.0 * np.pi * A / (P * P) <= cfg.min_circularity:
                continue
            (rw, rh) = cv2.minAreaRect(c)[1]
            if max(rw, rh) / max(min(rw, rh), 1e-6) > cfg.max_aspect:
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            out.append((M["m10"] / M["m00"], M["m01"] / M["m00"], float(np.sqrt(A / np.pi)), float(A)))
        return out

    # ------------------------------------------------------------ association
    def update(self, frame_bgr, k):
        cfg = self.cfg
        gray = cv2.GaussianBlur(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        dets = self._detect(gray)
        if k < cfg.warmup_frames:
            return
        active = [t for t in self.tracks if t.alive]
        matched_t, matched_d = set(), set()
        if active and dets:
            cost = np.full((len(active), len(dets)), 1e6)
            for i, t in enumerate(active):
                pred = t.predict(k)
                gate = cfg.max_disp_frac * self.cal.D_px * (k - t.frames[-1])
                for j, d in enumerate(dets):
                    dist = float(np.hypot(d[0] - pred[0], d[1] - pred[1]))
                    if dist <= gate:
                        cost[i, j] = dist
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e6:
                    self._append(active[i], k, dets[j])
                    matched_t.add(i); matched_d.add(j)
        for i, t in enumerate(active):
            if i not in matched_t:
                t.missed += 1
                if t.missed > cfg.max_gap:
                    t.alive = False
        for j, d in enumerate(dets):
            if j not in matched_d:
                t = Track(tid=self.next_id)
                self.next_id += 1
                self.tracks.append(t)
                self._append(t, k, d)

    def _append(self, t, k, d):
        t.frames.append(k); t.pts.append((d[0], d[1])); t.radii.append(d[2]); t.areas.append(d[3])
        t.missed = 0
        if t.cross_frame is None and not self.cal.inside_boundary(d[0], d[1]):
            t.cross_frame = k            # first frame outside the control boundary

    # ------------------------------------------------------------ results
    def finalize(self, n):
        cfg, dt, D = self.cfg, self.dt, self.cal.D_px
        frame_dets = [[] for _ in range(n)]
        shed_vol, cross_area = np.zeros(n), np.zeros(n)
        sp_sum, sp_cnt = np.zeros(n), np.zeros(n)
        ejection, n_conf, n_cross = [], 0, 0
        for t in self.tracks:
            if len(t.frames) < cfg.min_track_len:
                continue
            n_conf += 1
            fr, pts = np.array(t.frames), np.array(t.pts)
            step_v = np.diff(pts, axis=0) / (np.diff(fr)[:, None] * dt)      # px/s
            step_sp = np.hypot(step_v[:, 0], step_v[:, 1])
            vel = np.vstack([step_v[:1], step_v])                            # first det reuses first step
            sp = np.hypot(vel[:, 0], vel[:, 1])
            for j, f in enumerate(fr):
                frame_dets[f].append(Detection(t.tid, pts[j, 0], pts[j, 1], t.radii[j], t.areas[j],
                                               vel[j, 0], vel[j, 1]))
                sp_sum[f] += sp[j]; sp_cnt[f] += 1
            ejection.append(float(np.median(step_sp[:cfg.speed_steps])) / D)
            if t.cross_frame is not None:
                A = float(np.median(t.areas))
                r_eq = np.sqrt(A / np.pi)
                shed_vol[t.cross_frame] += 4.0 / 3.0 * np.pi * r_eq ** 3     # V_px
                cross_area[t.cross_frame] += A
                n_cross += 1
        tot = shed_vol.sum()
        cum = 100.0 * np.cumsum(shed_vol) / tot if tot > 0 else np.zeros(n)
        with np.errstate(invalid="ignore", divide="ignore"):
            inst = np.where(sp_cnt > 0, sp_sum / sp_cnt / D, np.nan)
            run = np.where(np.cumsum(sp_cnt) >= 5, np.cumsum(sp_sum) / np.cumsum(sp_cnt) / D, np.nan)  # need >=5 samples
        return DropletResults(n=n, dt=dt, D_px=D, frame_dets=frame_dets, shed_volume_px3=shed_vol,
                              crossing_area_px=cross_area, cumulative_pct=cum, speed_D_per_s=inst,
                              running_mean_speed=run, ejection_speeds_D_per_s=ejection,
                              n_confirmed=n_conf, n_crossed=n_cross)


# =============================================================================
#  4. DASHBOARD
# =============================================================================
# Pure presentation layer: it only READS the FrequencyResult / DropletResults objects.
# Nothing here changes any CV, FFT or tracking calculation. The few derived numbers
# (median speed, live counts) are re-computed from the tracker outputs so the dashboard
# can show them; the end-of-run values match drop.ejection_speeds_D_per_s / drop.n_crossed.
#
# Synchronization: animation step j -> processed-frame index k = j * stride
#   video frame   = start_frame + k
#   waveform/FFT  = freq.waveform[:k+1]   (causal spectrum, same samples the tracker had)
#   shedding      = drop.cumulative_pct[:k+1]
#   time axis     = t[k] = k / capture_fps  (physical time, not playback time)
# Overlays are drawn in ORIGINAL pixel coordinates (imshow extent).

#BG, CARD, SLATE, MUTED, TEXT = "#F3EFE6", "#EAE3D5", "#CFC6B4", "#6E6A61", "#1C1B18"
#CYAN, AMBER, CORAL = "#D94E34", "#B45309", "#2A6F68"
BG, CARD, SLATE, MUTED, TEXT = "#ECECEB", "#FFFFFF", "#CFC6B4", "#6E6A61", "#1C1B18"
CYAN, AMBER, CORAL = "#0000FF", "#FFFF00", "#FF0000"


CARD_R = 0.42       # corner size of every card, in INCHES (0.42 in = 42 px at 100 dpi) -> identical on all cards
CARD_PAD = 0.25     # gap between the left card's edge and the video frame, in inches
SQ_N = 5.0          # superellipse exponent: 2 = circular arc, ~5 = Apple-style continuous ("squircle") corner


def _squircle_xy(w, h, c, n=SQ_N, steps=48):
    """Closed rounded-rectangle outline, in inches, whose corners are superellipse quarters
    (|x/c|^n + |y/c|^n = 1). Curvature eases in and out instead of jumping at a circular arc's ends."""
    c = min(c, w / 2.0, h / 2.0)
    t = np.linspace(0.0, np.pi / 2.0, steps)
    qx, qy = c * np.cos(t) ** (2.0 / n), c * np.sin(t) ** (2.0 / n)
    tr = np.column_stack([w - c + qx, h - c + qy])
    tl = np.column_stack([c - qx[::-1], h - c + qy[::-1]])
    bl = np.column_stack([c - qx, c - qy])
    br = np.column_stack([w - c + qx[::-1], c - qy[::-1]])
    return np.vstack([tr, tl, bl, br])


def _setup_fonts():
    wanted = ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"]
    have = {f.name for f in font_manager.fontManager.ttflist}
    stack = [f for f in wanted if f in have] or ["DejaVu Sans"]
    if "DejaVu Sans" not in stack:
        stack.append("DejaVu Sans")          # guarantees glyph fallback for symbols like the minus sign
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": stack,
                         "mathtext.default": "regular", "axes.unicode_minus": True})


def _make_card(fig, spec, title, note=None):
    """Rounded 'card' panel. Returns (axes in 0..1 card coords, width_in, height_in)."""
    ax = fig.add_subplot(spec)
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    pos = ax.get_position()
    w_in, h_in = pos.width * fig.get_figwidth(), pos.height * fig.get_figheight()
    # outline is built in inches, so the corner size is the same on the tall left card and the wide right cards
    ax.add_patch(Polygon(_squircle_xy(w_in, h_in, CARD_R) / [w_in, h_in], closed=True, fc=CARD, ec=SLATE,
                         lw=1.0, transform=ax.transAxes, clip_on=False))
    ax.text(0.03, 1 - 0.17 / h_in, title, color=MUTED, fontsize=12, fontweight="bold", va="top")
    if note:
        ax.text(0.97, 1 - 0.17 / h_in, note, color=MUTED, fontsize=11.5, va="top", ha="right")
    return ax, w_in, h_in


def _plot_axes(card, w_in, h_in, left=0.7, right=0.3, bottom=0.5, top=0.6):
    """Inset plotting axes with margins given in inches; declutters spines/grid."""
    ax = card.inset_axes([left / w_in, bottom / h_in, 1 - (left + right) / w_in, 1 - (bottom + top) / h_in])
    ax.set_facecolor("none")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SLATE)
    ax.tick_params(colors=MUTED, labelsize=11, length=3, color=SLATE)
    ax.grid(axis="y", color=TEXT, alpha=0.12, lw=0.8)
    ax.set_axisbelow(True)
    return ax


def _swap(holder, new):
    if holder[0] is not None:
        holder[0].remove()
    holder[0] = new


def _fmt(x, spec="{:.1f}"):
    return spec.format(x) if np.isfinite(x) else "n/a"


def _live(x):
    return f"{x:.1f}" if np.isfinite(x) else "\u2014"     # em dash until the first droplet is known


def _ejection_timeline(drop, cfg):
    """Per confirmed track: ejection speed [D/s] and the frame by which it is fully known.
    Same definition as DropletTracker.finalize (median of the first `speed_steps` step speeds)."""
    by = {}
    for k, dets in enumerate(drop.frame_dets):
        for d in dets:
            by.setdefault(d.tid, []).append((k, np.hypot(d.vx, d.vy)))
    known, speed = [], []
    for lst in by.values():
        lst.sort(key=lambda x: x[0])
        steps = [s for _, s in lst[1:1 + cfg.speed_steps]]      # lst[0] duplicates the first step
        if not steps:
            continue
        speed.append(float(np.median(steps)) / drop.D_px)
        known.append(lst[min(len(lst) - 1, cfg.speed_steps)][0])
    return np.array(known, int), np.array(speed, float)


def _crossing_counts(drop, cal):
    """Boundary crossings per frame (first confirmed detection outside the control boundary)."""
    counts, seen = np.zeros(drop.n, int), set()
    for k, dets in enumerate(drop.frame_dets):
        for d in dets:
            if d.tid not in seen and not cal.inside_boundary(d.cx, d.cy):
                seen.add(d.tid); counts[k] += 1
    return counts


def render_dashboard(video_path, meta, cal, freq, drop, cfg, out_path, start_frame=0,
                     out_fps=24, stride=1, view_w=960, vec_frames=3):
    _setup_fonts()
    n = len(freq.t)
    assert n == drop.n, "frequency and droplet results must cover the same frames"
    t = freq.t
    T = t[-1] if n > 1 else 1.0
    W, H = meta.width, meta.height
    slow = cfg.capture_fps / meta.playback_fps
    reader = FrameReader(video_path, view_w)

    # ---- derived read-only statistics ---------------------------------------
    known, espeed = _ejection_timeline(drop, cfg)
    live_med, live_mean = np.full(n, np.nan), np.full(n, np.nan)
    for k in range(n):
        m = known <= k
        if m.any():
            live_med[k], live_mean[k] = np.median(espeed[m]), espeed[m].mean()
    cum_cross = np.cumsum(_crossing_counts(drop, cal))
    fmax = min(freq.band[1] + 2, 0.5 / freq.dt)
    live = []
    for k in range(n):
        sp = freq.live_spectrum(k)
        if sp is None:
            live.append(None)
        else:
            f, p = sp
            m = f <= fmax
            live.append((f[m], p[m], find_peak(f, p, freq.band)[0]))
    # NOTE: freq.power is in px^2 while the plotted waveform is normalized by D, so scale from the
    # live spectra (same units as what is drawn); skip very short early windows (transients).
    ymax = max([lv[1].max() for k, lv in enumerate(live) if lv is not None and k >= n // 2] or [1.0])
    minus = lambda s: s.replace("-", "\u2212")

    # ---- figure + grid --------------------------------------------------------
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    gs = gridspec.GridSpec(3, 2, figure=fig, width_ratios=[1.55, 1], height_ratios=[0.95, 1.35, 2.0],
                           left=0.03, right=0.97, top=0.875, bottom=0.035, wspace=0.05, hspace=0.14)
    fig.text(0.032, 0.943, "Wet-Dog Shake Analysis", color=TEXT, fontsize=38, fontweight="bold", va="center")

    # ================= left card: annotated video ===============================
    vcard, vw_in, vh_in = _make_card(fig, gs[:, 0], "FOOTAGE")
    img_w = vw_in - 2 * CARD_PAD
    img_h = img_w * H / W
    max_h = vh_in - 0.75 - 1.25
    if img_h > max_h:
        img_h, img_w = max_h, max_h * W / H
    top_in = max(0.75, (vh_in + 0.5 - (img_h + 0.35)) / 2)
    ax_v = vcard.inset_axes([(vw_in - img_w) / 2 / vw_in, 1 - (top_in + img_h) / vh_in, img_w / vw_in, img_h / vh_in])
    im = ax_v.imshow(reader.get(start_frame), extent=(0, W, H, 0), aspect="auto")
    ax_v.set_xlim(0, W); ax_v.set_ylim(H, 0); ax_v.axis("off")
    # concentric rounding: inner radius = card radius - the gap between the two edges
    clip = Polygon(_squircle_xy(img_w, img_h, max(CARD_R - CARD_PAD, 0.06)) / [img_w, img_h], closed=True,
                   transform=ax_v.transAxes)
    im.set_clip_path(clip)
    x, y, w, h = cal.bbox
    bx, by, bw, bh = cal.boundary
    ax_v.add_patch(Rectangle((x, y), w, h, fill=False, ec=CYAN, lw=2.4))
    ax_v.add_patch(Rectangle((bx, by), bw, bh, fill=False, ec=AMBER, lw=2.0, ls=(0, (5, 4))))
    yd = y + h + cal.offset_px * 0.5
    ax_v.add_patch(FancyArrowPatch((x, yd), (x + cal.D_px, yd), arrowstyle="<->", color="white", lw=1.6, mutation_scale=12))
    handles = [Line2D([0], [0], color=CYAN, lw=2.6, label="Torso ROI"),
               Line2D([0], [0], color=AMBER, lw=2.2, ls=(0, (4, 3)), label="Control boundary"),
               Line2D([0], [0], color="white", lw=1.8, marker="|", ms=10, label="D = torso width"),
               Line2D([0], [0], color="white", marker="o", mfc="none", mec="white", mew=1.8, ls="none", ms=9, label="Droplet"),
               Line2D([0], [0], color=CORAL, lw=2.4, label="Velocity vector")]
    ax_v.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.988), fontsize=12, frameon=True,
                facecolor=BG, framealpha=0.72, edgecolor="none", labelcolor=TEXT, borderpad=0.8,
                labelspacing=0.5, handlelength=1.8)
    badge = ax_v.text(0.015, 0.03, "", transform=ax_v.transAxes, color=TEXT, fontsize=14, fontweight="bold",
                      va="bottom", bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.8", fc=BG, ec="none", alpha=0.75))
    # playback progress bar + method footnote
    pb_top = top_in + img_h + 0.28
    ax_pb = vcard.inset_axes([(vw_in - img_w) / 2 / vw_in, 1 - (pb_top + 0.07) / vh_in, img_w / vw_in, 0.07 / vh_in])
    ax_pb.axis("off"); ax_pb.set_xlim(0, 1); ax_pb.set_ylim(0, 1)
    ax_pb.add_patch(Rectangle((0, 0), 1, 1, fc=SLATE, ec="none"))
    pb_fill = Rectangle((0, 0), 0, 1, fc=CYAN, ec="none"); ax_pb.add_patch(pb_fill)

    # ================= card 1: torso oscillation =================================
    c1, w1, h1 = _make_card(fig, gs[0, 1], "TORSO OSCILLATION")
    ax_w = _plot_axes(c1, w1, h1, bottom=0.6, top=0.5)
    wmax = max(np.max(np.abs(freq.waveform)), 1e-9) * 1.15
    ax_w.set_xlim(0, T); ax_w.set_ylim(-wmax, wmax)
    ax_w.set_xlabel("time [s]", color=MUTED, fontsize=11)
    ax_w.plot(t, freq.waveform, color=SLATE, lw=1.2)
    (ln_w,) = ax_w.plot([], [], color=CYAN, lw=2.2)
    (dot_w,) = ax_w.plot([], [], "o", color=TEXT, ms=6)

    # ================= card 2: FFT =================================================
    c2, w2, h2 = _make_card(fig, gs[1, 1], "FFT POWER SPECTRUM")
    ax_f = _plot_axes(c2, w2, h2, bottom=0.55, top=0.5)
    ax_f.set_xlim(0, fmax); ax_f.set_ylim(0, ymax * 1.65)
    ax_f.set_yticks([]); ax_f.spines["left"].set_visible(False); ax_f.grid(False)
    ax_f.set_xlabel("frequency [Hz]", color=MUTED, fontsize=11)
    ax_f.axvline(freq.benchmark_hz, color=MUTED, ls=(0, (5, 4)), lw=1.8, zorder=2)
    (ln_f,) = ax_f.plot([], [], color=CYAN, lw=2.2, zorder=3)
    fill_f = [None]
    (pk_line,) = ax_f.plot([], [], color=CYAN, lw=1.2, alpha=0.6, zorder=2)
    (pk_dot,) = ax_f.plot([], [], "o", color=CYAN, ms=7, zorder=4)
    yl = ymax * 1.34
    txt_f1 = ax_f.text(0, yl, "", color=CYAN, fontsize=17, fontweight="bold", va="center")
    txt_bm = ax_f.text(0, yl, f"{freq.benchmark_hz:.2f} Hz  Dickerson et al.", color=MUTED, fontsize=12, va="center")

    # ================= card 3: cumulative progress ===================================
    c3, w3, h3 = _make_card(fig, gs[2, 1], "CUMULATIVE PROGRESS")
    yin = lambda v: 1 - v / h3
    big_pct = c3.text(0.03, yin(0.60), "0.0%", color=CYAN, fontsize=25, fontweight="bold", va="center")
    c3.annotate("of observed crossings", xy=(1, 0.5), xycoords=big_pct, xytext=(10, 0), textcoords="offset points",
                color=MUTED, fontsize=14, va="center")
    big_med = c3.text(0.03, yin(1.04), "Median: \u2014 D/s", color=CORAL, fontsize=18, fontweight="bold", va="center")
    sec_mean = c3.annotate("(Mean: \u2014 D/s)", xy=(1, 0.5), xycoords=big_med, xytext=(10, 0),
                           textcoords="offset points", color=MUTED, fontsize=13, va="center")
    ax_c = _plot_axes(c3, w3, h3, bottom=0.6, top=1.3)
    ax_c.set_xlim(0, T); ax_c.set_ylim(0, 100)
    ax_c.set_yticks([0, 50, 100]); ax_c.set_yticklabels(["0%", "50%", "100%"])
    ax_c.set_xlabel("time [s]", color=MUTED, fontsize=11)
    (ln_c,) = ax_c.plot([], [], color=CYAN, lw=2.6)
    fill_c = [None]

    dyn = []   # per-frame artists on the video axes

    def update(j):
        k = min(j * stride, n - 1)
        for a in dyn:
            a.remove()
        dyn.clear()
        im.set_data(reader.get(start_frame + k))
        for d in drop.frame_dets[k]:
            c = Circle((d.cx, d.cy), max(d.r * 1.6, 5), fill=False, ec="white", lw=1.6)
            ax_v.add_patch(c); c.set_clip_path(clip); dyn.append(c)
            dx, dy = d.vx * freq.dt * vec_frames, d.vy * freq.dt * vec_frames
            if np.hypot(dx, dy) > 1:
                ar = FancyArrowPatch((d.cx, d.cy), (d.cx + dx, d.cy + dy), arrowstyle="-|>", color=CORAL,
                                     lw=2.0, mutation_scale=12)
                ax_v.add_patch(ar); ar.set_clip_path(clip); dyn.append(ar)
        badge.set_text(f"t = {t[k]:.3f} s  |  droplets: {cum_cross[k]}")
        pb_fill.set_width(k / max(n - 1, 1))
        # waveform
        ln_w.set_data(t[:k + 1], freq.waveform[:k + 1]); dot_w.set_data([t[k]], [freq.waveform[k]])
        # live spectrum, fundamental
        lv = live[k]
        if lv is not None and np.isfinite(lv[2]):
            f, p, fk = lv
            ln_f.set_data(f, p)
            _swap(fill_f, ax_f.fill_between(f, 0, p, color=CYAN, alpha=0.15, lw=0))
            pk = float(np.interp(fk, f, p))
            pk_line.set_data([fk, fk], [0, pk]); pk_dot.set_data([fk], [pk])
            below = fk <= freq.benchmark_hz       # keep the two labels on opposite sides of their lines
            txt_f1.set_text(rf"$f_1$ = {fk:.2f} Hz")
            txt_f1.set_position((fk - 0.18 if below else fk + 0.18, yl)); txt_f1.set_ha("right" if below else "left")
            txt_bm.set_position((freq.benchmark_hz + 0.18 if below else freq.benchmark_hz - 0.18, yl))
            txt_bm.set_ha("left" if below else "right")
        # cumulative progress + speed callouts
        ln_c.set_data(t[:k + 1], drop.cumulative_pct[:k + 1])
        _swap(fill_c, ax_c.fill_between(t[:k + 1], 0, drop.cumulative_pct[:k + 1], color=CYAN, alpha=0.15, lw=0))
        big_pct.set_text(f"{drop.cumulative_pct[k]:.1f}%")
        big_med.set_text(f"Median: {_live(live_med[k])} D/s")
        sec_mean.set_text(f"(Mean: {_live(live_mean[k])} D/s)")

    n_steps = int(np.ceil(n / stride))
    anim = animation.FuncAnimation(fig, update, frames=n_steps, blit=False)
    out_path = Path(out_path)
    if out_path.suffix.lower() == ".mp4" and animation.writers.is_available("ffmpeg"):
        writer = animation.FFMpegWriter(fps=out_fps, codec="libx264", bitrate=8000,
                                        extra_args=["-pix_fmt", "yuv420p"])   # yuv420p = LinkedIn-safe
    else:
        if out_path.suffix.lower() == ".mp4":
            print("ffmpeg not found (brew install ffmpeg) - falling back to GIF.")
            out_path = out_path.with_suffix(".gif")
        writer = animation.PillowWriter(fps=out_fps)
    anim.save(str(out_path), writer=writer, dpi=100, savefig_kwargs={"facecolor": BG})
    reader.release(); plt.close(fig)
    return out_path


# =============================================================================
#  MAIN
# =============================================================================
def main():
    cfg = Config()
    video = Path(VIDEO_PATH).expanduser()
    if not video.exists():
        raise FileNotFoundError(f"VIDEO_PATH not found: {video}\nEdit VIDEO_PATH at the top of canine_centrifuge.py")
    out = Path(OUTPUT_DIR).expanduser() if OUTPUT_DIR else video.parent / "canine_centrifuge_output"
    out.mkdir(parents=True, exist_ok=True)

    cap, meta = open_video(video)
    print(f"{meta.width}x{meta.height}, {meta.n_frames} frames @ {meta.playback_fps:.1f} fps playback; "
          f"time dilation x{cfg.capture_fps / meta.playback_fps:.1f}, dt = {1000 / cfg.capture_fps:.2f} ms")

    # ---- 1. calibration ---------------------------------------------------
    frame0 = read_frame(cap, CAL_FRAME)
    if TORSO_ROI is not None:
        bbox = tuple(TORSO_ROI)
    elif AUTO_ROI:
        bbox = auto_detect_torso(frame0)
    else:
        bbox = interactive_select(frame0)
    cal = build_calibration(frame0, bbox, cfg, CAL_FRAME)
    cal.save(out / "calibration.json")
    cv2.imwrite(str(out / "calibration_check.jpg"), draw_calibration(frame0, cal))
    print(f"Torso bbox {cal.bbox}, D_px = {cal.D_px:.0f}, boundary offset = {cal.offset_px:.0f} px")
    print(f"(Check {out / 'calibration_check.jpg'} to confirm the boxes look right.)")

    # ---- 2/3. one pass feeds both trackers so sample k is the same frame everywhere ----
    end = min(END_FRAME or meta.n_frames, meta.n_frames)
    cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
    freq_tr, drop_tr, k = None, DropletTracker(cal, cfg), 0
    for _ in range(START_FRAME, end):
        ok, frame = cap.read()
        if not ok:
            break
        if freq_tr is None:
            freq_tr = OscillationTracker(cal, cfg, frame.shape)
        freq_tr.update(frame)
        drop_tr.update(frame, k)
        k += 1
        if k % 50 == 0:
            print(f"  processed {k} frames", end="\r")
    cap.release()
    n = k
    print(f"Processed {n} frames ({n / cfg.capture_fps:.2f} s of real time)")
    freq = freq_tr.finalize()
    drop = drop_tr.finalize(n)
    assert len(freq.t) == len(drop.cumulative_pct) == n

    print("\n" + freq.summary() + "\n" + drop.summary())

    # ---- outputs ------------------------------------------------------------
    with open(out / "per_frame.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["k", "video_frame", "t_s", "waveform", "n_droplets", "shed_volume_px3",
                     "crossing_area_px", "cumulative_pct", "mean_speed_D_per_s"])
        for i in range(n):
            wr.writerow([i, START_FRAME + i, f"{freq.t[i]:.5f}", f"{freq.waveform[i]:.6f}",
                         len(drop.frame_dets[i]), f"{drop.shed_volume_px3[i]:.3f}",
                         f"{drop.crossing_area_px[i]:.1f}", f"{drop.cumulative_pct[i]:.3f}",
                         f"{drop.speed_D_per_s[i]:.3f}"])
    ej = drop.ejection_speeds_D_per_s
    (out / "summary.json").write_text(json.dumps({
        "f_peak_hz": freq.f_peak, "benchmark_hz": freq.benchmark_hz, "pct_diff": freq.pct_diff,
        "signal": freq.signal_name, "snr": freq.snr, "D_px": cal.D_px,
        "droplets_confirmed": drop.n_confirmed, "droplets_crossed": drop.n_crossed,
        "mean_ejection_speed_D_per_s": float(np.nanmean(ej)) if ej else None,
        "t50_s": drop.time_to_pct(50), "t90_s": drop.time_to_pct(90)}, indent=2))

    if MAKE_DASHBOARD:
        print("Rendering dashboard (this takes a while at 1080p) ...")
        path = render_dashboard(video, meta, cal, freq, drop, cfg, out / f"dashboard.{OUTPUT_FORMAT}",
                                start_frame=START_FRAME, out_fps=OUT_FPS, stride=VIZ_STRIDE, view_w=VIZ_WIDTH)
        print(f"Saved {path}")
    print(f"All outputs in: {out}")


if __name__ == "__main__":
    main()
