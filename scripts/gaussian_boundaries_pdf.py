#!/usr/bin/env python3
"""
gaussian_boundaries_pdf.py
--------------------------
Python reference implementation of GaussianKeyModel + GaussianKeyboardExporter
(see TypingResearch/Services/GaussianKeyModel.swift and
TypingResearch/Utilities/GaussianKeyboardExporter.swift).

Direct port of the Swift: same Gaussian2D fields, same fit / winner /
ellipse logic, same constants. Use it to sanity-check iOS output against
a cleaned CSV without running the app.

Math:
    Per-key 2D Gaussian on CENTERED point-space offsets
         offsetX = tap_local_x - key_width  / 2
         offsetY = tap_local_y - key_height / 2
    Covariance Sigma = [[sxx, sxy],[sxy, syy]] with (n-1) sample denom,
    plus ridge lambda = (0.05 * mean_kw)^2 on the diagonal.

    Mahalanobis squared:
         D^2 = [dx dy] Sigma^-1 [dx dy]^T
             = pxx*dx*dx + 2*pxy*dx*dy + pyy*dy*dy
    Log-density (up to the -log(2 pi) constant that cancels):
         log N(dx, dy | 0, Sigma) = -0.5 * (D^2 + log|Sigma|)

Pipeline:
    1. Load rows from a cleaned keystrokes CSV (output of clean_keystrokes.py).
    2. Filter to CORRECT taps only: is_correct==1 AND outlier_flags has
       no "spatial" / "far_from_target" AND key_label in valid set.
       Mistaps are dropped — their (tap_local_x, tap_local_y) is in the
       landed key's frame, not the expected key's, so including them
       would corrupt the expected key's Gaussian.
    3. Fit one 2D Gaussian per key from centered offsets.
    4. Rasterise the canvas: per pixel, score every key by
            Mahalanobis log-density + spatial prior
       and take the argmax. Anchor override (radial disc within
       ANCHOR_FRAC of the key's midpoint) forces a pixel to that key.
    5. Draw 1-sigma (solid) + 2-sigma (dashed) ellipses + mean cross.

Usage:
    python gaussian_boundaries_pdf.py <cleaned.csv> [output.pdf]

    If output is omitted, writes <stem>_gaussian.pdf next to the input.

Tunables (match Swift constants):
    MIN_SAMPLES        = 5
    RIDGE_FRAC         = 0.05
    ANCHOR_FRAC        = 0.20
    SPATIAL_PRIOR_FRAC = 0.40
    RASTER_STEP        = 2.0     (pt)
"""

import sys
import csv
import math
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch, Ellipse
from matplotlib.colors import hsv_to_rgb


# ══════════════════════════════════════════════════════════════════════════
# Port of GaussianKeyModel.swift — same types, fields, method names.
# ══════════════════════════════════════════════════════════════════════════

# ── Gaussian2D ────────────────────────────────────────────────────────────
#
# Centered-offset 2D Gaussian. muX/muY are mean offsets from the key's
# geometric center. sxx/syy/sxy are the covariance Sigma; pxx/pyy/pxy are
# the precision Sigma^-1 (precomputed for speed).

@dataclass
class Gaussian2D:
    muX:    float
    muY:    float
    sxx:    float
    syy:    float
    sxy:    float
    pxx:    float
    pyy:    float
    pxy:    float
    logDet: float
    count:  int

    def log_score(self, dx: float, dy: float) -> float:
        """Mahalanobis log-density of (dx, dy) expressed as an offset from
        the key's center (same reference frame as muX, muY)."""
        ux = dx - self.muX
        uy = dy - self.muY
        m2 = self.pxx * ux * ux + 2.0 * self.pxy * ux * uy + self.pyy * uy * uy
        return -0.5 * (m2 + self.logDet)


# ── GaussianKeyModel ──────────────────────────────────────────────────────

class GaussianKeyModel:

    # Minimum correct taps required to fit a key. Below this a fallback
    # isotropic Gaussian is used so every key still claims territory.
    minSamples: int = 5

    # Ridge fraction of mean key width (added to Sigma diagonal^2).
    ridgeFrac: float = 0.05

    # Anchor disc radius as a fraction of the key's smaller half-side.
    anchorFrac: float = 0.20

    # Spatial prior sigma as a fraction of key width/height.
    spatialPriorFrac: float = 0.40

    def __init__(self, gaussians: dict | None = None):
        self.gaussians: dict[str, Gaussian2D] = gaussians or {}

    # ── Fitting ────────────────────────────────────────────────────────
    @staticmethod
    def fit(events: list[dict], keys: list[str]) -> "GaussianKeyModel":
        """Fit one Gaussian per key from the CORRECT taps in `events`.
        A correct tap has is_correct==1 and its keyLabel equals the
        expected character (enforced upstream). Mistaps are excluded —
        they sit in the wrong reference frame to inform a given key's
        Gaussian."""
        correct = [
            e for e in events
            if (e.get("is_correct", "").strip() == "1"
                and e.get("key_label", "")
                and _safe_float(e.get("key_width"))  > 0
                and _safe_float(e.get("key_height")) > 0)
        ]
        by_key: dict[str, list[dict]] = {}
        for e in correct:
            by_key.setdefault(e["key_label"], []).append(e)

        result: dict[str, Gaussian2D] = {}
        for key in keys:
            samples = by_key.get(key, [])
            if len(samples) < GaussianKeyModel.minSamples:
                continue
            g = GaussianKeyModel._fit_single(samples)
            if g is not None:
                result[key] = g
        return GaussianKeyModel(result)

    @staticmethod
    def _fit_single(samples: list[dict]):
        n = len(samples)
        if n < GaussianKeyModel.minSamples:
            return None

        ox, oy, kws = [], [], []
        for e in samples:
            kw = _safe_float(e.get("key_width"))
            kh = _safe_float(e.get("key_height"))
            if kw <= 0 or kh <= 0:
                continue
            ox.append(_safe_float(e.get("tap_local_x")) - kw / 2.0)
            oy.append(_safe_float(e.get("tap_local_y")) - kh / 2.0)
            kws.append(kw)
        if len(ox) < GaussianKeyModel.minSamples:
            return None

        ox = np.asarray(ox)
        oy = np.asarray(oy)
        mean_kw = float(np.mean(kws))

        mu_x = float(ox.mean())
        mu_y = float(oy.mean())
        dx = ox - mu_x
        dy = oy - mu_y
        denom = max(1.0, len(ox) - 1.0)
        sxx = float((dx * dx).sum()) / denom
        syy = float((dy * dy).sum()) / denom
        sxy = float((dx * dy).sum()) / denom

        ridge = (GaussianKeyModel.ridgeFrac * mean_kw) ** 2
        sxx += ridge
        syy += ridge

        det = sxx * syy - sxy * sxy
        if det <= 0:
            return None
        inv = 1.0 / det
        return Gaussian2D(
            muX=mu_x, muY=mu_y,
            sxx=sxx, syy=syy, sxy=sxy,
            pxx= syy * inv,
            pyy= sxx * inv,
            pxy=-sxy * inv,
            logDet=math.log(det),
            count=len(ox),
        )

    @staticmethod
    def fallback_gaussian(frame: tuple) -> Gaussian2D:
        """Isotropic Gaussian sized to a key's frame — used when a key has
        too few correct taps so it still owns territory in the raster."""
        _, _, w, h = frame
        sigma = min(w, h) / 3.0
        s = sigma * sigma
        return Gaussian2D(
            muX=0.0, muY=0.0,
            sxx=s, syy=s, sxy=0.0,
            pxx=1.0 / s, pyy=1.0 / s, pxy=0.0,
            logDet=math.log(s * s),
            count=0,
        )

    # ── Spatial prior ──────────────────────────────────────────────────
    @staticmethod
    def spatial_prior(dx: float, dy: float, kw: float, kh: float) -> float:
        """log prior = -0.5 * ((out_x/sigma_x)^2 + (out_y/sigma_y)^2)
        where out_{x,y} is the signed distance *outside* the key's rect
        edge (0 inside). sigma_{x,y} = spatialPriorFrac * key width/height."""
        hx = kw / 2.0
        hy = kh / 2.0
        ox = max(0.0, abs(dx) - hx)
        oy = max(0.0, abs(dy) - hy)
        sx = GaussianKeyModel.spatialPriorFrac * kw
        sy = GaussianKeyModel.spatialPriorFrac * kh
        rx = ox / sx
        ry = oy / sy
        return -0.5 * (rx * rx + ry * ry)

    # ── Competitive argmax ─────────────────────────────────────────────
    def winner(self, p: tuple[float, float],
               frames: list[tuple[str, tuple[float, float, float, float]]]):
        """Returns the winning key for query point p.
        Precedence:
          1. Anchor override — radial disc around each key's center.
          2. Argmax of (Mahalanobis log-density + spatial prior) over all
             keys, using fallback Gaussian for unfit keys so every key
             claims some territory."""
        px, py = p

        # 1. Anchor override.
        for key, (fx, fy, fw, fh) in frames:
            r = GaussianKeyModel.anchorFrac * min(fw, fh) / 2.0
            dx = px - (fx + fw / 2.0)
            dy = py - (fy + fh / 2.0)
            if dx * dx + dy * dy <= r * r:
                return key

        # 2. Argmax over all keys.
        best_key = None
        best_score = -math.inf
        for key, frame in frames:
            fx, fy, fw, fh = frame
            g = self.gaussians.get(key) or GaussianKeyModel.fallback_gaussian(frame)
            dx = px - (fx + fw / 2.0)
            dy = py - (fy + fh / 2.0)
            s = g.log_score(dx, dy) + GaussianKeyModel.spatial_prior(dx, dy, fw, fh)
            if s > best_score:
                best_score = s
                best_key = key
        return best_key

    # ── Ellipse geometry ───────────────────────────────────────────────
    @staticmethod
    def ellipse(g: Gaussian2D, keyFrame: tuple):
        """Returns 1-sigma ellipse: (center, semi_a, semi_b, angle_radians)
        via eigendecomposition of the 2x2 covariance."""
        fx, fy, w, h = keyFrame
        cx = fx + w / 2.0 + g.muX
        cy = fy + h / 2.0 + g.muY

        tr  = g.sxx + g.syy
        det = g.sxx * g.syy - g.sxy * g.sxy
        disc = max(0.0, (tr * tr) / 4.0 - det)
        root = math.sqrt(disc)
        l1 = tr / 2.0 + root
        l2 = max(0.0, tr / 2.0 - root)

        if abs(g.sxy) > 1e-12:
            angle = math.atan2(l1 - g.sxx, g.sxy)
        else:
            angle = 0.0 if g.sxx >= g.syy else math.pi / 2

        return (cx, cy), math.sqrt(l1), math.sqrt(l2), angle


# ══════════════════════════════════════════════════════════════════════════
# Rendering / CSV loading / layout — same page geometry as Swift exporter.
# ══════════════════════════════════════════════════════════════════════════

RASTER_STEP = 2.0

PAGE_W = 612
PAGE_H = 792
MARGIN = 36
SIDE_PAD = 3
KEY_GAP = 6
ROW_GAP = 13
TOP_PAD = 11
HEADER_H = 40
HEADER_BOTTOM = 56

ROW0 = ["q","w","e","r","t","y","u","i","o","p"]
ROW1 = ["a","s","d","f","g","h","j","k","l"]
ROW2 = ["z","x","c","v","b","n","m"]
ALL_KEYS = ROW0 + ROW1 + ROW2 + ["space", "delete"]
VALID_KEYS = set(ALL_KEYS)


def _safe_float(v, default=0.0):
    try:
        return float(v)
    except (ValueError, TypeError):
        return default


# ── CSV loading ───────────────────────────────────────────────────────────

def load_correct_rows(csv_path: Path):
    """Returns (rows, participant_name, session_id). Filters to correct,
    non-outlier taps on known keys — what we fit Gaussians on."""
    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    if not rows:
        return [], "", ""

    first = rows[0].get("participant_first", "").strip()
    last  = rows[0].get("participant_last",  "").strip()
    participant = f"{first} {last}".strip()
    session_id = rows[0].get("session_id", "")

    valid = []
    for r in rows:
        if r.get("key_label", "") not in VALID_KEYS:
            continue
        if _safe_float(r.get("key_width")) <= 0 or _safe_float(r.get("key_height")) <= 0:
            continue
        flags = r.get("outlier_flags", "")
        if "spatial" in flags or "far_from_target" in flags:
            continue
        if r.get("is_correct", "").strip() != "1":
            continue
        valid.append(r)
    return valid, participant, session_id


# ── Frame layout (mirrors Swift buildFrames / keystrokes_to_pdf) ──────────

def build_frames(canvas_left, canvas_top, kw, sp, key_h, canvas_w):
    f: dict[str, tuple[float, float, float, float]] = {}
    y0 = canvas_top + TOP_PAD
    for i, k in enumerate(ROW0):
        f[k] = (canvas_left + SIDE_PAD + i * (kw + KEY_GAP), y0, kw, key_h)
    y1 = y0 + key_h + ROW_GAP
    row1_start = canvas_left + (canvas_w - 9 * kw - 8 * KEY_GAP) / 2
    for i, k in enumerate(ROW1):
        f[k] = (row1_start + i * (kw + KEY_GAP), y1, kw, key_h)
    y2 = y1 + key_h + ROW_GAP
    row2_start = canvas_left + SIDE_PAD + sp + KEY_GAP
    for i, k in enumerate(ROW2):
        f[k] = (row2_start + i * (kw + KEY_GAP), y2, kw, key_h)
    f["delete"] = (canvas_left + canvas_w - SIDE_PAD - sp, y2, sp, key_h)
    y3 = y2 + key_h + ROW_GAP
    f["space"] = (canvas_left + SIDE_PAD + sp + KEY_GAP, y3,
                  canvas_w - 2 * SIDE_PAD - 2 * sp - 2 * KEY_GAP, key_h)
    return f


# ── Vectorised raster (same math as model.winner) ─────────────────────────

def rasterise_winner(canvas, frames_ordered, model: GaussianKeyModel):
    """Returns winner_idx of shape (ny, nx). Same precedence as
    model.winner — anchor disc trumps argmax over (log-density + prior)."""
    cx, cy, cw, ch = canvas
    step = RASTER_STEP
    xs = np.arange(cx + step / 2, cx + cw, step)
    ys = np.arange(cy + step / 2, cy + ch, step)
    gx, gy = np.meshgrid(xs, ys)

    n_keys = len(frames_ordered)
    centres = np.zeros((n_keys, 2))
    mus     = np.zeros((n_keys, 2))
    precs   = np.zeros((n_keys, 3))   # pxx, pxy, pyy
    logdets = np.zeros(n_keys)
    anchor_r2 = np.zeros(n_keys)
    half_w  = np.zeros(n_keys)
    half_h  = np.zeros(n_keys)
    prior_sx = np.zeros(n_keys)
    prior_sy = np.zeros(n_keys)

    for i, (key, frame) in enumerate(frames_ordered):
        fx, fy, fw, fh = frame
        centres[i] = (fx + fw / 2.0, fy + fh / 2.0)
        g = model.gaussians.get(key) or GaussianKeyModel.fallback_gaussian(frame)
        mus[i]   = (g.muX, g.muY)
        precs[i] = (g.pxx, g.pxy, g.pyy)
        logdets[i] = g.logDet
        r = GaussianKeyModel.anchorFrac * min(fw, fh) / 2.0
        anchor_r2[i] = r * r
        half_w[i] = fw / 2.0
        half_h[i] = fh / 2.0
        prior_sx[i] = GaussianKeyModel.spatialPriorFrac * fw
        prior_sy[i] = GaussianKeyModel.spatialPriorFrac * fh

    # Stream per-key Mahalanobis log-density + spatial prior into argmax.
    best   = np.full(gx.shape, -np.inf)
    winner = np.zeros(gx.shape, dtype=np.int32)
    for i in range(n_keys):
        dxc = gx - centres[i, 0]           # query offset from key centre
        dyc = gy - centres[i, 1]
        dx = dxc - mus[i, 0]               # offset from Gaussian mean
        dy = dyc - mus[i, 1]
        pxx, pxy, pyy = precs[i]
        m2 = pxx * dx * dx + 2.0 * pxy * dx * dy + pyy * dy * dy
        log_s = -0.5 * (m2 + logdets[i])

        out_x = np.maximum(0.0, np.abs(dxc) - half_w[i])
        out_y = np.maximum(0.0, np.abs(dyc) - half_h[i])
        rx = out_x / prior_sx[i]
        ry = out_y / prior_sy[i]
        log_s = log_s - 0.5 * (rx * rx + ry * ry)

        mask = log_s > best
        best = np.where(mask, log_s, best)
        winner = np.where(mask, i, winner)

    # Anchor override — trumps the argmax.
    for i in range(n_keys):
        dxc = gx - centres[i, 0]
        dyc = gy - centres[i, 1]
        inside = (dxc * dxc + dyc * dyc) <= anchor_r2[i]
        winner = np.where(inside, i, winner)

    return winner


# ── Colours (same golden-ratio hash as Swift keyUIColor) ──────────────────

def key_color(key: str):
    idx = ALL_KEYS.index(key) if key in ALL_KEYS else 0
    hue = (idx * 0.618033988749895) % 1.0
    sat = 0.82 if idx % 2 == 0 else 0.65
    return hsv_to_rgb([hue, sat, 0.88])


# ── PDF rendering ─────────────────────────────────────────────────────────

def render_pdf(rows, model: GaussianKeyModel, participant, session_id, out_path):
    fig = plt.figure(figsize=(PAGE_W / 72, PAGE_H / 72), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAGE_W)
    ax.set_ylim(PAGE_H, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    # Teal header
    ax.add_patch(Rectangle((0, 0), PAGE_W, HEADER_H,
                           facecolor="#5AC8FA", alpha=0.90, edgecolor="none"))
    ax.text(MARGIN, 20,
            "Gaussian Keyboard \u2014 Learned Decision Boundaries",
            fontsize=14, fontweight="bold", color="white", va="center")
    ax.text(PAGE_W - MARGIN, 20,
            f"{len(rows)} taps  {len(model.gaussians)}/{len(ALL_KEYS)} fit",
            fontsize=11, family="monospace", color="white",
            va="center", ha="right")
    date_str = datetime.now().strftime("%Y-%m-%d")
    ax.text(MARGIN, 48,
            f"Participant: {participant or chr(0x2014)}   Date: {date_str}   "
            f"min-n={GaussianKeyModel.minSamples}  "
            f"anchor={GaussianKeyModel.anchorFrac}  "
            f"spatial={GaussianKeyModel.spatialPriorFrac}",
            fontsize=8, color="#888888", va="center")

    # Canvas geometry
    canvas_left  = MARGIN + SIDE_PAD
    canvas_right = PAGE_W - MARGIN - SIDE_PAD
    canvas_top   = HEADER_BOTTOM + 16
    canvas_w     = canvas_right - canvas_left
    kw = (canvas_w - 2 * SIDE_PAD - 9 * KEY_GAP) / 10
    sp = (canvas_w - 2 * SIDE_PAD - 7 * kw - 8 * KEY_GAP) / 2
    key_h = round(kw * 1.35)
    canvas_h = TOP_PAD + 4 * key_h + 3 * ROW_GAP + 8

    frames = build_frames(canvas_left, canvas_top, kw, sp, key_h, canvas_w)
    frames_ordered = [(k, frames[k]) for k in ALL_KEYS if k in frames]

    # Dark canvas
    ax.add_patch(Rectangle((canvas_left, canvas_top), canvas_w, canvas_h,
                           facecolor=(0.07, 0.07, 0.09), edgecolor="none"))

    # Winner raster
    winner = rasterise_winner(
        (canvas_left, canvas_top, canvas_w, canvas_h),
        frames_ordered, model
    )
    palette = np.array([[*key_color(k), 0.55] for k, _ in frames_ordered])
    rgba = palette[winner]
    ax.imshow(
        rgba,
        extent=(canvas_left, canvas_left + canvas_w,
                canvas_top + canvas_h, canvas_top),
        interpolation="nearest",
        zorder=1,
    )

    # Key outlines + labels
    for key, (x, y, w, h) in frames.items():
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0,rounding_size=5",
            facecolor="none",
            edgecolor=(1, 1, 1, 0.35),
            linewidth=0.6,
            zorder=2,
        ))
        display = "\u232B" if key == "delete" else (
                  "\u23B5" if key == "space"  else key)
        font_size = 7 if len(key) > 1 else max(6, h * 0.22)
        ax.text(x + 3, y + h - 4, display,
                fontsize=font_size, color="white",
                va="bottom", ha="left", fontweight="bold", zorder=10)

    # 1-sigma + 2-sigma ellipses + mean cross
    for key, frame in frames.items():
        g = model.gaussians.get(key)
        if g is None:
            continue
        (cx, cy), semi_a, semi_b, angle = GaussianKeyModel.ellipse(g, frame)
        angle_deg = math.degrees(angle)
        color = key_color(key)
        ax.add_patch(Ellipse(
            (cx, cy), width=semi_a * 4, height=semi_b * 4,
            angle=angle_deg, facecolor="none",
            edgecolor=(*color, 0.55), linewidth=0.5,
            linestyle=(0, (2, 2)), zorder=4,
        ))
        ax.add_patch(Ellipse(
            (cx, cy), width=semi_a * 2, height=semi_b * 2,
            angle=angle_deg, facecolor="none",
            edgecolor=(*color, 0.95), linewidth=1.0, zorder=5,
        ))
        ax.plot([cx - 3, cx + 3], [cy, cy], color="white", linewidth=0.9, zorder=6)
        ax.plot([cx, cx], [cy - 3, cy + 3], color="white", linewidth=0.9, zorder=6)

    # Correct tap dots — same filter as fitter.
    dx_pts, dy_pts = [], []
    for r in rows:
        frame = frames.get(r.get("key_label", ""))
        if not frame:
            continue
        kw_v = _safe_float(r.get("key_width"))
        kh_v = _safe_float(r.get("key_height"))
        if kw_v <= 0 or kh_v <= 0:
            continue
        nx = _safe_float(r.get("tap_local_x")) / kw_v
        ny = _safe_float(r.get("tap_local_y")) / kh_v
        fx, fy, fw, fh = frame
        dx_pts.append(fx + nx * fw)
        dy_pts.append(fy + ny * fh)
    ax.scatter(dx_pts, dy_pts, s=(2.2 ** 2) * 4,
               facecolor=(1, 1, 1, 0.25), edgecolors="none", zorder=7)

    # Legend (only keys actually fit)
    legend_y = canvas_top + canvas_h + 25
    lx = canvas_left
    for k, _ in frames_ordered:
        g = model.gaussians.get(k)
        if g is None:
            continue
        ax.add_patch(Circle((lx + 3, legend_y), 3.5,
                            facecolor=key_color(k), edgecolor="none"))
        disp = "del" if k == "delete" else ("sp" if k == "space" else k)
        ax.text(lx + 9, legend_y, f"{disp} (n={g.count})",
                fontsize=7, family="monospace", color="#888888", va="center")
        lx += 46
        if lx + 46 > canvas_right:
            break

    fig.savefig(out_path, format="pdf")
    plt.close(fig)


# ── Entry point ───────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    in_path  = Path(sys.argv[1]).expanduser()
    out_path = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 \
               else in_path.with_name(in_path.stem + "_gaussian.pdf")

    rows, participant, session_id = load_correct_rows(in_path)
    print(f"\nInput : {in_path}")
    print(f"Output: {out_path}")
    print(f"Correct taps (is_correct=1, non-outlier): {len(rows)}")

    if not rows:
        print("No valid rows to fit.")
        sys.exit(1)

    model = GaussianKeyModel.fit(rows, ALL_KEYS)
    print(f"Keys fit (n>={GaussianKeyModel.minSamples}): "
          f"{len(model.gaussians)} / {len(ALL_KEYS)}")

    # Per-key breakdown in point-space units.
    print("\nPer-key fit summary:")
    print(f"  {'key':<8} {'n':>5}  "
          f"{'muX':>7} {'muY':>7}  {'sigX':>6} {'sigY':>6} {'corr':>6}")
    for k in ALL_KEYS:
        g = model.gaussians.get(k)
        if g is None:
            continue
        sig_x = math.sqrt(g.sxx)
        sig_y = math.sqrt(g.syy)
        corr  = g.sxy / (sig_x * sig_y) if sig_x * sig_y > 0 else 0.0
        print(f"  {k:<8} {g.count:>5}  "
              f"{g.muX:>7.2f} {g.muY:>7.2f}  {sig_x:>6.2f} {sig_y:>6.2f} {corr:>6.2f}")

    render_pdf(rows, model, participant, session_id, out_path)
    print(f"\nPDF written to: {out_path}")


if __name__ == "__main__":
    main()
