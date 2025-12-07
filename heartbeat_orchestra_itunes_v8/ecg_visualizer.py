from typing import Tuple, Optional
import io
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection


# ---------- base ECG waveform ----------

def _generate_base_ecg(num_beats: int, points_per_beat: int = 220) -> np.ndarray:
    """Synthetic ECG-like waveform template (visual only)."""
    t = np.linspace(0, 1, points_per_beat)

    # Simplified P, QRS, T components
    p = 0.15 * np.exp(-((t - 0.18) ** 2) / 0.003)
    qrs = (
        -0.25 * np.exp(-((t - 0.46) ** 2) / 0.0008)
        + 1.0 * np.exp(-((t - 0.50) ** 2) / 0.00025)
        - 0.35 * np.exp(-((t - 0.54) ** 2) / 0.0008)
    )
    tw = 0.35 * np.exp(-((t - 0.78) ** 2) / 0.0045)
    beat = p + qrs + tw

    signal = np.tile(beat, num_beats)
    return signal


# ---------- helper shapes ----------

def _heart_shape(t: np.ndarray):
    """Parametric heart curve in a roughly unit box."""
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    x /= 18.0
    y /= 18.0
    return x, y


def _star_polygon(num_points: int = 5):
    angles = np.linspace(0, 2 * np.pi, num_points * 2 + 1)
    r = np.empty_like(angles)
    r[::2] = 1.0
    r[1::2] = 0.45
    x = r * np.cos(angles)
    y = r * np.sin(angles)
    return x, y


# ---------- backgrounds ----------

def _build_background(ax, x, y_min, y_max, style: str, rng: np.random.Generator) -> None:
    pad_min = y_min - 0.35 * (y_max - y_min)
    pad_max = y_max + 0.35 * (y_max - y_min)

    if style == "clean":
        ax.set_facecolor((1.0, 1.0, 1.0))
        return

    if style == "dreamy":
        # soft pastel gradient background
        ax.set_facecolor((1.0, 1.0, 1.0))
        w = 512
        h = 256
        grad = np.linspace(0, 1, w)
        grad = np.tile(grad, (h, 1))

        # pastel gradient from warm to cool
        c1 = np.array([1.0, 0.92, 0.96])  # very light pink
        c2 = np.array([0.90, 0.93, 1.0])  # very light blue
        c3 = np.array([0.98, 0.96, 0.90])  # very light cream

        # blend horizontally
        rgb = np.zeros((h, w, 3))
        for i in range(3):
            rgb[:, :, i] = (
                (1 - grad) * c1[i]
                + grad * c2[i]
            )
        # vertical subtle mix with cream
        v = np.linspace(0, 1, h).reshape(-1, 1)
        for i in range(3):
            rgb[:, :, i] = (1 - 0.25 * v) * rgb[:, :, i] + 0.25 * v * c3[i]

        ax.imshow(
            rgb,
            extent=(x[0], x[-1], pad_min, pad_max),
            origin="lower",
            aspect="auto",
            zorder=0,
        )
        ax.grid(False)
        return

    if style == "sky":
        # pale blue sky with translucent big stars + snow points
        # base gentle vertical gradient
        w, h = 256, 256
        v = np.linspace(0, 1, h).reshape(-1, 1)
        base = np.ones((h, w, 3))
        top = np.array([0.90, 0.96, 1.0])
        bottom = np.array([0.96, 0.99, 1.0])
        for i in range(3):
            base[:, :, i] = v * top[i] + (1 - v) * bottom[i]
        ax.imshow(
            base,
            extent=(x[0], x[-1], pad_min, pad_max),
            origin="lower",
            aspect="auto",
            zorder=0,
        )

        # big translucent stars (more visible, not squashed)
        sx, sy = _star_polygon()
        for _ in range(14):
            cx = rng.uniform(x[0] - 0.1 * (x[-1] - x[0]), x[-1] + 0.1 * (x[-1] - x[0]))
            cy = rng.uniform(pad_min, pad_max)
            scale = rng.uniform(0.18, 0.32) * (pad_max - pad_min)
            xs = cx + sx * scale
            ys = cy + sy * scale
            col = (1.0, 1.0, 1.0)
            ax.fill(xs, ys, color=col, alpha=0.30, zorder=1)

        # snow dots
        for _ in range(260):
            xx = rng.uniform(x[0], x[-1])
            yy = rng.uniform(pad_min, pad_max)
            ax.plot(
                xx,
                yy,
                marker=".",
                markersize=rng.uniform(0.6, 1.9),
                color=(1.0, 1.0, 1.0),
                alpha=rng.uniform(0.30, 0.80),
                zorder=1,
            )
        ax.grid(False)
        return

    if style == "hearts":
        # big overlapping pastel hearts like the reference poster
        # soft tinted background instead of pure white
        ax.set_facecolor((0.97, 0.95, 0.99))  # very light lilac/pink
        t = np.linspace(0, 2 * np.pi, 260)
        hx, hy = _heart_shape(t)
        colors = [
            (1.0, 0.80, 0.88),  # pink
            (0.82, 0.86, 1.0),  # blue
            (0.93, 0.86, 1.0),  # purple
        ]
        for _ in range(14):
            cx = rng.uniform(x[0] - 0.20 * (x[-1] - x[0]), x[-1] + 0.20 * (x[-1] - x[0]))
            cy = rng.uniform(pad_min - 0.10 * (pad_max - pad_min), pad_max + 0.15 * (pad_max - pad_min))
            scale = rng.uniform(0.45, 0.90) * (pad_max - pad_min)
            col = colors[rng.integers(0, len(colors))]
            xs = cx + hx * scale * 0.11
            ys = cy + hy * scale * 0.11
            ax.fill(xs, ys, color=col, alpha=0.24, zorder=0)

        ax.grid(False)
        return

    if style == "cosmos":
        # deep blue background with golden stars only (no polygon bands)
        base_color = (8/255, 14/255, 40/255)
        ax.set_facecolor(base_color)

        # golden stars
        for _ in range(320):
            xx = rng.uniform(x[0], x[-1])
            yy = rng.uniform(pad_min, pad_max)
            size = rng.uniform(0.4, 2.0)
            col = (0.98, 0.90, 0.55)
            ax.plot(
                xx,
                yy,
                marker=".",
                markersize=size,
                color=col,
                alpha=rng.uniform(0.45, 0.95),
                zorder=1,
            )

        ax.grid(False)
        return

    # fallback
    ax.set_facecolor((1.0, 1.0, 1.0))


# ---------- color palette ----------

def _get_line_color(valence: float, valence_influence: float, color_theme: str, rng: np.random.Generator):
    # pastel palettes (low saturation)
    cold = np.array([124/255, 170/255, 216/255])   # soft blue
    warm = np.array([215/255, 150/255, 167/255])   # muted rose
    dreamy = np.array([205/255, 168/255, 232/255]) # lavender
    mono = np.array([70/255, 70/255, 75/255])      # dark grey

    if color_theme == "auto":
        c = (1 - valence_influence * valence) * cold + (valence_influence * valence) * warm
        return tuple(c.tolist())
    elif color_theme == "warm":
        return tuple(warm.tolist())
    elif color_theme == "cool":
        return tuple(cold.tolist())
    elif color_theme == "dreamy":
        return tuple(dreamy.tolist())
    elif color_theme == "mono":
        return tuple(mono.tolist())
    elif color_theme == "random":
        base = rng.random(3) * 0.35 + 0.45  # pastel range
        return tuple(base.tolist())
    else:
        return tuple(warm.tolist())


# ---------- main generator ----------

def generate_ecg_art(
    *,
    duration_sec: float,
    bpm: float,
    energy: float,
    valence: float,
    danceability: float,
    peak_height_scale: float = 1.0,
    color_theme: str = "auto",
    color_mode: str = "solid",
    line_width: float = 1.5,
    line_opacity: float = 0.9,
    line_style: str = "solid",
    glow_strength: float = 0.6,
    tempo_influence: float = 1.0,
    energy_influence: float = 1.0,
    valence_influence: float = 1.0,
    seed: int = 42,
    dpi: int = 150,
    background_style: str = "clean",
    annotate_text: Optional[str] = None,
) -> Tuple[Figure, bytes]:
    """Generate an ECG-like artwork as a Matplotlib figure and PNG bytes."""
    rng = np.random.default_rng(seed)

    # tempo influence in [0.01, 3.0] -> factor roughly [0.3, 2.1]
    tempo_factor = 0.3 + 0.6 * tempo_influence
    effective_bpm = max(20.0, bpm * tempo_factor)
    beats_per_sec = effective_bpm / 60.0
    num_beats = max(2, int(duration_sec * beats_per_sec))

    base = _generate_base_ecg(num_beats, points_per_beat=220)

    amp_scale = (0.25 + energy_influence * energy * 1.8) * peak_height_scale
    signal = base * amp_scale

    # controlled noise (more for energetic & danceable tracks)
    noise_level = 0.015 + 0.08 * energy + 0.10 * danceability
    noise = rng.normal(scale=noise_level, size=signal.shape)
    signal += noise

    # gentle baseline drift
    x = np.linspace(0, duration_sec, signal.size)
    drift = 0.02 * np.sin(2 * np.pi * x / (duration_sec * 0.9))
    signal += drift

    y_min, y_max = float(signal.min()), float(signal.max())
    if abs(y_max - y_min) < 1e-6:
        y_min, y_max = -1.0, 1.0

    fig = plt.figure(figsize=(10, 3), dpi=dpi)
    ax = fig.add_subplot(111)

    _build_background(ax, x, y_min, y_max, background_style, rng)

    line_color = _get_line_color(valence, valence_influence, color_theme, rng)

    # draw line
    if color_mode == "solid":
        ax.plot(
            x,
            signal,
            color=line_color,
            linewidth=line_width,
            alpha=line_opacity,
            linestyle=line_style,
            solid_joinstyle="round",
            solid_capstyle="round",
            zorder=2,
        )
    else:
        points = np.array([x, signal]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        if color_mode == "gradient":
            base_c = np.array(line_color)
            other = np.array([1.0, 1.0, 1.0])
            colors = []
            for i in range(len(segments)):
                t = i / max(1, len(segments) - 1)
                c = (1 - t) * base_c + t * other
                colors.append(tuple(c.tolist()))
        else:  # rainbow-ish pastel
            cmap = plt.get_cmap("plasma")
            colors = [cmap(i / max(1, len(segments) - 1)) for i in range(len(segments))]
        lc = LineCollection(
            segments,
            colors=colors,
            linewidths=line_width,
            linestyles=line_style,
            alpha=line_opacity,
            zorder=2,
        )
        ax.add_collection(lc)

    # glow
    if glow_strength > 0:
        for i in range(1, 4):
            alpha = glow_strength * (0.20 / i) * line_opacity
            lw = line_width + 2.5 * i
            ax.plot(
                x,
                signal,
                color=line_color,
                linewidth=lw,
                alpha=alpha,
                linestyle=line_style,
                zorder=1,
            )

    # annotation (song title only), small cursive-like italic
    pad_min = y_min - 0.35 * (y_max - y_min)
    pad_max = y_max + 0.35 * (y_max - y_min)
    if annotate_text:
        ax.text(
            x[0] + 0.02 * (x[-1] - x[0]),
            pad_max - 0.06 * (pad_max - pad_min),
            annotate_text,
            fontsize=11,
            fontstyle="italic",
            fontfamily="cursive",
            color=(0.20, 0.20, 0.22),
            alpha=0.95,
            ha="left",
            va="top",
            zorder=3,
        )

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(pad_min, pad_max)

    plt.tight_layout(pad=0.3)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.1)
    buf.seek(0)
    png_bytes = buf.getvalue()
    buf.close()
    return fig, png_bytes
