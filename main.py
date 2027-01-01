from dataclasses import dataclass
from datetime import datetime, timedelta

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import soundfile as sf

FRAME_SECONDS = 0.125       # short enough to catch single bangs
BUCKET_SECONDS = 10         # time resolution of the result

FLOOR_PERCENTILE = 5        # the file's own "quiet" level
THRESHOLD_DB = 15           # a frame is "loud" this far above the floor
EDGE_FRACTION = 0.5         # show starts/ends at half of its peak activity
SMOOTH_SECONDS = 60
MAX_GAP_SECONDS = 120       # shorter lulls do not end the show

OUTPUT_PNG = "silvester_comparison.png"
BASE_DATE = datetime(2000, 1, 1)
MIDNIGHT = BASE_DATE + timedelta(days=1)


@dataclass(frozen=True)
class AudioRecording:
    filename: str
    label: str
    start_time: str  # "HH:MM:SS"
    note: str = ""

    def start_datetime(self) -> datetime:
        t = datetime.strptime(self.start_time, "%H:%M:%S")
        dt = BASE_DATE.replace(hour=t.hour, minute=t.minute, second=t.second)
        return dt + timedelta(days=1) if t.hour < 12 else dt


def read_levels(filename):
    """Stream a file. Return per-frame level (dBFS), frame start (s),
    total duration (s) and share of clipped samples."""
    levels, times = [], []
    position = clipped = total = 0
    with sf.SoundFile(filename) as f:
        sr = f.samplerate
        for block in f.blocks(blocksize=sr * BUCKET_SECONDS, dtype="float32", always_2d=True):
            n = len(block)
            power = np.mean(np.square(block, dtype=np.float64), axis=1)
            n_frames = max(1, round(n / (sr * FRAME_SECONDS)))
            edges = np.linspace(0, n, n_frames + 1).astype(int)
            mean_power = np.add.reduceat(power, edges[:-1]) / np.diff(edges)
            levels.append(10 * np.log10(mean_power + 1e-12))
            times.append((position + edges[:-1]) / sr)
            clipped += int(np.count_nonzero(np.abs(block) >= 0.999))
            total += block.size
            position += n
    if not levels:
        raise ValueError(f"{filename} contains no audio")
    return np.concatenate(levels), np.concatenate(times), position / sr, clipped / total


def activity_per_bucket(levels, times, threshold_db):
    """Share of loud frames per bucket. A short last bucket is kept and
    divided by its own frame count, so it is not biased low."""
    floor = np.percentile(levels, FLOOR_PERCENTILE)
    loud = pd.Series(levels > floor + threshold_db, dtype=float)
    bucket = (times // BUCKET_SECONDS).astype(int)
    return loud.groupby(bucket).mean().to_numpy()


def smooth_activity(activity):
    """Rolling mean, so that single quiet buckets do not split the show."""
    window = SMOOTH_SECONDS // BUCKET_SECONDS
    smooth = pd.Series(activity).rolling(window, center=True, min_periods=1).mean().to_numpy()
    return smooth


def show_limits(activity, start_dt):
    """Return (first, last) bucket index of the show around midnight, or None."""
    smooth = smooth_activity(activity)
    offsets = (MIDNIGHT - start_dt).total_seconds()
    t = np.arange(len(smooth)) * BUCKET_SECONDS - offsets  # seconds after midnight
    near = np.flatnonzero((t >= -300) & (t <= 900))
    if near.size == 0 or smooth[near].max() == 0:
        return None
    peak = near[np.argmax(smooth[near])]
    active = np.flatnonzero(smooth >= EDGE_FRACTION * smooth[peak])
    max_step = MAX_GAP_SECONDS // BUCKET_SECONDS + 1
    groups = np.split(active, np.flatnonzero(np.diff(active) > max_step) + 1)
    group = next(g for g in groups if peak in g)
    return int(group[0]), int(group[-1])


def analyze(rec):
    print(f"\n{rec.label}: reading {rec.filename} ...")
    levels, times, duration, clipped = read_levels(rec.filename)
    start = rec.start_datetime()
    print(f"  recorded {start:%H:%M:%S} to {start + timedelta(seconds=duration):%H:%M:%S}, "
          f"clipped samples: {clipped:.3%}")

    result = None
    for threshold in (THRESHOLD_DB - 5, THRESHOLD_DB, THRESHOLD_DB + 5):
        activity = activity_per_bucket(levels, times, threshold)
        limits = show_limits(activity, start)
        if limits is None:
            print(f"  +{threshold} dB: no show found near midnight")
            show = None
        else:
            first, last = limits
            begin = first * BUCKET_SECONDS
            end = min((last + 1) * BUCKET_SECONDS, duration)
            show = (start + timedelta(seconds=begin), start + timedelta(seconds=end))
            cut = []
            if first == 0:
                cut.append("already running at recording start")
            if last == len(activity) - 1:
                cut.append("still running at recording end")
            note = f"  (at least: {', '.join(cut)})" if cut else ""
            print(f"  +{threshold} dB: {show[0]:%H:%M:%S} to {show[1]:%H:%M:%S} "
                  f"= {(end - begin) / 60:.1f} min{note}")
        if threshold == THRESHOLD_DB:
            result = (activity, show)

    activity, show = result
    # bucket edges; the last one is the true end of the file
    edges = [start + timedelta(seconds=min(i * BUCKET_SECONDS, duration))
             for i in range(len(activity) + 1)]
    return rec, edges, activity, show


def plot(results):
    fig, axes = plt.subplots(len(results), 1, figsize=(11, 2.6 * len(results)),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    # one shared time range, with a little room for the leftmost y-axis labels
    pad = timedelta(minutes=8)
    t_min = min(edges[0] for _, edges, _, _ in results) - pad
    t_max = max(edges[-1] for _, edges, _, _ in results) + pad
    axes[0, 0].set_xlim(t_min, t_max)

    for ax, (rec, edges, activity, show) in zip(axes[:, 0], results):
        start, end = edges[0], edges[-1]
        # hatch the times without audio
        for a, b in ((t_min, start), (end, t_max)):
            ax.axvspan(a, b, facecolor="#e4e4e4", edgecolor="#b0b0b0", hatch="//", linewidth=0, zorder=1)
            if b - a > timedelta(minutes=15):
                ax.text(a + (b - a) / 2, 50, "no audio", ha="center", va="center", color="#444444",
                        bbox=dict(facecolor="white", edgecolor="none", pad=3), zorder=3)
        # the y-axis stands where the audio starts
        ax.spines["left"].set_position(("data", mdates.date2num(start)))
        ax.spines["bottom"].set_bounds(mdates.date2num(start), mdates.date2num(end))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow("line")  # keeps axis and tick labels above the hatching
        ax.stairs(activity * 100, mdates.date2num(edges), fill=True)
        title = f"{rec.label} (start {rec.start_time})"
        if rec.note.strip():
            title += f" — {rec.note.strip()}"
        if show:
            ax.axvspan(*show, color="orange", alpha=0.2)
            cut = show[0] <= edges[0] or show[1] >= edges[-1]  # recording cuts it off
            title += f": show {'at least ' if cut else ''}{(show[1] - show[0]).total_seconds() / 60:.1f} min"
        ax.axvline(end, color="gray", linestyle="--", linewidth=1)  # recording end
        ax.text(mdates.date2num(start), 1.03, title, transform=ax.get_xaxis_transform(), fontsize=10)
        ax.set_ylabel("loud frames (%)")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
    last_ax = axes[-1, 0]
    last_ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    last_ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    last_ax.set_xlabel("time of day (HH:MM)")
    handles = [
        Patch(color="C0", label=f"loud frames per {BUCKET_SECONDS} s (> {THRESHOLD_DB} dB above the file's quiet level)"),
        Patch(color="orange", alpha=0.3, label=f"main fireworks (≥ {EDGE_FRACTION:.0%} of peak activity)"),
        Line2D([], [], color="gray", linestyle="--", label="recording end"),
        Patch(facecolor="#e4e4e4", edgecolor="#b0b0b0", hatch="//", label="no audio"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False, fontsize=9)
    fig.savefig(OUTPUT_PNG, dpi=100)
    plt.close(fig)
    print(f"\nSaved {OUTPUT_PNG}")


def main():
    recordings = [
        AudioRecording("Silvester 2024.flac", "Silvester 2024", "22:37:00", note="Mic unknown"),
        AudioRecording("Silvester 2025.flac", "Silvester 2025", "23:13:00", note="Mic unknown"),
        AudioRecording("Silvester 2026.flac", "Silvester 2026", "22:44:00", note="Samson GoMic"),
    ]
    plot([analyze(r) for r in recordings])


if __name__ == "__main__":
    main()