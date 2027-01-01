from dataclasses import dataclass
from datetime import datetime, timedelta
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import soundfile as sf

# Should stay 60 if we want to analyze only a few hours.
# 3600 might be useful though if audio is multiple days.
BUCKET_SIZE_SECONDS = 60

PLOT_WIDTH_PX = 1000
SUBPLOT_HEIGHT_PX = 220
DPI = 100  # 1000 px / 100 DPI = 10 inches of axes width

OUTPUT_PNG = "silvester_comparison.png"

# Anchor date used only to place HH:MM:SS on a continuous timeline
BASE_DATE = datetime(2000, 1, 1)


@dataclass(frozen=True)
class AudioRecording:
    filename: str
    label: str
    start_time: str  # "HH:MM:SS", e.g. "23:45:00" or "00:02:30"
    note: str = ""
    rollover_at_noon: bool = True  # Times < 12:00:00 move to the next day for Silvester spans

    def start_datetime(self) -> datetime:
        parsed = datetime.strptime(self.start_time, "%H:%M:%S")
        dt = BASE_DATE.replace(hour=parsed.hour, minute=parsed.minute, second=parsed.second)
        if self.rollover_at_noon and parsed.hour < 12:
            dt += timedelta(days=1)
        return dt


def print_memory_usage() -> None:
    process = psutil.Process(os.getpid())
    rss_mb = process.memory_info().rss / 1024 / 1024
    print(f"Memory (MB) used by this Python process: {rss_mb:.2f} MB")


def process_audio(recording: AudioRecording, bucket_seconds: int = BUCKET_SIZE_SECONDS) -> pd.DataFrame:
    print_memory_usage()
    start_dt = recording.start_datetime()
    print(f"Streaming {recording.filename} (start={recording.start_time})...")

    rows: list[dict[str, object]] = []
    sample_index = 0

    with sf.SoundFile(recording.filename) as audio_file:
        sample_rate = audio_file.samplerate
        block_size = sample_rate * bucket_seconds

        for block in audio_file.blocks(blocksize=block_size, dtype="float32", always_2d=True):
            summarized_amplitude = float(np.abs(block).sum())
            bucket_dt = start_dt + timedelta(seconds=sample_index / sample_rate)

            rows.append({
                "time_bucket": bucket_dt,
                "amplitude": summarized_amplitude,
            })
            sample_index += len(block)

    print_memory_usage()
    df = pd.DataFrame(rows, columns=["time_bucket", "amplitude"])
    print(f"Aggregated {recording.filename}: {len(df)} buckets.")
    return df


def format_subplot_title(recording: AudioRecording) -> str:
    title = f"{recording.label} (start {recording.start_time})"
    if recording.note.strip():
        title = f"{title} — {recording.note.strip()}"
    return title


def plot_stacked_recordings(
    datasets: list[tuple[AudioRecording, pd.DataFrame]],
    output_path: str = OUTPUT_PNG,
) -> None:
    non_empty = [(rec, df) for rec, df in datasets if not df.empty]
    n = len(non_empty)
    if n == 0:
        return

    left_margin_px = 110
    right_margin_px = 30
    top_margin_px = 55
    bottom_margin_px = 65
    vspace_px = 35

    fig_width_px = left_margin_px + PLOT_WIDTH_PX + right_margin_px
    fig_height_px = top_margin_px + bottom_margin_px + n * SUBPLOT_HEIGHT_PX + (n - 1) * vspace_px

    fig = plt.figure(figsize=(fig_width_px / DPI, fig_height_px / DPI), dpi=DPI)

    min_time = min(df["time_bucket"].min() for _, df in non_empty)
    max_time = max(
        df["time_bucket"].max() + timedelta(seconds=BUCKET_SIZE_SECONDS)
        for _, df in non_empty
    )

    axes = []
    for idx, (recording, df) in enumerate(non_empty):
        ax_bottom_px = (
            bottom_margin_px + (n - 1 - idx) * (SUBPLOT_HEIGHT_PX + vspace_px)
        )
        rect = [
            left_margin_px / fig_width_px,
            ax_bottom_px / fig_height_px,
            PLOT_WIDTH_PX / fig_width_px,
            SUBPLOT_HEIGHT_PX / fig_height_px,
        ]
        ax = fig.add_axes(rect, sharex=axes[0] if axes else None)
        axes.append(ax)

        ax.plot(df["time_bucket"], df["amplitude"], linewidth=1.0)
        ax.set_ylabel("amplitude")
        ax.set_title(format_subplot_title(recording), loc="left", fontsize=10)
        ax.grid(True, alpha=0.3)

        if idx < n - 1:
            plt.setp(ax.get_xticklabels(), visible=False)

    span_minutes = (max_time - min_time).total_seconds() / 60.0
    tick_interval_minutes = 10 if span_minutes <= 360 else 60

    axes[0].set_xlim(min_time, max_time)
    axes[-1].xaxis.set_major_locator(mdates.MinuteLocator(interval=tick_interval_minutes))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[-1].set_xlabel("time of day (HH:MM)")

    fig.suptitle("Aggregated Audio Data (Aligned by Start Time)", y=1 - (18 / fig_height_px), fontsize=12)

    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    print(f"Saved single figure to {output_path} ({fig_width_px}x{fig_height_px} px, plot width={PLOT_WIDTH_PX} px).")


def main() -> None:
    recordings = [
        AudioRecording("Silvester 2024.flac", "Silvester 2024", start_time="22:37:00", note="Mic unknown"),
        AudioRecording("Silvester 2025.flac", "Silvester 2025", start_time="23:13:00", note="Mic unknown"),
        AudioRecording("Silvester 2026.flac", "Silvester 2026", start_time="22:44:00", note="Samson GoMic"),
    ]

    datasets = [(rec, process_audio(rec)) for rec in recordings]
    plot_stacked_recordings(datasets, OUTPUT_PNG)


if __name__ == "__main__":
    main()