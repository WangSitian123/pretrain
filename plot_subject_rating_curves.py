import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA_ROOT = r"\\10.16.57.94\dataset1\sitian"
OUTPUT_DIR = os.path.join("vis", "rating_curves")
SUBJECT_IDS = list(range(1, 12))

RATING_COLUMNS = [
    "Inspired",
    "Determined",
    "Attentive",
    "Active",
    "Upset",
    "Hostile",
    "Ashamed",
    "Nervous",
    "Afraid",
    "Alert",
    "Degree of Fatigue",
]

FIGSIZE = (16, 24)
LINE_WIDTH = 1.2
MARKER_SIZE = 3.0
TITLE_FONT_SIZE = 12
AXIS_LABEL_FONT_SIZE = 10
TICK_LABEL_FONT_SIZE = 9
DAY_SHADE_COLOR = "#d9d9d9"
DAY_SHADE_ALPHA = 0.28
DPI = 300

YMIN = 1.0
YMAX = 5.0
N_ROWS = 7
N_COLS = 2
START_TIME_COLUMN = " StartTime "


def load_subject_ratings(subject_id: int) -> pd.DataFrame:
    rating_file = os.path.join(DATA_ROOT, "RankingData", f"sub{subject_id}", f"sub{subject_id}.xlsx")
    df = pd.read_excel(rating_file, usecols=[START_TIME_COLUMN, *RATING_COLUMNS])
    df[START_TIME_COLUMN] = pd.to_datetime(df[START_TIME_COLUMN])
    df["Date"] = df[START_TIME_COLUMN].dt.date
    df = df.sort_values(START_TIME_COLUMN).reset_index(drop=True)
    return df


def build_plot_series(df: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    series: list[tuple[str, np.ndarray]] = []
    scores = df[RATING_COLUMNS].to_numpy(dtype=np.float32)

    for column_name in RATING_COLUMNS:
        series.append((column_name, df[column_name].to_numpy(dtype=np.float32)))

    positive_mean = scores[:, 0:4].mean(axis=1)
    negative_mean = scores[:, 4:9].mean(axis=1)
    series.append(("Positive Mean", positive_mean))
    series.append(("Negative Mean", negative_mean))
    return series


def shade_day_background(ax: plt.Axes, dates: pd.Series) -> None:
    day_values = dates.to_numpy()
    start_idx = 0

    for idx in range(1, len(day_values) + 1):
        is_boundary = idx == len(day_values) or day_values[idx] != day_values[start_idx]
        if is_boundary:
            day_block_idx = len(np.unique(day_values[:start_idx + 1])) - 1
            if day_block_idx % 2 == 0:
                ax.axvspan(start_idx - 0.5, idx - 0.5, color=DAY_SHADE_COLOR, alpha=DAY_SHADE_ALPHA, zorder=0)
            start_idx = idx


def plot_subject_figure(subject_id: int, df: pd.DataFrame, series_dict: list[tuple[str, np.ndarray]]) -> None:
    x = np.arange(len(df), dtype=np.int32)
    fig, axes = plt.subplots(N_ROWS, N_COLS, figsize=FIGSIZE, sharex=True)
    axes_flat = axes.flatten()

    for ax, (title, values) in zip(axes_flat, series_dict):
        shade_day_background(ax, df["Date"])
        ax.plot(
            x,
            values,
            color="#1f77b4",
            marker="o",
            linewidth=LINE_WIDTH,
            markersize=MARKER_SIZE,
            zorder=2,
        )
        ax.set_title(title, fontsize=TITLE_FONT_SIZE)
        ax.set_ylabel("Rating", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylim(YMIN, YMAX)
        ax.set_xlim(-0.5, len(df) - 0.5)
        ax.set_xticks([])
        ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
        ax.tick_params(axis="y", labelsize=TICK_LABEL_FONT_SIZE)
        ax.grid(axis="y", alpha=0.25)

    for ax in axes_flat[len(series_dict):]:
        ax.axis("off")

    for ax in axes[-1, :]:
        if ax.axison:
            ax.set_xlabel("Time order", fontsize=AXIS_LABEL_FONT_SIZE)

    fig.suptitle(f"Subject {subject_id} Rating Curves", fontsize=TITLE_FONT_SIZE + 2)
    fig.tight_layout(rect=(0, 0, 1, 0.985))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"subject_{subject_id}_rating_curves.png")
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> None:
    for subject_id in SUBJECT_IDS:
        df = load_subject_ratings(subject_id)
        series_dict = build_plot_series(df)
        plot_subject_figure(subject_id, df, series_dict)


if __name__ == "__main__":
    main()
