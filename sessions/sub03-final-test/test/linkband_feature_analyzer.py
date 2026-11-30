
#!/usr/bin/env python3
"""
LinkBand feature analyzer.

Input:
    session/
        eeg.csv
        ppg.csv
        acc.csv
        events.jsonl
        session.json

Output:
    output/
        windows.csv
        timeline.csv
        segments.csv
        report.json
        report.md
        overview.png

Install:
    pip install numpy pandas scipy matplotlib

Run:
    python linkband_feature_analyzer.py sessions/sub03-final-test

Optional:
    python linkband_feature_analyzer.py sessions/sub03-final-test \
        --output results/sub03-final-test \
        --window 4 \
        --step 1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import (
    butter,
    sosfiltfilt,
    welch,
    find_peaks,
    peak_widths,
)
from scipy.ndimage import median_filter, binary_dilation


DEVICE_CLOCK_HZ = 32768.0

DEFAULTS = {
    "host_gap_seconds": 3.0,
    "window_seconds": 4.0,
    "step_seconds": 1.0,
    "eeg_stuck_raw": 8388607,
    "flat_duration_seconds": 0.5,
    "glitch_threshold_uv": 8000.0,
    "glitch_dilation_seconds": 0.3,
    "settling_slope_uv_s": 500.0,
    "settling_window_seconds": 5.0,
    "blink_low_hz": 0.5,
    "blink_high_hz": 8.0,
    "blink_prominence_uv": 80.0,
    "blink_min_width_seconds": 0.04,
    "blink_max_width_seconds": 0.6,
    "blink_pair_tolerance_seconds": 0.15,
    "acc_step": 256,
    "acc_threshold_steps": 3,
    "acc_rolling_seconds": 2.0,
}


def read_events(path: Path) -> list[dict]:
    events = []
    if not path.exists():
        return events

    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    return events


def load_session(path: Path) -> dict:
    session_file = path / "session.json"
    if session_file.exists():
        try:
            return json.loads(session_file.read_text())
        except json.JSONDecodeError:
            pass
    return {}


def load_stream(path: Path, name: str) -> pd.DataFrame:
    file = path / f"{name}.csv"
    if not file.exists():
        raise FileNotFoundError(file)

    df = pd.read_csv(file)

    required = {
        "dev_ts_raw",
        "host_monotonic_ns",
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{file.name}: missing columns {sorted(missing)}"
        )

    df["dev_ts_raw"] = pd.to_numeric(
        df["dev_ts_raw"], errors="coerce"
    )
    df["host_monotonic_ns"] = pd.to_numeric(
        df["host_monotonic_ns"], errors="coerce"
    )

    df = df.dropna(
        subset=["dev_ts_raw", "host_monotonic_ns"]
    ).reset_index(drop=True)

    return df


def session_start_monotonic(events: list[dict], streams: dict) -> float:
    starts = [
        float(e["host_monotonic_ns"]) / 1e9
        for e in events
        if e.get("kind") == "session_start"
        and e.get("host_monotonic_ns") is not None
    ]

    if starts:
        return min(starts)

    # Fallback only if the session_start event is missing.
    first_times = []

    for df in streams.values():
        if not df.empty:
            first_times.append(
                float(df["host_monotonic_ns"].iloc[0]) / 1e9
            )

    if not first_times:
        raise ValueError("No timestamps available")

    return min(first_times)


def segment_stream(
    df: pd.DataFrame,
    stream_name: str,
    session_start: float,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Split when device clock moves backwards or host gap > 3 seconds.

    Within each segment:
        time = device_seconds + median(host_seconds - device_seconds)
               - session_start
    """

    if df.empty:
        return df.copy(), []

    device_s = df["dev_ts_raw"].to_numpy(dtype=float) / DEVICE_CLOCK_HZ
    host_s = df["host_monotonic_ns"].to_numpy(dtype=float) / 1e9

    boundaries = [0]

    for i in range(1, len(df)):
        device_backwards = device_s[i] <= device_s[i - 1]
        host_gap = host_s[i] - host_s[i - 1] > DEFAULTS[
            "host_gap_seconds"
        ]

        if device_backwards or host_gap:
            boundaries.append(i)

    boundaries.append(len(df))

    frames = []
    metadata = []

    for segment_id, (a, b) in enumerate(
        zip(boundaries[:-1], boundaries[1:])
    ):
        part = df.iloc[a:b].copy().reset_index(drop=True)

        if len(part) < 2:
            continue

        dev = (
            part["dev_ts_raw"].to_numpy(dtype=float)
            / DEVICE_CLOCK_HZ
        )
        host = (
            part["host_monotonic_ns"].to_numpy(dtype=float)
            / 1e9
        )

        offsets = host - dev
        offset = float(np.median(offsets))

        t = dev + offset - session_start

        # Reject pathological/non-monotonic segment mappings.
        if not np.all(np.diff(t) > 0):
            continue

        rate = 1.0 / float(np.median(np.diff(t)))

        part["time_s"] = t
        part["segment_id"] = segment_id

        frames.append(part)

        metadata.append({
            "stream": stream_name,
            "segment_id": segment_id,
            "first_sample": int(a),
            "last_sample_exclusive": int(b),
            "samples": int(len(part)),
            "start_s": float(t[0]),
            "end_s": float(t[-1]),
            "duration_s": float(t[-1] - t[0]),
            "estimated_rate_hz": rate,
            "device_offset_s": offset,
        })

    if not frames:
        return pd.DataFrame(), metadata

    return pd.concat(frames, ignore_index=True), metadata


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open intervals where mask is true."""

    mask = np.asarray(mask, dtype=bool)

    if len(mask) == 0:
        return []

    edges = np.diff(
        np.concatenate(([False], mask, [False])).astype(int)
    )

    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]

    return list(zip(starts, ends))


def add_timeline(
    timeline: list[dict],
    start: float,
    end: float,
    event_type: str,
    channel: str = "",
    size: float | None = None,
    confidence: float | None = None,
    details: str = "",
):
    if not np.isfinite(start) or not np.isfinite(end):
        return

    if end <= start:
        return

    timeline.append({
        "start_s": float(start),
        "end_s": float(end),
        "type": event_type,
        "channel": channel,
        "size": size,
        "confidence": confidence,
        "details": details,
    })


def bandpass(
    signal: np.ndarray,
    fs: float,
    low: float,
    high: float,
) -> np.ndarray:
    nyquist = fs / 2.0

    if low <= 0 or high >= nyquist or low >= high:
        raise ValueError(
            f"Invalid bandpass {low}-{high} Hz at fs={fs}"
        )

    sos = butter(
        4,
        [low / nyquist, high / nyquist],
        btype="bandpass",
        output="sos",
    )

    return sosfiltfilt(sos, signal)


def calculate_quality(
    df: pd.DataFrame,
    channel: str,
    raw_channel: str,
    fs: float,
    timeline: list[dict],
) -> np.ndarray:
    """
    Returns True for samples considered usable.

    Flags:
      - saturation
      - flat signal
      - large single-sample steps
      - settling/DC slope
      - lead-off
    """

    values = df[channel].to_numpy(dtype=float)
    raw = df[raw_channel].to_numpy(dtype=float)
    t = df["time_s"].to_numpy(dtype=float)

    n = len(values)
    flags = np.zeros(n, dtype=bool)

    # Saturation.
    stuck = np.abs(raw) >= DEFAULTS["eeg_stuck_raw"]

    for a, b in contiguous_runs(stuck):
        flags[a:b] = True
        add_timeline(
            timeline,
            t[a],
            t[min(b - 1, n - 1)],
            "eeg_saturation",
            channel,
            details="Raw ADC at maximum/minimum",
        )

    # Flat signal: effectively unchanged for at least 0.5 seconds.
    diff = np.abs(np.diff(values))
    flat = np.concatenate(([False], diff < 1e-6))

    min_flat = max(
        2, int(DEFAULTS["flat_duration_seconds"] * fs)
    )

    for a, b in contiguous_runs(flat):
        if b - a >= min_flat:
            flags[a:b] = True
            add_timeline(
                timeline,
                t[a],
                t[min(b - 1, n - 1)],
                "eeg_flat",
                channel,
                details="Near-zero sample-to-sample variation",
            )

    # Single-sample step glitches.
    steps = np.abs(np.diff(values))
    glitch = np.concatenate((
        [False],
        steps > DEFAULTS["glitch_threshold_uv"],
    ))

    dilation = max(
        1,
        int(DEFAULTS["glitch_dilation_seconds"] * fs),
    )

    glitch = binary_dilation(
        glitch,
        structure=np.ones(2 * dilation + 1, dtype=bool),
    )

    flags |= glitch

    for a, b in contiguous_runs(glitch):
        add_timeline(
            timeline,
            t[a],
            t[min(b - 1, n - 1)],
            "eeg_step_glitch",
            channel,
            size=float(np.max(steps[max(0, a - 1):b]))
            if len(steps) else None,
            details="Large sample-to-sample voltage step; dilated",
        )

    # Settling / large DC drift.
    settle_samples = max(
        3, int(DEFAULTS["settling_window_seconds"] * fs)
    )

    smooth = median_filter(
        values,
        size=max(3, int(fs * 0.5)),
        mode="nearest",
    )

    # Approximate local slope using a centered difference.
    half = max(1, settle_samples // 2)
    left = np.roll(smooth, half)
    right = np.roll(smooth, -half)

    slope = np.abs(right - left) / (
        2 * half / fs
    )

    settling = slope > DEFAULTS["settling_slope_uv_s"]
    settling[:half] = False
    settling[-half:] = False

    flags |= settling

    for a, b in contiguous_runs(settling):
        add_timeline(
            timeline,
            t[a],
            t[min(b - 1, n - 1)],
            "eeg_settling",
            channel,
            size=float(np.nanmax(slope[a:b])),
            details="Large local DC slope",
        )

    # Lead-off if the device provides it.
    lead_col = "leadoff_ch1" if channel == "ch1_uv" else "leadoff_ch2"

    if lead_col in df.columns:
        lead = df[lead_col].fillna(False).astype(bool).to_numpy()
        flags |= lead

        for a, b in contiguous_runs(lead):
            add_timeline(
                timeline,
                t[a],
                t[min(b - 1, n - 1)],
                "eeg_leadoff",
                channel,
            )

    return ~flags


def extract_blinks(
    df: pd.DataFrame,
    channel: str,
    fs: float,
    usable: np.ndarray,
    timeline: list[dict],
) -> list[dict]:
    """
    Detect candidate blinks from 0.5-8 Hz EEG.

    Detection is per channel. Bilateral pairing is performed later.
    """

    values = df[channel].to_numpy(dtype=float)
    t = df["time_s"].to_numpy(dtype=float)

    output = []

    if len(values) < int(fs * 2):
        return output

    filtered = bandpass(
        values,
        fs,
        DEFAULTS["blink_low_hz"],
        DEFAULTS["blink_high_hz"],
    )

    min_width = DEFAULTS["blink_min_width_seconds"] * fs
    max_width = DEFAULTS["blink_max_width_seconds"] * fs

    # Find both positive and negative peaks.
    for polarity in (1, -1):
        peaks, props = find_peaks(
            polarity * filtered,
            prominence=DEFAULTS["blink_prominence_uv"],
            width=(min_width, max_width),
            distance=max(1, int(0.2 * fs)),
        )

        for i, peak in enumerate(peaks):
            width = float(props["widths"][i] / fs)

            if not usable[peak]:
                continue

            event = {
                "time_s": float(t[peak]),
                "channel": channel,
                "polarity": polarity,
                "prominence_uv": float(props["prominences"][i]),
                "width_s": width,
            }

            output.append(event)

            add_timeline(
                timeline,
                t[peak] - width / 2,
                t[peak] + width / 2,
                "blink_candidate",
                channel,
                size=float(props["prominences"][i]),
                confidence=None,
                details=f"polarity={polarity}, width={width:.3f}s",
            )

    return output


def pair_blinks(
    candidates: list[dict],
    timeline: list[dict],
):
    """Pair same-polarity channel events within the time tolerance."""

    ch1 = [x for x in candidates if x["channel"] == "ch1_uv"]
    ch2 = [x for x in candidates if x["channel"] == "ch2_uv"]

    tolerance = DEFAULTS["blink_pair_tolerance_seconds"]
    used = set()
    pairs = []

    for a in ch1:
        possible = [
            (abs(a["time_s"] - b["time_s"]), j, b)
            for j, b in enumerate(ch2)
            if j not in used
            and a["polarity"] == b["polarity"]
            and abs(a["time_s"] - b["time_s"]) <= tolerance
        ]

        if not possible:
            continue

        _, j, b = min(possible, key=lambda x: x[0])
        used.add(j)

        center = (a["time_s"] + b["time_s"]) / 2

        pairs.append({
            "time_s": center,
            "prominence_uv": (
                a["prominence_uv"] + b["prominence_uv"]
            ) / 2,
            "width_s": max(a["width_s"], b["width_s"]),
        })

        add_timeline(
            timeline,
            center - max(a["width_s"], b["width_s"]) / 2,
            center + max(a["width_s"], b["width_s"]) / 2,
            "bilateral_blink",
            "ch1+ch2",
            size=float(
                (a["prominence_uv"] + b["prominence_uv"]) / 2
            ),
            details="Same-polarity candidates paired across channels",
        )

    return pairs


def detect_acc(
    df: pd.DataFrame,
    timeline: list[dict],
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    t = df["time_s"].to_numpy(dtype=float)

    axes = ["x_raw", "y_raw", "z_raw"]

    for axis in axes:
        if axis not in df.columns:
            continue

        values = df[axis].to_numpy(dtype=float)

        # Estimate rate from device-derived segment time.
        fs = 1.0 / float(np.median(np.diff(t)))

        rolling = max(
            3,
            int(DEFAULTS["acc_rolling_seconds"] * fs),
        )

        baseline = median_filter(
            values,
            size=rolling,
            mode="nearest",
        )

        deviation = values - baseline
        threshold = (
            DEFAULTS["acc_step"]
            * DEFAULTS["acc_threshold_steps"]
        )

        peaks, props = find_peaks(
            np.abs(deviation),
            height=threshold,
            distance=max(1, int(0.25 * fs)),
        )

        for peak in peaks:
            add_timeline(
                timeline,
                t[peak] - 0.1,
                t[peak] + 0.1,
                "acc_axis_movement",
                axis,
                size=float(abs(deviation[peak])),
                details=f"deviation_raw={deviation[peak]:.1f}",
            )

    return df


def eeg_window_features(
    df: pd.DataFrame,
    channel: str,
    usable: np.ndarray,
    start: float,
    end: float,
) -> dict:
    t = df["time_s"].to_numpy(dtype=float)
    values = df[channel].to_numpy(dtype=float)

    selected = (t >= start) & (t < end)

    indices = np.where(selected)[0]

    result = {
        f"{channel}_usable": False,
    }

    if len(indices) < 16:
        return result

    x = values[indices]
    q = usable[indices]

    usable_fraction = float(np.mean(q))

    result[f"{channel}_usable_fraction"] = usable_fraction

    if usable_fraction < 0.95:
        return result

    x = x[q]

    if len(x) < 16:
        return result

    # Estimate sample rate within this segment/window.
    local_t = t[indices][q]
    fs = 1.0 / float(np.median(np.diff(local_t)))

    if fs <= 0:
        return result

    x = x - np.mean(x)

    # Basic time-domain features.
    result.update({
        f"{channel}_usable": True,
        f"{channel}_mean_uv": float(np.mean(values[indices][q])),
        f"{channel}_std_uv": float(np.std(x)),
        f"{channel}_rms_uv": float(np.sqrt(np.mean(x ** 2))),
        f"{channel}_peak_to_peak_uv": float(np.ptp(x)),
    })

    if fs / 2 <= 30:
        return result

    frequencies, psd = welch(
        x,
        fs=fs,
        nperseg=min(len(x), max(32, int(fs * 2))),
    )

    def power(low: float, high: float) -> float:
        mask = (frequencies >= low) & (frequencies < high)

        if np.sum(mask) < 2:
            return float("nan")

        return float(np.trapezoid(psd[mask], frequencies[mask]))

    bands = {
        "delta": (1, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta": (13, 30),
        "low_gamma": (30, min(45, fs / 2 - 1)),
    }

    powers = {
        name: power(*limits)
        for name, limits in bands.items()
    }

    total = power(1, min(45, fs / 2 - 1))

    for name, value in powers.items():
        result[f"{channel}_{name}_power"] = value
        result[f"{channel}_{name}_relative"] = (
            value / total
            if np.isfinite(value) and total > 0
            else float("nan")
        )

    # 1/f baseline: fit log(PSD) versus log(frequency).
    # Alpha residual is measured relative to that fitted baseline.
    fit_mask = (
        (frequencies >= 2)
        & (frequencies <= 30)
        & (psd > 0)
        & ~((frequencies >= 7.5) & (frequencies <= 13.5))
    )

    if np.sum(fit_mask) >= 5:
        log_f = np.log10(frequencies[fit_mask])
        log_p = np.log10(psd[fit_mask])

        slope, intercept = np.polyfit(log_f, log_p, 1)

        alpha_mask = (
            (frequencies >= 8)
            & (frequencies <= 13)
            & (psd > 0)
        )

        if np.any(alpha_mask):
            predicted = (
                intercept + slope * np.log10(frequencies[alpha_mask])
            )

            residual = (
                np.log10(psd[alpha_mask]) - predicted
            )

            result[f"{channel}_one_over_f_slope"] = float(slope)
            result[f"{channel}_alpha_residual_db"] = float(
                10 * np.mean(residual)
            )

    return result


def ppg_window_features(
    df: pd.DataFrame,
    start: float,
    end: float,
) -> dict:
    result = {}

    if df.empty:
        return result

    t = df["time_s"].to_numpy(dtype=float)
    selected = (t >= start) & (t < end)
    part = df.loc[selected]

    if len(part) < 30:
        return result

    local_t = part["time_s"].to_numpy(dtype=float)
    fs = 1.0 / float(np.median(np.diff(local_t)))

    for channel in ("red_raw", "ir_raw"):
        if channel not in part.columns:
            continue

        x = part[channel].to_numpy(dtype=float)
        result[f"ppg_{channel}_mean"] = float(np.mean(x))
        result[f"ppg_{channel}_std"] = float(np.std(x))
        result[f"ppg_{channel}_range"] = float(np.ptp(x))

    if "ir_raw" not in part.columns:
        return result

    x = part["ir_raw"].to_numpy(dtype=float)

    try:
        filtered = bandpass(x, fs, 0.5, min(4.0, fs / 2 - 1))
    except ValueError:
        return result

    peaks, _ = find_peaks(
        filtered,
        distance=max(1, int(fs * 0.35)),
        prominence=max(1.0, np.std(filtered) * 0.3),
    )

    if len(peaks) >= 2:
        peak_times = local_t[peaks]
        intervals = np.diff(peak_times)

        valid = intervals[
            (intervals >= 0.3) & (intervals <= 2.0)
        ]

        if len(valid):
            result["ppg_hr_bpm"] = float(60 / np.median(valid))
            result["ppg_ibi_mean_s"] = float(np.mean(valid))

            if len(valid) >= 2:
                result["ppg_rmssd_ms"] = float(
                    np.sqrt(np.mean(np.diff(valid) ** 2)) * 1000
                )

    return result


def acc_window_features(
    df: pd.DataFrame,
    start: float,
    end: float,
) -> dict:
    result = {}

    if df.empty:
        return result

    t = df["time_s"].to_numpy(dtype=float)
    part = df[(t >= start) & (t < end)]

    axes = ["x_raw", "y_raw", "z_raw"]

    if len(part) < 5 or not all(x in part for x in axes):
        return result

    xyz = part[axes].to_numpy(dtype=float)
    magnitude = np.linalg.norm(xyz, axis=1)

    result["acc_magnitude_mean"] = float(np.mean(magnitude))
    result["acc_magnitude_std"] = float(np.std(magnitude))
    result["acc_magnitude_range"] = float(np.ptp(magnitude))

    for i, axis in enumerate(axes):
        result[f"acc_{axis}_std"] = float(np.std(xyz[:, i]))
        result[f"acc_{axis}_range"] = float(np.ptp(xyz[:, i]))

    return result


def event_timeline(
    events: list[dict],
    session_start: float,
    timeline: list[dict],
):
    for event in events:
        kind = str(event.get("kind", "unknown"))

        host = event.get("host_monotonic_ns")

        if host is None:
            continue

        t = float(host) / 1e9 - session_start

        add_timeline(
            timeline,
            t,
            t + 0.001,
            f"connection_{kind}",
            details=json.dumps(event, ensure_ascii=False),
        )


def add_stream_gaps(
    df: pd.DataFrame,
    stream: str,
    timeline: list[dict],
):
    if len(df) < 2:
        return

    t = df["time_s"].to_numpy(dtype=float)
    gaps = np.where(np.diff(t) > DEFAULTS["host_gap_seconds"])[0]

    for i in gaps:
        add_timeline(
            timeline,
            t[i],
            t[i + 1],
            "stream_gap",
            stream,
            size=float(t[i + 1] - t[i]),
            details="Gap between adjacent device-clock segments",
        )


def make_windows(
    eeg: pd.DataFrame,
    ppg: pd.DataFrame,
    acc: pd.DataFrame,
    quality: dict,
    blinks: list[dict],
    start: float,
    end: float,
    window: float,
    step: float,
) -> pd.DataFrame:
    rows = []

    t = start

    while t + window <= end:
        row = {
            "start_s": t,
            "end_s": t + window,
            "center_s": t + window / 2,
        }

        for channel in ("ch1_uv", "ch2_uv"):
            if channel in quality and not eeg.empty:
                row.update(
                    eeg_window_features(
                        eeg,
                        channel,
                        quality[channel],
                        t,
                        t + window,
                    )
                )

        row.update(
            ppg_window_features(ppg, t, t + window)
        )

        row.update(
            acc_window_features(acc, t, t + window)
        )

        in_window = [
            b for b in blinks
            if t <= b["time_s"] < t + window
        ]

        row["bilateral_blink_count"] = len(in_window)
        row["bilateral_blinks_per_min"] = (
            len(in_window) * 60 / window
        )

        rows.append(row)
        t += step

    return pd.DataFrame(rows)


def summarize(
    windows: pd.DataFrame,
    segments: list[dict],
    timeline: list[dict],
    streams: dict,
) -> dict:
    report = {
        "session": {},
        "streams": {},
        "segments": segments,
        "timeline_event_counts": {},
        "features": {},
        "limitations": [
            "This analyzer extracts signal features, not emotions.",
            "Two frontal EEG channels do not establish meditation depth.",
            "High alpha is not proof of relaxation or eyes-closed state.",
            "PPG-derived HRV is sensitive to motion and signal quality.",
            "No activity labels are inferred from the planned protocol.",
        ],
    }

    all_times = []

    for name, df in streams.items():
        if not df.empty:
            all_times.extend([
                float(df["time_s"].min()),
                float(df["time_s"].max()),
            ])

    if all_times:
        report["session"] = {
            "start_s": min(all_times),
            "end_s": max(all_times),
            "observed_span_s": max(all_times) - min(all_times),
            "observed_span_minutes": (
                max(all_times) - min(all_times)
            ) / 60,
        }

    for name, df in streams.items():
        report["streams"][name] = {
            "samples": int(len(df)),
            "segments": int(
                df["segment_id"].nunique()
            ) if not df.empty else 0,
        }

    for event in timeline:
        kind = event["type"]
        report["timeline_event_counts"][kind] = (
            report["timeline_event_counts"].get(kind, 0) + 1
        )

    if not windows.empty:
        numeric = windows.select_dtypes(include=[np.number])

        report["features"] = {
            col: {
                "n": int(numeric[col].count()),
                "mean": (
                    float(numeric[col].mean())
                    if numeric[col].count() else None
                ),
                "std": (
                    float(numeric[col].std())
                    if numeric[col].count() > 1 else None
                ),
                "median": (
                    float(numeric[col].median())
                    if numeric[col].count() else None
                ),
            }
            for col in numeric.columns
        }

    return report


def make_overview(
    eeg: pd.DataFrame,
    ppg: pd.DataFrame,
    acc: pd.DataFrame,
    windows: pd.DataFrame,
    timeline: list[dict],
    output: Path,
):
    fig, axes = plt.subplots(
        5, 1,
        figsize=(16, 13),
        sharex=True,
    )

    for channel in ("ch1_uv", "ch2_uv"):
        if channel in eeg.columns:
            axes[0].plot(
                eeg["time_s"],
                eeg[channel],
                linewidth=0.35,
                label=channel,
            )

    axes[0].set_ylabel("EEG (uV)")
    axes[0].legend(loc="upper right")

    if not ppg.empty and "ir_raw" in ppg.columns:
        axes[1].plot(
            ppg["time_s"],
            ppg["ir_raw"],
            linewidth=0.4,
        )

    axes[1].set_ylabel("PPG IR")

    if not acc.empty:
        magnitude = np.linalg.norm(
            acc[["x_raw", "y_raw", "z_raw"]].to_numpy(
                dtype=float
            ),
            axis=1,
        )
        axes[2].plot(
            acc["time_s"],
            magnitude,
            linewidth=0.5,
        )

    axes[2].set_ylabel("ACC magnitude")

    if not windows.empty:
        for channel in ("ch1_uv", "ch2_uv"):
            col = f"{channel}_alpha_relative"
            if col in windows.columns:
                axes[3].plot(
                    windows["center_s"],
                    windows[col],
                    label=channel,
                )

        axes[3].legend(loc="upper right")

    axes[3].set_ylabel("Relative alpha")

    if not windows.empty:
        for col in (
            "ppg_hr_bpm",
            "ppg_rmssd_ms",
            "bilateral_blinks_per_min",
        ):
            if col in windows.columns:
                axes[4].plot(
                    windows["center_s"],
                    windows[col],
                    label=col,
                )

        axes[4].legend(loc="upper right")

    axes[4].set_ylabel("PPG / blink features")
    axes[4].set_xlabel("Session time (seconds)")

    for event in timeline:
        if event["type"] in (
            "eeg_saturation",
            "eeg_flat",
            "eeg_step_glitch",
            "eeg_settling",
        ):
            axes[0].axvspan(
                event["start_s"],
                event["end_s"],
                alpha=0.12,
            )

    fig.suptitle("LinkBand session overview")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--window", type=float, default=4.0)
    parser.add_argument("--step", type=float, default=1.0)

    args = parser.parse_args()

    session_dir = args.session
    output = args.output or session_dir / "analysis"

    output.mkdir(parents=True, exist_ok=True)

    print(f"Loading session: {session_dir}")

    events = read_events(session_dir / "events.jsonl")
    session_metadata = load_session(session_dir)

    streams_raw = {
        "eeg": load_stream(session_dir, "eeg"),
        "ppg": load_stream(session_dir, "ppg"),
        "acc": load_stream(session_dir, "acc"),
    }

    session_start = session_start_monotonic(
        events,
        streams_raw,
    )

    streams = {}
    segments = []

    for name, df in streams_raw.items():
        processed, info = segment_stream(
            df,
            name,
            session_start,
        )

        streams[name] = processed
        segments.extend(info)

    eeg = streams["eeg"]
    ppg = streams["ppg"]
    acc = streams["acc"]

    timeline = []

    event_timeline(
        events,
        session_start,
        timeline,
    )

    for name, df in streams.items():
        add_stream_gaps(df, name, timeline)

    quality = {}

    if eeg.empty:
        raise RuntimeError("No usable EEG segments found")

    # Process each segment independently so filters do not cross gaps.
    for channel, raw_channel in (
        ("ch1_uv", "ch1_raw"),
        ("ch2_uv", "ch2_raw"),
    ):
        if channel not in eeg.columns:
            continue

        usable = np.zeros(len(eeg), dtype=bool)

        for segment_id in eeg["segment_id"].unique():
            indices = np.where(
                eeg["segment_id"].to_numpy() == segment_id
            )[0]

            part = eeg.iloc[indices]
            t = part["time_s"].to_numpy(dtype=float)

            fs = 1 / float(np.median(np.diff(t)))

            local_usable = calculate_quality(
                part,
                channel,
                raw_channel,
                fs,
                timeline,
            )

            usable[indices] = local_usable

        quality[channel] = usable

    # Blink detection per segment and per channel.
    blink_candidates = []

    for segment_id in eeg["segment_id"].unique():
        indices = np.where(
            eeg["segment_id"].to_numpy() == segment_id
        )[0]

        part = eeg.iloc[indices]

        if len(part) < 100:
            continue

        fs = 1 / float(
            np.median(
                np.diff(part["time_s"].to_numpy(dtype=float))
            )
        )

        for channel in ("ch1_uv", "ch2_uv"):
            if channel not in quality:
                continue

            candidates = extract_blinks(
                part,
                channel,
                fs,
                quality[channel][indices],
                timeline,
            )

            blink_candidates.extend(candidates)

    bilateral_blinks = pair_blinks(
        blink_candidates,
        timeline,
    )

    # Determine actual observed time range from all streams.
    observed = []

    for df in streams.values():
        if not df.empty:
            observed.extend([
                float(df["time_s"].min()),
                float(df["time_s"].max()),
            ])

    start_s = min(observed)
    end_s = max(observed)

    windows = make_windows(
        eeg,
        ppg,
        acc,
        quality,
        bilateral_blinks,
        start_s,
        end_s,
        args.window,
        args.step,
    )

    # Per-channel usable-time statistics.
    quality_summary = {}

    for channel, usable in quality.items():
        usable_seconds = 0.0

        for segment_id in eeg["segment_id"].unique():
            indices = np.where(
                eeg["segment_id"].to_numpy() == segment_id
            )[0]

            if len(indices) < 2:
                continue

            t = eeg["time_s"].to_numpy(dtype=float)[indices]
            dt = np.diff(t)

            # Attribute each sample interval to its left sample.
            usable_seconds += float(
                np.sum(dt * usable[indices[:-1]])
            )

        quality_summary[channel] = {
            "usable_seconds": usable_seconds,
            "usable_percent_of_observed_span": (
                100 * usable_seconds / (end_s - start_s)
                if end_s > start_s else None
            ),
            "usable_samples": int(np.sum(usable)),
            "total_samples": int(len(usable)),
        }

    if all(x in quality for x in ("ch1_uv", "ch2_uv")):
        both = quality["ch1_uv"] & quality["ch2_uv"]
        quality_summary["both_channels"] = {
            "usable_samples": int(np.sum(both)),
            "total_samples": int(len(both)),
            "usable_percent_of_samples": (
                100 * np.mean(both) if len(both) else None
            ),
        }

    report = summarize(
        windows,
        segments,
        timeline,
        streams,
    )

    report["metadata"] = session_metadata
    report["quality"] = quality_summary
    report["blink_summary"] = {
        "ch1_candidates": sum(
            x["channel"] == "ch1_uv"
            for x in blink_candidates
        ),
        "ch2_candidates": sum(
            x["channel"] == "ch2_uv"
            for x in blink_candidates
        ),
        "bilateral_pairs": len(bilateral_blinks),
    }

    # Sort timeline.
    timeline.sort(
        key=lambda x: (
            x["start_s"],
            x["type"],
        )
    )

    timeline_df = pd.DataFrame(timeline)

    windows.to_csv(
        output / "windows.csv",
        index=False,
    )

    timeline_df.to_csv(
        output / "timeline.csv",
        index=False,
    )

    pd.DataFrame(segments).to_csv(
        output / "segments.csv",
        index=False,
    )

    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )

    # Human-readable report.
    lines = [
        "# LinkBand analysis report",
        "",
        f"- Observed session span: "
        f"{report['session'].get('observed_span_s', 0):.2f} seconds",
        f"- Observed session span: "
        f"{report['session'].get('observed_span_minutes', 0):.2f} minutes",
        f"- EEG samples: {len(eeg)}",
        f"- PPG samples: {len(ppg)}",
        f"- ACC samples: {len(acc)}",
        f"- EEG segments: "
        f"{eeg['segment_id'].nunique() if not eeg.empty else 0}",
        f"- PPG segments: "
        f"{ppg['segment_id'].nunique() if not ppg.empty else 0}",
        f"- ACC segments: "
        f"{acc['segment_id'].nunique() if not acc.empty else 0}",
        "",
        "## EEG usable time",
        "",
    ]

    for channel, values in quality_summary.items():
        lines.append(f"### {channel}")
        for key, value in values.items():
            lines.append(f"- {key}: {value}")

    lines += [
        "",
        "## Blink candidates",
        "",
        f"- Channel 1: {report['blink_summary']['ch1_candidates']}",
        f"- Channel 2: {report['blink_summary']['ch2_candidates']}",
        f"- Bilateral pairs: {report['blink_summary']['bilateral_pairs']}",
        "",
        "## Timeline event counts",
        "",
    ]

    for kind, count in sorted(
        report["timeline_event_counts"].items()
    ):
        lines.append(f"- {kind}: {count}")

    lines += [
        "",
        "## Interpretation limits",
        "",
    ]

    for item in report["limitations"]:
        lines.append(f"- {item}")

    (output / "report.md").write_text(
        "\n".join(lines)
    )

    make_overview(
        eeg,
        ppg,
        acc,
        windows,
        timeline,
        output / "overview.png",
    )

    print("\nAnalysis complete")
    print(f"Output directory: {output}")
    print(f"Observed span: {end_s - start_s:.2f} seconds")
    print(f"EEG samples: {len(eeg)}")
    print(f"PPG samples: {len(ppg)}")
    print(f"ACC samples: {len(acc)}")
    print(f"Bilateral blink candidates: {len(bilateral_blinks)}")
    print(f"Timeline events: {len(timeline)}")
    print(f"Feature windows: {len(windows)}")


if __name__ == "__main__":
    main()
