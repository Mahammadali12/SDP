#!/usr/bin/env python3
"""Link Band session analyzer — packet-clock-aware, quality-first.

Analyzes EEG, PPG and accelerometer streams recorded by Link Band.
Outputs timeline.csv, windows.csv, report.json, report.md and overview.png.

The analyzer deliberately reports signal candidates and heuristic eye-state
estimates; it does not claim that these are clinically validated measurements.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
from scipy.signal import butter, sosfiltfilt, welch, find_peaks, peak_widths
from scipy.integrate import trapezoid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CLOCK_HZ = 32768.0
CHANNELS = ("ch1", "ch2")
NOMINAL_RATES = {"eeg": 250.0, "ppg": 50.0, "acc": 30.0}

DEFAULTS = {
    "max_host_gap_s": 3.0,
    "window_s": 4.0,
    "step_s": 1.0,
    "saturation_raw": 8388607,
    "glitch_mv": 8.0,
    "glitch_dilate_s": 0.3,
    "flat_window_s": 0.5,
    "flat_std_uv": 0.02,
    "settling_window_s": 2.0,
    "settling_slope_uv_s": 4500.0,
    "blink_low_hz": 0.5,
    "blink_high_hz": 8.0,
    "blink_prominence_uv": 80.0,
    "blink_min_width_s": 0.04,
    "blink_max_width_s": 0.60,
    "blink_pair_tolerance_s": 0.12,
    "acc_step_raw": 256.0,
    "acc_deviation_steps": 3.0,
    "acc_giant_steps": 16.0,
    "muscle_low_hz": 30.0,
    "muscle_high_hz": 90.0,
    "muscle_min_duration_s": 1.0,
    "muscle_mad_multiplier": 4.0,
    "alpha_low_hz": 8.0,
    "alpha_high_hz": 13.0,
    "eye_closed_excess_db": 3.0,
    "eye_open_excess_db": 1.5,
    "eye_relative_alpha_threshold": 0.20,
}


def json_safe(value: Any) -> Any:
    """Recursively convert NumPy values and non-finite numbers to JSON values."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, stop) runs of True values."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), stops.tolist()))


def load_session(root: Path):
    required = ["eeg.csv", "ppg.csv", "acc.csv", "session.json", "events.jsonl"]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing session files in {root}: {missing}")

    meta = json.loads((root / "session.json").read_text(encoding="utf-8"))
    streams = {
        name: pd.read_csv(root / f"{name}.csv")
        for name in ("eeg", "ppg", "acc")
    }

    events = []
    for line_number, line in enumerate(
        (root / "events.jsonl").read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            warnings.warn(
                f"Ignoring invalid events.jsonl line {line_number}: {line!r}"
            )

    return meta, streams, events


def reconstruct_clock(
    df: pd.DataFrame,
    stream: str,
    start_ns: int,
    max_host_gap_s: float,
):
    """Reconstruct sample times from packet timestamps and in-packet positions.

    Packet timestamps are assumed to identify the first sample in each packet.
    Packet acquisition order is preserved when detecting resets. The resulting
    DataFrame is then sorted chronologically within each reconstructed segment.
    """
    if stream not in NOMINAL_RATES:
        raise ValueError(f"Unknown stream {stream!r}")
    if df.empty:
        raise ValueError(f"{stream}: CSV contains no samples")

    d = df.copy().reset_index(drop=True)
    required = ["packet_index", "pos_in_packet", "dev_ts_raw", "host_monotonic_ns"]
    missing = [col for col in required if col not in d.columns]
    if missing:
        raise ValueError(f"{stream}.csv is missing columns: {missing}")

    for col in required:
        d[col] = pd.to_numeric(d[col], errors="raise")
    if d[required].isna().any().any():
        raise ValueError(f"{stream}: packet clock columns contain missing values")

    # Consecutive equal packet_index rows form one packet. A reset/reused index
    # later in acquisition order therefore cannot merge separate packet runs.
    packet_run = d["packet_index"].ne(d["packet_index"].shift()).cumsum()
    packets = []

    for run_id, group in d.groupby(packet_run, sort=False):
        group = group.sort_values("pos_in_packet", kind="stable")
        positions = group["pos_in_packet"].to_numpy(dtype=float)
        if not np.isfinite(positions).all():
            raise ValueError(f"{stream}: non-finite pos_in_packet")
        if np.any(positions < 0) or not np.allclose(positions, np.round(positions)):
            raise ValueError(f"{stream}: pos_in_packet must contain non-negative integers")
        if len(np.unique(positions)) != len(positions):
            raise ValueError(f"{stream}: duplicate pos_in_packet in packet run {run_id}")

        packets.append({
            "run": int(run_id),
            "rows": group.index.to_numpy(dtype=np.int64),
            "dev": float(group["dev_ts_raw"].iloc[0]) / CLOCK_HZ,
            "host": float(group["host_monotonic_ns"].iloc[0]) / 1e9,
            "positions": positions,
            "n": int(len(group)),
        })

    if not packets:
        raise ValueError(f"{stream}: no packet runs found")

    dev = np.asarray([p["dev"] for p in packets], dtype=float)
    host = np.asarray([p["host"] for p in packets], dtype=float)
    counts = np.asarray([p["n"] for p in packets], dtype=np.int64)

    # Boundaries are deliberately kept as ordinary Python ints. This prevents
    # non-integral NumPy scalar values ever reaching slice expressions.
    hard_cuts: list[int] = []
    for i in range(1, len(packets)):
        if (
            dev[i] <= dev[i - 1]
            or host[i] <= host[i - 1]
            or host[i] - host[i - 1] > max_host_gap_s
        ):
            hard_cuts.append(int(i))

    hard_bounds = [0, *hard_cuts, len(packets)]
    sample_times = np.full(len(d), np.nan, dtype=float)
    segment_ids = np.full(len(d), -1, dtype=np.int64)
    segments = []
    gaps = []
    segment_id = 0

    for hard_left, hard_right in zip(hard_bounds[:-1], hard_bounds[1:]):
        ha, hb = int(hard_left), int(hard_right)
        if ha >= hb:
            continue

        local_dev = dev[ha:hb]
        local_counts = counts[ha:hb]

        # Estimate a sample period using adjacent packet starts divided by the
        # preceding packet's sample count. Median is robust to isolated loss.
        if len(local_dev) > 1:
            deltas = np.diff(local_dev)
            expected = local_counts[:-1].astype(float)
            periods = deltas / expected
            periods = periods[np.isfinite(periods) & (periods > 0)]
        else:
            periods = np.asarray([], dtype=float)

        sample_period = (
            float(np.median(periods)) if periods.size
            else 1.0 / NOMINAL_RATES[stream]
        )
        if not np.isfinite(sample_period) or sample_period <= 0:
            sample_period = 1.0 / NOMINAL_RATES[stream]

        # A missing packet interval starts a new segment. Never spread missing
        # time over samples in the next packet.
        cuts: list[int] = []
        for j in range(1, len(local_dev)):
            expected_gap = sample_period * float(local_counts[j - 1])
            actual_gap = float(local_dev[j] - local_dev[j - 1])
            if actual_gap > max(expected_gap * 1.5, expected_gap + sample_period):
                cuts.append(int(ha + j))

        bounds = [ha, *cuts, hb]
        for left, right in zip(bounds[:-1], bounds[1:]):
            a, b = int(left), int(right)
            if a >= b:
                continue

            packet_group = packets[a:b]
            offset = float(np.median(host[a:b] - dev[a:b]))
            row_indices = []

            for packet in packet_group:
                idx = packet["rows"]
                pos = packet["positions"]
                sample_device_time = packet["dev"] + pos * sample_period
                session_time = sample_device_time + offset - float(start_ns) / 1e9
                sample_times[idx] = session_time
                segment_ids[idx] = segment_id
                row_indices.extend(idx.tolist())

            row_indices = np.asarray(row_indices, dtype=np.int64)
            valid_segment_times = sample_times[row_indices]
            seg_start = float(np.min(valid_segment_times))
            seg_end = float(np.max(valid_segment_times))

            segments.append({
                "stream": stream,
                "segment": int(segment_id),
                "start_s": seg_start,
                "end_s": seg_end,
                "duration_s": max(0.0, seg_end - seg_start),
                "sample_count": int(len(row_indices)),
                "packet_count": int(b - a),
                "sample_rate_hz": float(1.0 / sample_period),
                "sample_period_s": float(sample_period),
                "clock_offset_s": offset,
            })
            segment_id += 1

    d["session_s"] = sample_times
    d["segment_id"] = segment_ids

    # Keep explicit inter-segment intervals. Negative/overlapping intervals are
    # not reported as gaps; the segment metadata still exposes their times.
    for left, right in zip(segments[:-1], segments[1:]):
        gap_start = float(left["end_s"])
        gap_end = float(right["start_s"])
        if gap_end > gap_start:
            gaps.append({
                "stream": stream,
                "start_s": gap_start,
                "end_s": gap_end,
                "duration_s": gap_end - gap_start,
                "type": "stream_gap",
                "channel": "",
                "size": np.nan,
                "confidence": 1.0,
            })

    # All downstream detectors assume chronological rows within a segment.
    # Invalid rows (segment_id=-1) are retained at the end and excluded by the
    # detectors rather than silently discarded.
    d = d.sort_values(
        ["segment_id", "session_s"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)

    return d, segments, gaps


def measured_rate(df: pd.DataFrame) -> float:
    if df.empty or "segment_id" not in df or "session_s" not in df:
        return np.nan

    periods = []
    for sid in df["segment_id"].unique():
        if int(sid) < 0:
            continue
        t = df.loc[df.segment_id == sid, "session_s"].to_numpy(dtype=float)
        t = np.sort(t[np.isfinite(t)])
        dt = np.diff(t)
        dt = dt[np.isfinite(dt) & (dt > 0)]
        if dt.size:
            periods.extend(dt.tolist())

    if not periods:
        return np.nan
    return float(1.0 / np.median(np.asarray(periods, dtype=float)))


def bandpower(freq, psd, low: float, high: float) -> float:
    mask = (freq >= low) & (freq < high)
    if np.count_nonzero(mask) < 2:
        return np.nan
    return float(trapezoid(psd[mask], freq[mask]))


def quality_layer(eeg: pd.DataFrame, cfg: dict, fs: float):
    t = eeg.session_s.to_numpy(dtype=float)
    segids = eeg.segment_id.to_numpy(dtype=int)
    clock_invalid = (segids < 0) | ~np.isfinite(t)

    flags = {}
    events = []

    for ch in CHANNELS:
        raw_col = f"{ch}_raw"
        uv_col = f"{ch}_uv"
        if raw_col not in eeg or uv_col not in eeg:
            raise ValueError(f"eeg.csv requires {raw_col} and {uv_col}")

        raw = pd.to_numeric(eeg[raw_col], errors="coerce").to_numpy(dtype=float)
        uv = pd.to_numeric(eeg[uv_col], errors="coerce").to_numpy(dtype=float)

        saturation_raw = float(cfg["saturation_raw"])
        saturation = (
            (raw == saturation_raw)
            | (raw == -saturation_raw)
            | (raw == -(saturation_raw + 1))
        )

        flat = np.zeros(len(t), dtype=bool)
        glitch = np.zeros(len(t), dtype=bool)
        settling = np.zeros(len(t), dtype=bool)

        flat_n = max(3, int(round(cfg["flat_window_s"] * fs)))
        dilation_n = max(1, int(round(cfg["glitch_dilate_s"] * fs)))
        settling_n = max(3, int(round(cfg["settling_window_s"] * fs)))
        half = max(2, settling_n // 2)

        for sid in np.unique(segids):
            if sid < 0:
                continue
            ix = np.flatnonzero(segids == sid)
            if ix.size == 0:
                continue
            x = uv[ix]

            # Flatline detection is local to the segment. Non-finite samples
            # are independently flagged below and excluded from this statistic.
            if len(ix) >= flat_n:
                finite_x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
                cs = np.r_[0.0, np.cumsum(finite_x)]
                cs2 = np.r_[0.0, np.cumsum(finite_x * finite_x)]
                sums = cs[flat_n:] - cs[:-flat_n]
                sums2 = cs2[flat_n:] - cs2[:-flat_n]
                variance = np.maximum(0.0, sums2 / flat_n - (sums / flat_n) ** 2)
                sd = np.sqrt(variance)
                finite_count = np.convolve(
                    np.isfinite(x).astype(np.int32),
                    np.ones(flat_n, dtype=np.int32),
                    mode="valid",
                )
                flat_starts = np.flatnonzero(
                    (sd < float(cfg["flat_std_uv"])) & (finite_count == flat_n)
                )
                for k in flat_starts:
                    flat[ix[k:k + flat_n]] = True

            local_glitch = np.zeros(len(ix), dtype=bool)
            if len(ix) > 1:
                diffs = np.abs(np.diff(x))
                local_glitch[1:] = diffs > float(cfg["glitch_mv"]) * 1000.0
            local_glitch = binary_dilation(
                local_glitch,
                structure=np.ones(2 * dilation_n + 1, dtype=bool),
            )
            glitch[ix] = local_glitch

            # Compare medians of two halves to flag large early settling/drift.
            for i in range(settling_n, len(ix) + 1):
                left_slice = x[i - settling_n:i - half]
                right_slice = x[i - half:i]
                left = np.nanmedian(left_slice) if np.isfinite(left_slice).any() else np.nan
                right = np.nanmedian(right_slice) if np.isfinite(right_slice).any() else np.nan
                elapsed = max((settling_n - half) / fs, 1e-6)
                slope = (right - left) / elapsed
                if np.isfinite(slope) and abs(slope) > float(cfg["settling_slope_uv_s"]):
                    settling[ix[i - settling_n:i]] = True

        leadoff_col = f"leadoff_{ch}"
        if leadoff_col in eeg.columns:
            leadoff = eeg[leadoff_col].fillna(False).astype(bool).to_numpy()
        else:
            leadoff = np.zeros(len(eeg), dtype=bool)

        combined = (
            saturation | flat | glitch | settling | leadoff
            | ~np.isfinite(uv) | clock_invalid
        )

        flags[ch] = {
            "saturation": saturation,
            "flat": flat,
            "glitch": glitch,
            "settling": settling,
            "leadoff": leadoff,
            "clock_invalid": clock_invalid.copy(),
            "combined": combined,
        }

        # Emit events independently for each segment so runs cannot merge over
        # reconnects, packet loss or timestamp resets.
        for name, mask in (
            ("saturation", saturation),
            ("flat", flat),
            ("step_glitch", glitch),
            ("settling", settling),
            ("leadoff", leadoff),
        ):
            for sid in np.unique(segids):
                if sid < 0:
                    continue
                ix = np.flatnonzero(segids == sid)
                for a, b in contiguous_runs(mask[ix]):
                    run_indices = ix[a:b]
                    run_values = uv[run_indices]
                    events.append({
                        "start_s": float(t[run_indices[0]]),
                        "end_s": float(t[run_indices[-1]]),
                        "type": name,
                        "channel": ch,
                        "segment": int(sid),
                        "size": (
                            float(np.nanmax(np.abs(run_values)))
                            if np.isfinite(run_values).any() else np.nan
                        ),
                        "confidence": 1.0,
                        "samples": int(len(run_indices)),
                    })

    return flags, events


def blink_detector(eeg: pd.DataFrame, flags: dict, fs: float, cfg: dict):
    if not np.isfinite(fs) or fs <= 2 * float(cfg["blink_high_hz"]):
        warnings.warn("Skipping blink detection: EEG rate is too low for configured band")
        return []

    t = eeg.session_s.to_numpy(dtype=float)
    segids = eeg.segment_id.to_numpy(dtype=int)
    peaks = {ch: [] for ch in CHANNELS}

    sos = butter(
        3,
        [float(cfg["blink_low_hz"]), float(cfg["blink_high_hz"])],
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    for ch in CHANNELS:
        signal = pd.to_numeric(eeg[f"{ch}_uv"], errors="coerce").to_numpy(dtype=float)
        bad = flags[ch]["combined"]

        for sid in np.unique(segids):
            if sid < 0:
                continue
            ix = np.flatnonzero(segids == sid)
            if len(ix) < int(fs):
                continue

            for a, b in contiguous_runs(~bad[ix]):
                local_indices = ix[a:b]
                if len(local_indices) < max(3, int(fs)):
                    continue
                signal_run = signal[local_indices]
                if not np.isfinite(signal_run).all():
                    continue
                try:
                    filtered = sosfiltfilt(sos, signal_run)
                except ValueError:
                    continue

                for polarity in (1, -1):
                    polarity_signal = polarity * filtered
                    locs, props = find_peaks(
                        polarity_signal,
                        distance=max(1, int(fs * 0.02)),
                        prominence=float(cfg["blink_prominence_uv"]),
                    )
                    if not len(locs):
                        continue

                    widths = peak_widths(
                        polarity_signal, locs, rel_height=0.5
                    )[0] / fs

                    for j, peak in enumerate(locs):
                        width = float(widths[j])
                        if float(cfg["blink_min_width_s"]) <= width <= float(cfg["blink_max_width_s"]):
                            peaks[ch].append({
                                "t": float(t[local_indices[peak]]),
                                "polarity": int(polarity),
                                "prominence": float(props["prominences"][j]),
                                "width": width,
                                "segment": int(sid),
                            })

    events = []
    used_ch2 = set()
    tolerance = float(cfg["blink_pair_tolerance_s"])

    for p in sorted(peaks["ch1"], key=lambda item: item["t"]):
        candidates = [
            (abs(q["t"] - p["t"]), j, q)
            for j, q in enumerate(peaks["ch2"])
            if j not in used_ch2
            and q["segment"] == p["segment"]
            and q["polarity"] == p["polarity"]
            and abs(q["t"] - p["t"]) <= tolerance
        ]
        if not candidates:
            continue

        _, j, q = min(candidates, key=lambda item: item[0])
        used_ch2.add(j)
        events.append({
            "start_s": min(p["t"], q["t"]),
            "end_s": max(p["t"], q["t"]),
            "type": "blink",
            "channel": "ch1+ch2",
            "segment": int(p["segment"]),
            "size": (p["prominence"] + q["prominence"]) / 2.0,
            "confidence": min(
                1.0,
                min(p["prominence"], q["prominence"])
                / max(float(cfg["blink_prominence_uv"]) * 3.0, 1e-12),
            ),
            "width_s": (p["width"] + q["width"]) / 2.0,
        })

    return events


def acc_detector(acc: pd.DataFrame, cfg: dict):
    if acc.empty:
        return [], np.nan

    required = {"x_raw", "y_raw", "z_raw"}
    if not required.issubset(acc.columns):
        raise ValueError(f"acc.csv is missing columns: {sorted(required - set(acc.columns))}")

    rate = measured_rate(acc)
    if not np.isfinite(rate):
        return [], np.nan

    t = acc.session_s.to_numpy(dtype=float)
    segids = acc.segment_id.to_numpy(dtype=int)
    window = max(3, int(round(2 * rate)))
    threshold = float(cfg["acc_step_raw"]) * float(cfg["acc_deviation_steps"])
    events = []

    for axis in ("x_raw", "y_raw", "z_raw"):
        values = pd.to_numeric(acc[axis], errors="coerce").to_numpy(dtype=float)
        deviation = np.full(len(values), np.nan, dtype=float)

        for sid in np.unique(segids):
            if sid < 0:
                continue
            ix = np.flatnonzero(segids == sid)
            if len(ix) < 3:
                continue
            local_values = values[ix]
            med = pd.Series(local_values).rolling(
                window,
                center=True,
                min_periods=max(2, window // 3),
            ).median().to_numpy(dtype=float)
            deviation[ix] = local_values - med

        # Segment-local run detection and gap bridging.
        for sid in np.unique(segids):
            if sid < 0:
                continue
            ix = np.flatnonzero(segids == sid)
            local = np.abs(deviation[ix]) >= threshold
            runs = contiguous_runs(local)
            bridge = max(1, int(round(0.16 * rate)))
            for (_, previous_stop), (next_start, _) in zip(runs[:-1], runs[1:]):
                if next_start - previous_stop <= bridge:
                    local[previous_stop:next_start] = True

            for a, b in contiguous_runs(local):
                run_indices = ix[a:b]
                local_deviation = deviation[run_indices]
                finite = np.isfinite(local_deviation)
                if not finite.any():
                    continue
                peak_offset = int(np.nanargmax(np.abs(local_deviation)))
                peak_idx = int(run_indices[peak_offset])
                size = float(abs(deviation[peak_idx]))
                giant = size >= float(cfg["acc_step_raw"]) * float(cfg["acc_giant_steps"])
                events.append({
                    "start_s": float(t[run_indices[0]]),
                    "end_s": float(t[run_indices[-1]]),
                    "type": "acc_movement_giant" if giant else "acc_movement",
                    "channel": axis[0],
                    "axis": axis,
                    "segment": int(sid),
                    "size": size,
                    "peak_s": float(t[peak_idx]),
                    "confidence": min(1.0, size / max(threshold, 1.0) / 8.0),
                })

    return events, rate


def muscle_detector(eeg: pd.DataFrame, flags: dict, fs: float, cfg: dict):
    events = []
    thresholds = {}
    if not np.isfinite(fs) or fs <= float(cfg["muscle_high_hz"]) * 2:
        return events, {ch: None for ch in CHANNELS}

    window_n = max(8, int(round(fs)))
    step_n = max(1, int(round(fs * 0.25)))
    segids = eeg.segment_id.to_numpy(dtype=int)
    t = eeg.session_s.to_numpy(dtype=float)

    for ch in CHANNELS:
        x = pd.to_numeric(eeg[f"{ch}_uv"], errors="coerce").to_numpy(dtype=float)
        bad = flags[ch]["combined"]
        features = []

        for sid in np.unique(segids):
            if sid < 0:
                continue
            ix = np.flatnonzero(segids == sid)
            for offset in range(0, len(ix) - window_n + 1, step_n):
                indices = ix[offset:offset + window_n]
                a, b = int(indices[0]), int(indices[-1] + 1)
                window = x[a:b]
                if bad[a:b].any() or len(window) != window_n or not np.isfinite(window).all():
                    continue

                freq, psd = welch(
                    window - np.mean(window),
                    fs=fs,
                    nperseg=min(512, len(window)),
                )
                power = bandpower(
                    freq, psd,
                    float(cfg["muscle_low_hz"]),
                    float(cfg["muscle_high_hz"]),
                )
                if np.isfinite(power):
                    features.append((a, b, float(power), int(sid)))

        values = np.asarray([item[2] for item in features], dtype=float)
        if len(values) < 5:
            thresholds[ch] = None
            continue

        median = float(np.median(values))
        mad = float(1.4826 * np.median(np.abs(values - median)))
        threshold = median + float(cfg["muscle_mad_multiplier"]) * max(mad, 1e-12)

        active = np.zeros(len(x), dtype=bool)
        for a, b, value, _sid in features:
            if value > threshold:
                active[a:b] = True

        for sid in np.unique(segids):
            if sid < 0:
                continue
            ix = np.flatnonzero(segids == sid)
            for a, b in contiguous_runs(active[ix]):
                run_indices = ix[a:b]
                start_idx = int(run_indices[0])
                end_idx = int(run_indices[-1])
                duration = float(t[end_idx] - t[start_idx] + 1.0 / fs)
                if duration < float(cfg["muscle_min_duration_s"]):
                    continue

                # Magnitude is the maximum feature value overlapping this event,
                # not the maximum over the whole session.
                event_values = [
                    value for fa, fb, value, feature_sid in features
                    if feature_sid == sid and fa <= end_idx and fb > start_idx
                ]
                if not event_values:
                    continue

                events.append({
                    "start_s": float(t[start_idx]),
                    "end_s": float(t[end_idx]),
                    "type": "muscle_burst",
                    "channel": ch,
                    "segment": int(sid),
                    "size": float(max(event_values)),
                    "confidence": 0.8,
                    "threshold_uv2": float(threshold),
                })

        thresholds[ch] = {
            "baseline_median_uv2": median,
            "baseline_mad_uv2": mad,
            "threshold_uv2": float(threshold),
            "windows": int(len(values)),
        }

    return events, thresholds


def eye_windows(eeg: pd.DataFrame, flags: dict, blinks: list, fs: float, cfg: dict):
    n = max(2, int(round(float(cfg["window_s"]) * fs)))
    step = max(1, int(round(float(cfg["step_s"]) * fs)))
    t = eeg.session_s.to_numpy(dtype=float)
    segids = eeg.segment_id.to_numpy(dtype=int)
    blink_times = np.asarray([event["start_s"] for event in blinks], dtype=float)
    signals = {
        ch: pd.to_numeric(eeg[f"{ch}_uv"], errors="coerce").to_numpy(dtype=float)
        for ch in CHANNELS
    }
    rows = []

    for sid in np.unique(segids):
        if sid < 0:
            continue
        ix = np.flatnonzero(segids == sid)
        for offset in range(0, len(ix) - n + 1, step):
            indices = ix[offset:offset + n]
            a, b = int(indices[0]), int(indices[-1] + 1)
            start = float(t[a])
            end = float(t[b - 1])
            center = (start + end) / 2.0
            row = {
                "segment": int(sid),
                "start_s": start,
                "end_s": end,
                "center_s": center,
            }

            for ch in CHANNELS:
                signal = signals[ch][a:b]
                bad = flags[ch]["combined"][a:b]
                usable = (
                    len(signal) == n
                    and not bad.any()
                    and np.isfinite(signal).all()
                )
                row[f"{ch}_usable"] = bool(usable)

                if not usable:
                    row[f"{ch}_state"] = "unknown"
                    row[f"{ch}_alpha_power_uv2"] = np.nan
                    row[f"{ch}_relative_alpha"] = np.nan
                    row[f"{ch}_alpha_excess_db"] = np.nan
                    row[f"{ch}_blink_rate_per_min"] = np.nan
                    row[f"{ch}_evidence"] = "quality flagged"
                    continue

                freq, psd = welch(
                    signal - np.mean(signal),
                    fs=fs,
                    nperseg=min(512, len(signal)),
                    noverlap=min(256, len(signal) // 2),
                )
                alpha = bandpower(
                    freq, psd,
                    float(cfg["alpha_low_hz"]),
                    float(cfg["alpha_high_hz"]),
                )
                total = bandpower(freq, psd, 1.0, 40.0)
                relative = alpha / total if np.isfinite(alpha) and total > 0 else np.nan

                fit_mask = (
                    (((freq >= 2) & (freq <= 7)) | ((freq >= 14) & (freq <= 30)))
                    & (psd > 0)
                )
                excess = np.nan
                if np.count_nonzero(fit_mask) >= 5:
                    slope, intercept = np.polyfit(
                        np.log10(freq[fit_mask]),
                        10.0 * np.log10(psd[fit_mask]),
                        1,
                    )
                    alpha_mask = (
                        (freq >= float(cfg["alpha_low_hz"]))
                        & (freq < float(cfg["alpha_high_hz"]))
                        & (psd > 0)
                    )
                    if alpha_mask.any():
                        excess = float(np.mean(
                            10.0 * np.log10(psd[alpha_mask])
                            - (intercept + slope * np.log10(freq[alpha_mask]))
                        ))

                blink_rate = float(
                    np.sum((blink_times >= start) & (blink_times <= end))
                    / max(end - start, 1e-6) * 60.0
                )

                if (
                    np.isfinite(excess)
                    and np.isfinite(relative)
                    and excess >= float(cfg["eye_closed_excess_db"])
                    and relative >= float(cfg["eye_relative_alpha_threshold"])
                ):
                    state = "closed"
                elif (
                    np.isfinite(excess)
                    and np.isfinite(relative)
                    and excess <= float(cfg["eye_open_excess_db"])
                    and relative < float(cfg["eye_relative_alpha_threshold"])
                ):
                    state = "open"
                else:
                    state = "unknown"

                row.update({
                    f"{ch}_state": state,
                    f"{ch}_alpha_power_uv2": alpha,
                    f"{ch}_relative_alpha": relative,
                    f"{ch}_alpha_excess_db": excess,
                    f"{ch}_blink_rate_per_min": blink_rate,
                    f"{ch}_evidence": (
                        f"alpha_excess={excess:.2f}dB; "
                        f"relative_alpha={relative:.3f}; "
                        f"blink_rate={blink_rate:.1f}/min"
                    ),
                })

            states = [row[f"{ch}_state"] for ch in CHANNELS]
            row["state"] = (
                states[0]
                if states[0] == states[1] and states[0] != "unknown"
                else "unknown"
            )
            rows.append(row)

    return pd.DataFrame(rows)


def usable_time(eeg: pd.DataFrame, flags: dict, fs: float):
    t = eeg.session_s.to_numpy(dtype=float)
    segids = eeg.segment_id.to_numpy(dtype=int)
    dt = np.zeros(len(t), dtype=float)
    valid_clock = (segids >= 0) & np.isfinite(t)

    for sid in np.unique(segids[valid_clock]):
        ix = np.flatnonzero(segids == sid)
        ix = ix[np.argsort(t[ix], kind="stable")]
        if len(ix) == 1:
            dt[ix[0]] = 1.0 / fs
            continue
        if len(ix) < 2:
            continue
        local = np.diff(t[ix])
        dt[ix[:-1]] = np.clip(local, 0.0, 1.05 / fs)
        dt[ix[-1]] = 1.0 / fs

    valid_times = t[valid_clock]
    observed_span = (
        float(np.max(valid_times) - np.min(valid_times) + 1.0 / fs)
        if valid_times.size else 0.0
    )
    result = {}

    for ch in CHANNELS:
        good = ~flags[ch]["combined"] & valid_clock
        seconds = float(np.sum(dt[good]))
        result[ch] = {
            "usable_seconds": seconds,
            "total_seconds": observed_span,
            "usable_percent": min(100.0, 100.0 * seconds / observed_span)
            if observed_span > 0 else 0.0,
            "usable_samples": int(good.sum()),
            "total_samples": int(len(good)),
        }

    both = (
        ~flags["ch1"]["combined"]
        & ~flags["ch2"]["combined"]
        & valid_clock
    )
    seconds = float(np.sum(dt[both]))
    result["both"] = {
        "usable_seconds": seconds,
        "total_seconds": observed_span,
        "usable_percent": min(100.0, 100.0 * seconds / observed_span)
        if observed_span > 0 else 0.0,
        "usable_samples": int(both.sum()),
        "total_samples": int(len(both)),
    }

    return result, observed_span


def validate_labels(windows: pd.DataFrame, labels_path: Path | None):
    if labels_path is None:
        return windows.copy(), {
            "available": False,
            "reason": "No labels file supplied",
        }

    labels = pd.read_csv(labels_path)
    required = {"start_s", "end_s", "label", "kind"}
    if not required.issubset(labels.columns):
        raise ValueError("labels.csv requires start_s,end_s,label,kind")

    state_labels = labels[
        labels.kind.astype(str).str.lower().isin(["state", "eye_state", "eyes", "class"])
    ].copy()
    state_labels["start_s"] = pd.to_numeric(state_labels["start_s"], errors="coerce")
    state_labels["end_s"] = pd.to_numeric(state_labels["end_s"], errors="coerce")
    state_labels = state_labels.dropna(subset=["start_s", "end_s", "label"])

    true = []
    for row in windows.itertuples():
        matches = state_labels[
            (state_labels.start_s <= row.center_s)
            & (state_labels.end_s >= row.center_s)
        ]
        true.append(str(matches.iloc[-1].label).strip().lower() if len(matches) else None)

    result_windows = windows.copy()
    result_windows["true_label"] = true
    valid = result_windows[result_windows.true_label.notna()].copy()

    if valid.empty:
        return result_windows, {
            "available": True,
            "n_labeled_windows": 0,
            "accuracy": None,
            "majority_baseline_accuracy": None,
            "confusion_matrix": {},
        }

    y = valid.true_label.to_numpy(dtype=str)
    pred = valid.state.astype(str).str.lower().to_numpy()
    accuracy = float(np.mean(y == pred))
    majority = float(pd.Series(y).value_counts().max() / len(y))
    classes = sorted(set(y) | set(pred))
    matrix = {
        actual: {
            predicted: int(np.sum((y == actual) & (pred == predicted)))
            for predicted in classes
        }
        for actual in classes
    }

    return result_windows, {
        "available": True,
        "n_labeled_windows": int(len(valid)),
        "accuracy": accuracy,
        "majority_baseline_accuracy": majority,
        "confusion_matrix": matrix,
    }


def make_plot(eeg, flags, windows, acc, timeline, output: Path):
    fig, axes = plt.subplots(
        4, 1, figsize=(15, 11), sharex=True, constrained_layout=True
    )
    t = eeg.session_s.to_numpy(dtype=float)
    segids = eeg.segment_id.to_numpy(dtype=int)

    # Plot one line per segment. A reconnect or packet gap must not be drawn as
    # an uninterrupted signal between the last and first samples.
    for ch, ax in zip(CHANNELS, axes[:2]):
        signal = pd.to_numeric(eeg[f"{ch}_uv"], errors="coerce").to_numpy(dtype=float)
        for sid in np.unique(segids):
            if sid < 0:
                continue
            ix = np.flatnonzero(segids == sid)
            ax.plot(t[ix], signal[ix], linewidth=0.4)
            bad_ix = ix[flags[ch]["combined"][ix]]
            if len(bad_ix):
                ax.scatter(t[bad_ix], signal[bad_ix], s=1, alpha=0.25)
        ax.set_ylabel(f"{ch} (uV)")
        ax.grid(alpha=0.2)

    if len(windows):
        axes[2].plot(
            windows.center_s,
            windows.ch1_alpha_excess_db,
            label="CH1 alpha excess",
        )
        axes[2].plot(
            windows.center_s,
            windows.ch2_alpha_excess_db,
            label="CH2 alpha excess",
        )
        axes[2].legend()

    if not acc.empty:
        acc_t = acc.session_s.to_numpy(dtype=float)
        acc_seg = acc.segment_id.to_numpy(dtype=int)
        for sid in np.unique(acc_seg):
            if sid < 0:
                continue
            ix = np.flatnonzero(acc_seg == sid)
            for axis, label in (("x_raw", "X"), ("y_raw", "Y"), ("z_raw", "Z")):
                axes[3].plot(
                    acc_t[ix],
                    pd.to_numeric(acc[axis], errors="coerce").to_numpy(dtype=float)[ix],
                    label=label if sid == np.unique(acc_seg[acc_seg >= 0])[0] else None,
                    linewidth=0.5,
                )
        axes[3].legend()

    axes[2].set_ylabel("Alpha excess (dB)")
    axes[3].set_ylabel("ACC raw")
    axes[3].set_xlabel("Session time (s)")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle("Link Band session overview")
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Link Band packet-clock-aware session analyzer"
    )
    parser.add_argument("session_dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()

    cfg = DEFAULTS.copy()
    if args.config:
        config_values = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(config_values, dict):
            raise ValueError("Configuration JSON must contain an object")
        unknown = set(config_values) - set(DEFAULTS)
        if unknown:
            warnings.warn(f"Ignoring unknown configuration keys: {sorted(unknown)}")
        cfg.update({key: value for key, value in config_values.items() if key in DEFAULTS})

    root = args.session_dir
    if not root.is_dir():
        raise NotADirectoryError(root)
    output = args.out or root / "analysis"
    output.mkdir(parents=True, exist_ok=True)

    meta, raw, source_events = load_session(root)
    start_ns = meta.get("start_monotonic_ns")
    if not start_ns:
        start_event = next(
            (event for event in source_events if event.get("kind") == "session_start"),
            None,
        )
        if start_event:
            start_ns = start_event.get("host_monotonic_ns")
    if start_ns is None:
        raise ValueError("Cannot determine session monotonic start")
    start_ns = int(start_ns)

    streams = {}
    all_segments = []
    all_gaps = []
    for name, frame in raw.items():
        streams[name], segments, gaps = reconstruct_clock(
            frame,
            name,
            start_ns,
            float(cfg["max_host_gap_s"]),
        )
        all_segments.extend(segments)
        all_gaps.extend(gaps)

    eeg = streams["eeg"]
    ppg = streams["ppg"]
    acc = streams["acc"]

    fs = measured_rate(eeg)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Could not estimate EEG sample rate")

    flags, quality_events = quality_layer(eeg, cfg, fs)
    blinks = blink_detector(eeg, flags, fs, cfg)
    movements, acc_rate = acc_detector(acc, cfg)
    muscles, muscle_thresholds = muscle_detector(eeg, flags, fs, cfg)
    windows = eye_windows(eeg, flags, blinks, fs, cfg)
    windows, validation = validate_labels(windows, args.labels)
    usable, observed_span = usable_time(eeg, flags, fs)

    timeline = quality_events + blinks + movements + muscles + all_gaps
    timeline.sort(key=lambda event: event.get("start_s", float("inf")))
    pd.DataFrame(timeline).to_csv(output / "timeline.csv", index=False)
    windows.to_csv(output / "windows.csv", index=False)

    rates = {
        "eeg_hz": float(fs),
        "ppg_hz": float(measured_rate(ppg)),
        "acc_hz": float(acc_rate),
    }

    report = {
        "session_name": meta.get("session_name", root.name),
        "observed_session_span_s": observed_span,
        "sampling": rates,
        "sample_counts": {name: int(len(frame)) for name, frame in streams.items()},
        "clock": {
            "device_clock_hz": CLOCK_HZ,
            "timebase": "packet dev_ts_raw + pos_in_packet / estimated_rate",
            "sample_index_used_for_time": False,
            "segments": all_segments,
            "gaps": all_gaps,
        },
        "quality": {
            "usable_time": usable,
            "quality_event_count": len(quality_events),
            "flagged_samples": {
                ch: {key: int(mask.sum()) for key, mask in flags[ch].items()}
                for ch in CHANNELS
            },
        },
        "detectors": {
            "blink_count": len(blinks),
            "acc_event_count": len(movements),
            "muscle_burst_count": len(muscles),
            "muscle_thresholds": muscle_thresholds,
        },
        "validation": validation,
        "configuration": cfg,
        "limitations": [
            "Eye-state outputs are threshold-based signal estimates.",
            "Unknown is returned when quality fails or channel evidence disagrees.",
            "Detected events are signal candidates, not confirmed physical actions.",
            "PPG is time-aligned but no heart-rate/HRV detector is implemented.",
            "ACC events do not by themselves prove band removal or replacement.",
        ],
    }

    (output / "report.json").write_text(
        json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    make_plot(eeg, flags, windows, acc, timeline, output / "overview.png")

    ppg_rate_text = f"{rates['ppg_hz']:.2f}" if np.isfinite(rates["ppg_hz"]) else "n/a"
    acc_rate_text = f"{rates['acc_hz']:.2f}" if np.isfinite(rates["acc_hz"]) else "n/a"
    lines = [
        f"# Link Band report: {report['session_name']}",
        "",
        f"- Observed span: {observed_span:.2f} seconds",
        f"- EEG: {len(eeg)} samples at {fs:.2f} Hz",
        f"- PPG: {len(ppg)} samples at {ppg_rate_text} Hz",
        f"- ACC: {len(acc)} samples at {acc_rate_text} Hz",
        "",
        "## Usable EEG time",
    ]

    for ch, values in usable.items():
        lines.append(
            f"- {ch}: {values['usable_seconds']:.2f}s / "
            f"{values['total_seconds']:.2f}s "
            f"({values['usable_percent']:.1f}%), "
            f"n={values['usable_samples']}/{values['total_samples']}"
        )

    lines += [
        "",
        "## Detectors",
        f"- Bilateral blink candidates: n={len(blinks)}",
        f"- ACC movement intervals: n={len(movements)}",
        f"- Muscle bursts: n={len(muscles)}",
        "",
        "## Validation",
    ]
    if validation.get("available"):
        lines.append(f"- Labeled windows: n={validation.get('n_labeled_windows', 0)}")
        lines.append(f"- Accuracy: {validation.get('accuracy')}")
        lines.append(f"- Majority baseline: {validation.get('majority_baseline_accuracy')}")
        lines.append(f"- Confusion matrix: {validation.get('confusion_matrix')}")
    else:
        lines.append("Unavailable: no usable labels supplied.")

    lines += ["", "## Interpretation limitations"]
    lines.extend(f"- {item}" for item in report["limitations"])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Session: {report['session_name']}")
    print(f"Observed span: {observed_span:.2f}s")
    print(f"EEG: n={len(eeg)}, {rates['eeg_hz']:.2f} Hz")
    print(f"PPG: n={len(ppg)}, {ppg_rate_text} Hz")
    print(f"ACC: n={len(acc)}, {acc_rate_text} Hz")
    print(
        "Both EEG channels usable: "
        f"{usable['both']['usable_seconds']:.2f}s "
        f"({usable['both']['usable_percent']:.1f}%)"
    )
    print(
        f"Blinks: {len(blinks)} | ACC events: {len(movements)} | "
        f"Muscle bursts: {len(muscles)}"
    )
    print(f"Output directory: {output}")


if __name__ == "__main__":
    main()