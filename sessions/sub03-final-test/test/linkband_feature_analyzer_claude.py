#!/usr/bin/env python3
"""Blind feature extraction for a Link Band 2.0 recording.

Usage:
    python linkband_feature_analyzer_claude_fixed.py sessions/sub03-final-test
    python linkband_feature_analyzer_claude_fixed.py sessions/sub03-final-test --labels labels.csv

The outputs are detector candidates and signal features, not validated medical
measurements or classifiers. See summary.md for interpretation caveats.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal as sg
from scipy.ndimage import binary_dilation
from scipy.stats import mannwhitneyu

warnings.filterwarnings("default", category=RuntimeWarning)

CLK = 32768.0
FS = 250.0
PPG_FS = 50.0
ACC_FS = 30.0
UV_PER_LSB = 0.04006426017255706  # Vendor SDK conversion; verify against known input.
RAIL_RAW = 8_388_000
GAP_BREAK_S = 3.0
REASONS = {0: "ok", 1: "rail", 2: "flat", 3: "glitch", 4: "leadoff", 5: "gap", 6: "nonfinite"}


# --------------------------------------------------------------------------- helpers
def runs(mask: Any) -> list[tuple[int, int]]:
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return []
    d = np.diff(np.r_[False, m, False].astype(np.int8))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def dilate(mask: Any, n: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if n <= 0 or not m.size:
        return m.copy()
    return binary_dilation(m, structure=np.ones(2 * int(n) + 1, dtype=bool))


def rsd(x: Any) -> float:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if not a.size:
        return float("nan")
    med = np.median(a)
    return float(1.4826 * np.median(np.abs(a - med)))


def fmt(t: Any) -> str:
    try:
        x = float(t)
    except (TypeError, ValueError):
        return "unknown"
    if not np.isfinite(x):
        return "unknown"
    sign = "-" if x < 0 else ""
    x = abs(x)
    return f"{sign}{int(x // 60)}:{x % 60:04.1f}"


def json_safe(value: Any) -> Any:
    """Recursively convert NumPy values and non-finite floats to strict JSON."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def empty_frame(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=columns)


def bool_column(series: pd.Series) -> np.ndarray:
    """Parse CSV booleans safely (bool, 0/1, and common text values)."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").fillna(0).to_numpy() != 0
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"}).to_numpy()


def require_columns(df: pd.DataFrame, names: list[str], stream: str) -> None:
    missing = [c for c in names if c not in df.columns]
    if missing:
        raise ValueError(f"{stream}.csv is missing required columns: {', '.join(missing)}")


# --------------------------------------------------------------------------- loading
def read_jsonl(path: Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if not path.exists():
        return result
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            if isinstance(item, dict):
                result.append(item)
            else:
                warnings.warn(f"Ignoring non-object JSON event at {path}:{line_no}")
        except json.JSONDecodeError as exc:
            warnings.warn(f"Ignoring malformed event at {path}:{line_no}: {exc}")
    return result


def load_session(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, pd.DataFrame | None], int]:
    path = Path(path)
    eeg_path = path / "eeg.csv"
    if not eeg_path.exists() or eeg_path.stat().st_size == 0:
        raise SystemExit(f"error: {eeg_path} not found or empty")

    meta_path = path / "session.json"
    try:
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    except json.JSONDecodeError as exc:
        raise SystemExit(f"error: invalid {meta_path}: {exc}") from exc

    events = read_jsonl(path / "events.jsonl")
    dfs: dict[str, pd.DataFrame | None] = {}
    for stream in ("eeg", "ppg", "acc"):
        p = path / f"{stream}.csv"
        if p.exists() and p.stat().st_size:
            frame = pd.read_csv(p)
            dfs[stream] = None if frame.empty else frame
        else:
            dfs[stream] = None

    if dfs["eeg"] is None:
        raise SystemExit("error: eeg.csv is empty")

    t0 = meta.get("start_monotonic_ns")
    if not t0:
        starts = [e.get("host_monotonic_ns") for e in events if e.get("kind") == "session_start"]
        starts = [int(x) for x in starts if x is not None]
        if starts:
            t0 = starts[0]
        else:
            host_starts = []
            for frame in dfs.values():
                if frame is not None and "host_monotonic_ns" in frame.columns:
                    vals = pd.to_numeric(frame["host_monotonic_ns"], errors="coerce").dropna()
                    if not vals.empty:
                        host_starts.append(int(vals.min()))
            if not host_starts:
                raise SystemExit("error: cannot determine session start; no start_monotonic_ns or host timestamps")
            t0 = min(host_starts)
    return meta, events, dfs, int(t0)


# --------------------------------------------------------------------------- session clock
def stream_timeline(
    df: pd.DataFrame,
    T0: int,
    nominal_hz: float,
    stream_name: str,
    max_gap_s: float = GAP_BREAK_S,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reconstruct sample times without merging reused packet IDs after reconnect.

    Packets are identified by contiguous runs in acquisition order, not by
    packet_index alone. This matters when packet_index resets after reconnect.
    """
    require_columns(df, ["packet_index", "pos_in_packet", "dev_ts_raw", "host_monotonic_ns"], stream_name)
    d = df.copy().reset_index(drop=True)
    for col in ("packet_index", "pos_in_packet", "dev_ts_raw", "host_monotonic_ns"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    if d[["packet_index", "pos_in_packet", "dev_ts_raw", "host_monotonic_ns"]].isna().any().any():
        bad_count = int(d[["packet_index", "pos_in_packet", "dev_ts_raw", "host_monotonic_ns"]].isna().any(axis=1).sum())
        raise ValueError(f"{stream_name}: {bad_count} rows contain missing/non-numeric packet timestamps or positions")

    # Each contiguous packet-index run is one packet. Do not groupby(packet_index):
    # IDs may reset and be reused after reconnect.
    starts = np.r_[0, np.flatnonzero(d.packet_index.to_numpy()[1:] != d.packet_index.to_numpy()[:-1]) + 1]
    ends = np.r_[starts[1:], len(d)]
    packets: list[dict[str, Any]] = []
    for packet_no, (a, b) in enumerate(zip(starts, ends)):
        group = d.iloc[int(a):int(b)].sort_values("pos_in_packet", kind="stable")
        positions = group.pos_in_packet.to_numpy(float)
        if len(np.unique(positions)) != len(positions):
            raise ValueError(f"{stream_name}: duplicate pos_in_packet in packet run {packet_no}")
        packets.append({
            "packet_no": packet_no,
            "rows": group.index.to_numpy(dtype=int),
            "dev_raw": float(group.dev_ts_raw.iloc[0]),
            "host": float(group.host_monotonic_ns.iloc[0]) / 1e9,
            "positions": positions,
            "n": int(len(group)),
        })

    if not packets:
        raise ValueError(f"{stream_name}: no packets")

    raw_dev = np.asarray([p["dev_raw"] for p in packets], dtype=np.float64)
    dev_ticks = raw_dev.copy()
    delta_raw = np.diff(raw_dev)
    for i, delta in enumerate(delta_raw):
        if delta < -(2**31):  # 32-bit counter wrap, not a reset.
            dev_ticks[i + 1:] += 2**32
    dev = dev_ticks / CLK
    host = np.asarray([p["host"] for p in packets], dtype=np.float64)
    counts = np.asarray([p["n"] for p in packets], dtype=int)

    # Split on clock resets, non-monotonic host time, or very long interruptions.
    hard_cuts: list[int] = []
    for i in range(1, len(packets)):
        device_delta = dev[i] - dev[i - 1]
        host_delta = host[i] - host[i - 1]
        if device_delta <= 0 or host_delta <= 0 or host_delta > max_gap_s or device_delta > max_gap_s:
            hard_cuts.append(i)

    hard_bounds = [0, *hard_cuts, len(packets)]
    sample_times = np.full(len(d), np.nan, dtype=float)
    segment_ids = np.full(len(d), -1, dtype=int)
    segment_rows: list[dict[str, Any]] = []
    gap_rows: list[dict[str, Any]] = []
    sid = 0
    total_lost_est = 0.0
    clear_gaps = 0
    effective_rates: list[float] = []

    for h_a, h_b in zip(hard_bounds[:-1], hard_bounds[1:]):
        h_a, h_b = int(h_a), int(h_b)
        if h_b <= h_a:
            continue
        local_dev = dev[h_a:h_b]
        local_host = host[h_a:h_b]
        local_counts = counts[h_a:h_b]

        if len(local_dev) > 1:
            dd = np.diff(local_dev)
            denom = np.maximum(local_counts[:-1], 1)
            candidate_periods = dd / denom
            plausible = candidate_periods[
                np.isfinite(candidate_periods)
                & (candidate_periods > 0)
                # Packet loss lengthens packet intervals; excluding intervals
                # above 1.5x nominal prevents repeated lost packets from
                # being mistaken for a slower sensor sampling rate.
                & (candidate_periods >= (1.0 / nominal_hz) * 0.5)
                & (candidate_periods <= (1.0 / nominal_hz) * 1.5)
            ]
            periods = plausible if len(plausible) else candidate_periods[
                np.isfinite(candidate_periods) & (candidate_periods > 0)
            ]
        else:
            dd = np.array([], dtype=float)
            periods = np.array([], dtype=float)

        sample_period = float(np.median(periods)) if len(periods) else 1.0 / nominal_hz
        if not np.isfinite(sample_period) or sample_period <= 0:
            sample_period = 1.0 / nominal_hz
        sample_rate = 1.0 / sample_period
        effective_rates.append(sample_rate)

        # Split at missing-packet intervals. The gap remains visible on the
        # session clock, but no detector gets to bridge it as continuous data.
        local_cuts: list[int] = []
        for j in range(1, len(local_dev)):
            expected = sample_period * local_counts[j - 1]
            actual = local_dev[j] - local_dev[j - 1]
            if actual > max(expected * 1.5, expected + sample_period):
                local_cuts.append(h_a + j)
                clear_gaps += 1
                missing = max(0.0, actual / sample_period - local_counts[j - 1])
                total_lost_est += missing

        bounds = [h_a, *local_cuts, h_b]
        for p_a, p_b in zip(bounds[:-1], bounds[1:]):
            p_a, p_b = int(p_a), int(p_b)
            if p_b <= p_a:
                continue
            # Per-contiguous-run affine offset to the host monotonic clock.
            offset = float(np.median(host[p_a:p_b] - dev[p_a:p_b]))
            row_count = 0
            for packet in packets[p_a:p_b]:
                idx = packet["rows"]
                pos = packet["positions"]
                times = packet["dev_raw"] / CLK
                # Use unwrapped time for a real 32-bit wrap; use local device
                # timestamps otherwise. The segment offset is derived from dev[].
                packet_idx = packet["packet_no"]
                packet_dev = dev[packet_idx]
                st = packet_dev + offset + pos * sample_period - T0 / 1e9
                sample_times[idx] = st
                segment_ids[idx] = sid
                row_count += len(idx)

            rows = np.flatnonzero(segment_ids == sid)
            if rows.size:
                ss = sample_times[rows]
                start_s, end_s = float(np.nanmin(ss)), float(np.nanmax(ss))
                segment_rows.append({
                    "stream": stream_name,
                    "segment": sid,
                    "start_s": start_s,
                    "end_s": end_s,
                    "duration_s": max(0.0, end_s - start_s),
                    "sample_count": int(row_count),
                    "packet_count": int(p_b - p_a),
                    "sample_rate_hz": float(sample_rate),
                    "sample_period_s": float(sample_period),
                    "clock_offset_s": offset - T0 / 1e9,
                })
            sid += 1

    d["t"] = sample_times
    d["seg"] = segment_ids
    d = d[np.isfinite(d.t) & (d.seg >= 0)].copy()
    d = d.sort_values(["seg", "t"], kind="stable").reset_index(drop=True)

    # Explicit inter-segment gaps. Do not report overlaps as gaps.
    for left, right in zip(segment_rows[:-1], segment_rows[1:]):
        if right["start_s"] > left["end_s"]:
            gap_rows.append({
                "stream": stream_name,
                "start_s": left["end_s"],
                "end_s": right["start_s"],
                "duration_s": right["start_s"] - left["end_s"],
                "type": "stream_gap",
            })

    t = d.t.to_numpy(float)
    host_span = float(np.nanmax(t) - np.nanmin(t)) if len(t) else 0.0
    eff = float(np.median(effective_rates)) if effective_rates else float(nominal_hz)
    info = {
        "samples": int(len(d)),
        "packets": int(len(packets)),
        "samples_per_packet_mode": int(pd.Series(counts).mode().iloc[0]),
        "effective_rate_hz": round(eff, 3),
        "segments": int(len(segment_rows)),
        "clear_gaps": int(clear_gaps),
        "samples_lost_est": int(round(total_lost_est)),
        "loss_pct": round(100.0 * total_lost_est / max(len(d) + total_lost_est, 1), 2),
        "host_span_s": round(host_span, 2),
        "first_t": float(np.nanmin(t)) if len(t) else 0.0,
        "last_t": float(np.nanmax(t)) if len(t) else 0.0,
        "segment_details": segment_rows,
        "gaps": gap_rows,
    }
    return d, info


# --------------------------------------------------------------------------- EEG preparation
def _parse_leadoff(g: pd.DataFrame, channel: int) -> np.ndarray:
    col = f"leadoff_ch{channel}"
    if col not in g.columns:
        return np.zeros(len(g), dtype=bool)
    return bool_column(g[col])


def prep_eeg(df: pd.DataFrame, args: argparse.Namespace) -> list[dict[str, Any]]:
    """Create a uniform 250-Hz grid independently for each contiguous segment."""
    sos_bp = sg.butter(4, [1, 40], "bp", fs=FS, output="sos")
    sos_slow = sg.butter(4, [0.5, 8], "bp", fs=FS, output="sos")
    sos_emg = sg.butter(4, [30, 90], "bp", fs=FS, output="sos")
    out: list[dict[str, Any]] = []

    require_columns(df, ["seg", "t", "packet_index", "pos_in_packet", "ch1_raw", "ch2_raw"], "eeg")
    for segment_id, group in df.groupby("seg", sort=True):
        g = group.sort_values(["t", "packet_index", "pos_in_packet"], kind="stable").copy()
        t_raw = pd.to_numeric(g.t, errors="coerce").to_numpy(float)
        finite_t = np.isfinite(t_raw)
        g = g.iloc[np.flatnonzero(finite_t)].copy()
        t_raw = t_raw[finite_t]
        if len(t_raw) < int(FS * 4):
            continue
        # Duplicate/non-increasing timestamps cannot be safely interpolated.
        keep = np.r_[True, np.diff(t_raw) > 0]
        g = g.iloc[np.flatnonzero(keep)].copy()
        t_raw = t_raw[keep]
        if len(t_raw) < int(FS * 4):
            continue
        grid = np.arange(t_raw[0], t_raw[-1], 1.0 / FS)
        if len(grid) < int(FS * 4):
            continue
        right = np.clip(np.searchsorted(t_raw, grid, side="left"), 1, len(t_raw) - 1)
        dl = grid - t_raw[right - 1]
        dr = t_raw[right] - grid
        nearest = np.where(dl <= dr, right - 1, right)
        nearest_dist = np.minimum(dl, dr)
        gap = nearest_dist > (args.max_repair_ms / 2000.0)
        segment = {"id": int(segment_id), "t": grid, "gap": gap,
                   "repaired": int(((nearest_dist > 1.5 / FS) & ~gap).sum()),
                   "ch": {}, "reason": {}}

        for k in (1, 2):
            raw = pd.to_numeric(g[f"ch{k}_raw"], errors="coerce").to_numpy(float)
            uv = raw * UV_PER_LSB
            finite_raw = np.isfinite(raw)
            rail = finite_raw & (np.abs(raw) >= RAIL_RAW)
            same = np.r_[False, np.diff(raw) == 0]
            flat = np.zeros(len(raw), dtype=bool)
            for a, b in runs(same):
                if b - a >= int(0.5 * FS):
                    flat[max(0, a - 1):b] = True
            diff_uv = np.abs(np.diff(uv, prepend=uv[0]))
            glitch = dilate(diff_uv > args.glitch_uv, int(0.3 * FS))
            lead = _parse_leadoff(g, k)
            invalid = ~finite_raw
            code = np.zeros(len(raw), dtype=np.int8)
            code[glitch] = 3
            code[lead] = 4
            code[flat] = 2
            code[rail] = 1
            code[invalid] = 6
            code_grid = np.where(gap, 5, code[nearest]).astype(np.int8)
            segment["reason"][k] = code_grid
            bad = code_grid > 0
            interpolated = np.interp(grid, t_raw, np.nan_to_num(uv, nan=0.0, posinf=0.0, neginf=0.0))
            good_source = (~bad) & np.isfinite(interpolated)
            if int(good_source.sum()) < int(FS * 2):
                segment["ch"][k] = None
                continue
            filled = np.interp(grid, grid[good_source], interpolated[good_source])
            good = ~dilate(bad, int(0.25 * FS))
            try:
                bp = sg.sosfiltfilt(sos_bp, filled)
                slow = sg.sosfiltfilt(sos_slow, filled)
                emg = sg.sosfiltfilt(sos_emg, filled)
            except ValueError as exc:
                warnings.warn(f"EEG segment {segment_id} ch{k}: filter skipped: {exc}")
                segment["ch"][k] = None
                continue
            segment["ch"][k] = {
                "good": good,
                "uv": interpolated,
                "bp": bp,
                "slow": slow,
                "emg": emg,
            }
        out.append(segment)
    return out


def session_arrays(segs: list[dict[str, Any]], end_s: float, hz: int = 10) -> dict[str, Any]:
    n = max(2, int(np.ceil(max(end_s, 0.0) * hz)) + 2)
    out: dict[str, Any] = {1: np.zeros(n, bool), 2: np.zeros(n, bool), "any": np.zeros(n, bool), "both": np.zeros(n, bool)}
    cover = np.zeros(n, bool)
    stride = max(1, int(round(FS / hz)))
    for seg in segs:
        ii = np.clip(np.round(seg["t"][::stride] * hz).astype(int), 0, n - 1)
        cover[ii] = True
        g = {
            k: (seg["ch"][k]["good"][::stride] if seg["ch"].get(k) is not None else np.zeros(len(ii), bool))
            for k in (1, 2)
        }
        # OR-assign in case adjacent samples round to the same 10-Hz bin.
        np.logical_or.at(out[1], ii, g[1])
        np.logical_or.at(out[2], ii, g[2])
        np.logical_or.at(out["any"], ii, g[1] | g[2])
        np.logical_or.at(out["both"], ii, g[1] & g[2])
    out["cover"] = cover
    out["hz"] = hz
    return out


def frac_good(arrs: dict[str, Any], a: float, b: float, key: str = "any") -> float:
    hz = int(arrs["hz"])
    ia = max(0, int(np.floor(a * hz)))
    ib = min(len(arrs[key]), int(np.ceil(b * hz)))
    return float(arrs[key][ia:ib].mean()) if ib > ia else 0.0


# --------------------------------------------------------------------------- EEG windows
def spec_feats(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 32 or not np.isfinite(x).all():
        raise ValueError("spectral window is too short or non-finite")
    f, power = sg.welch(x, fs=FS, nperseg=min(500, len(x)), noverlap=min(250, len(x) // 2))
    band = lambda lo, hi: float(np.sum(power[(f >= lo) & (f < hi)]))
    total = float(np.sum(power[(f >= 1) & (f <= 40)]))
    if not np.isfinite(total) or total <= 1e-20:
        raise ValueError("spectral power is zero or invalid")
    alpha_mask = (f >= 8) & (f <= 12)
    fit_mask = (((f >= 2) & (f < 7)) | ((f > 14) & (f <= 35))) & (power > 0)
    if alpha_mask.sum() == 0 or fit_mask.sum() < 3:
        raise ValueError("insufficient frequency bins for alpha estimate")
    coeff = np.polyfit(np.log10(f[fit_mask]), np.log10(power[fit_mask] + 1e-20), 1)
    fit = 10 ** np.polyval(coeff, np.log10(f[alpha_mask]))
    alpha_power = float(power[alpha_mask].sum())
    fit_power = float(fit.sum())
    alpha_db = 10.0 * np.log10(max(alpha_power, 1e-20) / max(fit_power, 1e-20))
    return {
        "delta": band(1, 4) / total,
        "theta": band(4, 8) / total,
        "alpha": band(8, 12) / total,
        "beta": band(13, 30) / total,
        "alpha_db": float(alpha_db),
        "alpha_peak_hz": float(f[alpha_mask][np.argmax(power[alpha_mask])]),
        "slope": float(coeff[0]),
    }


def eeg_windows(segs: list[dict[str, Any]], args: argparse.Namespace) -> pd.DataFrame:
    W, step = max(1, int(round(args.win * FS))), max(1, int(round(args.step * FS)))
    rows: list[dict[str, Any]] = []
    for si, seg in enumerate(segs):
        n = len(seg["t"])
        for a in range(0, n - W + 1, step):
            b = a + W
            row: dict[str, Any] = {
                "seg": si,
                "t0": float(seg["t"][a]),
                "t1": float(seg["t"][b - 1]),
                "tc": float((seg["t"][a] + seg["t"][b - 1]) / 2),
            }
            for k in (1, 2):
                ch = seg["ch"].get(k)
                ok = ch is not None and bool(ch["good"][a:b].all())
                row[f"valid{k}"] = bool(ok)
                row[f"clean{k}"] = False
                if not ok:
                    continue
                x = ch["bp"][a:b]
                sd = float(np.std(x))
                row[f"sd{k}"] = sd
                row[f"emg{k}"] = float(np.std(ch["emg"][a:b]))
                row[f"dc{k}"] = float(np.mean(ch["uv"][a:b]))
                row[f"clean{k}"] = bool(np.isfinite(sd) and sd < args.artifact_uv)
                try:
                    for key, value in spec_feats(x).items():
                        row[f"{key}{k}"] = value
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    row[f"clean{k}"] = False
            rows.append(row)
    columns = ["seg", "t0", "t1", "tc", "valid1", "valid2", "clean1", "clean2"]
    return pd.DataFrame(rows) if rows else empty_frame(columns)


# --------------------------------------------------------------------------- blinks
def detect_blinks(segs: list[dict[str, Any]], args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for seg in segs:
        c1, c2 = seg["ch"].get(1), seg["ch"].get(2)
        if c1 is None and c2 is None:
            continue
        n = len(seg["t"])
        zeros = np.zeros(n, dtype=float)
        s1 = c1["slow"] if c1 is not None else zeros
        s2 = c2["slow"] if c2 is not None else zeros
        g1 = c1["good"] if c1 is not None else np.zeros(n, bool)
        g2 = c2["good"] if c2 is not None else np.zeros(n, bool)
        cm = np.zeros(n, dtype=float)
        both = g1 & g2
        same = (np.sign(s1) == np.sign(s2)) & (np.sign(s1) != 0)
        use_both = both & same
        cm[use_both] = (np.minimum(np.abs(s1), np.abs(s2)) * np.sign(s1))[use_both]
        only1, only2 = g1 & ~g2, g2 & ~g1
        cm[only1] = s1[only1] / 1.5
        cm[only2] = s2[only2] / 1.5
        valid = (g1 | g2) & np.isfinite(cm)
        scale = rsd(cm[valid]) if valid.any() else float("nan")
        threshold = max(float(args.blink_uv), 6.0 * scale if np.isfinite(scale) else 0.0)
        found: list[tuple[int, float, float, int]] = []
        for sign in (1, -1):
            peaks, props = sg.find_peaks(
                sign * cm,
                prominence=threshold,
                distance=max(1, int(round(0.25 * FS))),
                width=(max(1, int(round(0.04 * FS))), max(2, int(round(0.6 * FS)))),
            )
            for peak, prominence, width in zip(peaks, props["prominences"], props["widths"]):
                found.append((int(peak), float(prominence), float(width), sign))
        found.sort(key=lambda item: item[0])
        keep: list[tuple[int, float, float, int]] = []
        for candidate in found:
            if keep and (candidate[0] - keep[-1][0]) / FS < 0.3:
                if candidate[1] > keep[-1][1]:
                    keep[-1] = candidate
            else:
                keep.append(candidate)
        for peak, prominence, width, sign in keep:
            rows.append({
                "t": float(seg["t"][peak]),
                "seg": int(seg["id"]),
                "amp_uv": prominence,
                "width_ms": float(width / FS * 1000.0),
                "sign": int(sign),
                "ch1_uv": float(s1[peak]) if g1[peak] else np.nan,
                "ch2_uv": float(s2[peak]) if g2[peak] else np.nan,
                "mode": "both" if both[peak] else "single",
            })
    return pd.DataFrame(rows, columns=["t", "seg", "amp_uv", "width_ms", "sign", "ch1_uv", "ch2_uv", "mode"])


# --------------------------------------------------------------------------- muscle bursts
def detect_muscle(segs: list[dict[str, Any]], args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    step_s = 0.5
    W = max(1, int(round(step_s * FS)))
    samples: list[dict[str, Any]] = []

    for seg in segs:
        n = len(seg["t"])
        starts = list(range(0, n - W + 1, W))
        if not starts:
            continue
        for a in starts:
            row: dict[str, Any] = {"seg": int(seg["id"]), "t": float(seg["t"][a])}
            for k in (1, 2):
                ch = seg["ch"].get(k)
                ok = ch is not None and bool(ch["good"][a:a + W].all())
                row[f"emg{k}"] = float(np.std(ch["emg"][a:a + W])) if ok else np.nan
            samples.append(row)

    S = pd.DataFrame(samples, columns=["seg", "t", "emg1", "emg2"])
    if S.empty:
        return empty_frame(["seg", "t_start", "t_end", "peak_ratio_ch1", "peak_ratio_ch2", "channels"]), S

    event_rows: list[dict[str, Any]] = []
    for seg_id, idx in S.groupby("seg", sort=True).groups.items():
        part = S.loc[list(idx)].copy().sort_values("t", kind="stable")
        original_indices = part.index.to_numpy(dtype=int)
        flag = np.zeros(len(part), dtype=bool)
        for k in (1, 2):
            values = part[f"emg{k}"]
            baseline = values.rolling(121, center=True, min_periods=10).median()
            part[f"base{k}"] = baseline
            part[f"ratio{k}"] = values / baseline.where(baseline > 1e-12)
            threshold = np.maximum(args.emg_ratio * baseline, baseline + args.emg_abs)
            flag |= (values > threshold).fillna(False).to_numpy()
        part = part.reset_index(drop=True)
        # Bridge gaps between adjacent windows only inside this segment.
        raw_runs = runs(flag)
        merged: list[list[int]] = []
        for a, b in raw_runs:
            if merged and (part.t.iloc[a] - (part.t.iloc[merged[-1][1] - 1] + step_s)) <= 1.0:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        for a, b in merged:
            t_start = float(part.t.iloc[a])
            t_end = float(part.t.iloc[b - 1] + step_s)
            if t_end - t_start < args.emg_min_s:
                continue
            sub = part.iloc[a:b]
            r1 = float(sub["ratio1"].max()) if sub["ratio1"].notna().any() else np.nan
            r2 = float(sub["ratio2"].max()) if sub["ratio2"].notna().any() else np.nan
            channels = "+".join(str(k) for k, ratio in ((1, r1), (2, r2)) if np.isfinite(ratio) and ratio >= args.emg_ratio)
            event_rows.append({
                "seg": int(seg_id), "t_start": t_start, "t_end": t_end,
                "peak_ratio_ch1": r1, "peak_ratio_ch2": r2, "channels": channels,
            })
        for feature in ("base1", "base2", "ratio1", "ratio2"):
            S.loc[original_indices, feature] = part[feature].to_numpy()


    return pd.DataFrame(event_rows, columns=["seg", "t_start", "t_end", "peak_ratio_ch1", "peak_ratio_ch2", "channels"]), S


# --------------------------------------------------------------------------- accelerometer
ACC_EVENT_COLUMNS = [
    "seg", "t_start", "t_end", "duration_s", "kind", "peak_dev", "peak_g_frac", "tilt_deg",
    "peak_x", "peak_y", "peak_z", "dominant_axis", "rot_axis_hint", "gesture_group",
]


def detect_acc(acc: pd.DataFrame, eff: float, args: argparse.Namespace) -> tuple[pd.DataFrame, list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    if acc is None or acc.empty:
        return empty_frame(ACC_EVENT_COLUMNS), [], {}
    require_columns(acc, ["seg", "t", "x_raw", "y_raw", "z_raw"], "acc")
    X_all = acc[["x_raw", "y_raw", "z_raw"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    finite_rows = np.isfinite(X_all).all(axis=1)
    if not finite_rows.any():
        return empty_frame(ACC_EVENT_COLUMNS), [], {"warning": "ACC has no finite samples"}
    reference = X_all[finite_rows]
    gmag = float(np.median(np.linalg.norm(reference, axis=1)))
    median_axis = np.median(reference, axis=0)
    gaxis = int(np.argmax(np.abs(median_axis)))
    ev: list[dict[str, Any]] = []
    series: list[tuple[np.ndarray, np.ndarray]] = []
    rate = float(eff) if np.isfinite(eff) and eff > 0 else ACC_FS
    win = max(5, int(round(2 * rate)))

    for seg_id, group in acc.groupby("seg", sort=True):
        g = group.sort_values("t", kind="stable")
        t = g.t.to_numpy(float)
        X = g[["x_raw", "y_raw", "z_raw"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        valid = np.isfinite(t) & np.isfinite(X).all(axis=1)
        t, X = t[valid], X[valid]
        if len(t) < 10:
            continue
        med = pd.DataFrame(X).rolling(win, center=True, min_periods=max(3, win // 6)).median().to_numpy()
        dev = X - med
        devmax = np.nanmax(np.abs(dev), axis=1)
        devmax = np.nan_to_num(devmax, nan=0.0)
        series.append((t, devmax))

        merged: list[list[int]] = []
        for a, b in runs(devmax >= args.acc_thr):
            if merged and t[a] - t[merged[-1][1] - 1] <= 1.5:
                merged[-1][1] = b
            else:
                merged.append([a, b])

        for a, b in merged:
            ts, te = float(t[a]), float(t[b - 1])
            pre = (t >= ts - 3.0) & (t <= ts - 0.8)
            base = np.median(X[pre], axis=0) if int(pre.sum()) >= 3 else median_axis
            V = X[a:b]
            base_norm = np.linalg.norm(base)
            v_norm = np.linalg.norm(V, axis=1)
            cosang = (V @ base) / (v_norm * base_norm + 1e-9)
            peak = [float(dev[a:b, k][np.nanargmax(np.abs(dev[a:b, k]))]) for k in range(3)]
            dpk = float(np.nanmax(devmax[a:b]))
            duration = max(0.0, te - ts)
            frac = dpk / max(gmag, 1e-9)
            kind = "band_handling" if (frac >= 1.0 and duration >= 3.0) else ("large_movement" if frac >= 0.25 else "small_movement")
            others = [k for k in range(3) if k != gaxis]
            ev.append({
                "seg": int(seg_id), "t_start": ts, "t_end": te, "duration_s": duration,
                "kind": kind, "peak_dev": dpk, "peak_g_frac": frac,
                "tilt_deg": float(np.degrees(np.arccos(np.clip(np.nanmin(cosang), -1, 1)))) if len(cosang) else np.nan,
                "peak_x": peak[0], "peak_y": peak[1], "peak_z": peak[2],
                "dominant_axis": "xyz"[int(np.argmax(np.abs(peak)))],
                "rot_axis_hint": "xyz"[others[int(np.argmax([abs(peak[k]) for k in others]))]],
            })

    E = pd.DataFrame(ev, columns=[c for c in ACC_EVENT_COLUMNS if c != "gesture_group"])
    if not E.empty:
        signatures = np.abs(E[["peak_x", "peak_y", "peak_z"]].to_numpy(float))
        signatures /= np.linalg.norm(signatures, axis=1, keepdims=True) + 1e-9
        groups: list[int] = []
        centroids: list[np.ndarray] = []
        for vector in signatures:
            for group_no, center in enumerate(centroids):
                if float(vector @ center) >= 0.85:
                    groups.append(group_no)
                    break
            else:
                centroids.append(vector.copy())
                groups.append(len(centroids) - 1)
        E["gesture_group"] = [f"G{g + 1}" for g in groups]
    else:
        E["gesture_group"] = pd.Series(dtype=str)
    info = {"gravity_axis": "xyz"[gaxis], "gravity_counts": gmag}
    return E.reindex(columns=ACC_EVENT_COLUMNS), series, info


# --------------------------------------------------------------------------- pulse
PULSE_COLUMNS = ["t", "ibi"]
PULSE_RATE_COLUMNS = ["t", "bpm", "beats"]
RESP_COLUMNS = ["t", "mean_bpm", "sdnn_ms", "rmssd_ms", "ibi_range_ms", "resp_peak_hz", "resp_breaths_per_min", "resp_peak_ratio", "paced_like"]


def analyze_ppg(ppg: pd.DataFrame, eff: float, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    if ppg is None or ppg.empty:
        return empty_frame(PULSE_COLUMNS), empty_frame(PULSE_RATE_COLUMNS), empty_frame(RESP_COLUMNS), empty_frame(["t", "ac_ir"]), {"ok": False, "reason": "no PPG stream"}
    require_columns(ppg, ["seg", "t", "ir_raw", "red_raw"], "ppg")
    fs = float(eff) if np.isfinite(eff) and eff > 0 else PPG_FS
    if fs <= 7.0:
        return empty_frame(PULSE_COLUMNS), empty_frame(PULSE_RATE_COLUMNS), empty_frame(RESP_COLUMNS), empty_frame(["t", "ac_ir"]), {"ok": False, "reason": f"PPG rate {fs:.2f} Hz is too low for the 0.7-3.5 Hz filter"}
    sos = sg.butter(3, [0.7, 3.5], "bp", fs=fs, output="sos")
    beats: list[tuple[float, float]] = []
    ac_rows: list[dict[str, float]] = []
    red_ratio: list[float] = []

    for _, group in ppg.groupby("seg", sort=True):
        g = group.sort_values("t", kind="stable")
        t = g.t.to_numpy(float)
        ir = pd.to_numeric(g.ir_raw, errors="coerce").to_numpy(float)
        red = pd.to_numeric(g.red_raw, errors="coerce").to_numpy(float)
        valid = np.isfinite(t) & np.isfinite(ir) & np.isfinite(red)
        t, ir, red = t[valid], ir[valid], red[valid]
        if len(t) < int(10 * fs):
            continue
        cuts = np.where(np.diff(t) > 0.35)[0] + 1
        for indices in np.split(np.arange(len(t)), cuts):
            if len(indices) < int(10 * fs):
                continue
            tt = t[indices]
            grid = np.arange(tt[0] + 1.5, tt[-1] - 0.5 / fs, 1.0 / fs)
            if len(grid) < int(8 * fs):
                continue
            x = np.interp(grid, tt, ir[indices])
            xr = np.interp(grid, tt, red[indices])
            x = np.clip(x, np.percentile(x, 0.5), np.percentile(x, 99.5))
            xr = np.clip(xr, np.percentile(xr, 0.5), np.percentile(xr, 99.5))
            try:
                y = sg.sosfiltfilt(sos, x - np.median(x))
                yr = sg.sosfiltfilt(sos, xr - np.median(xr))
            except ValueError:
                continue
            ir_sd, red_sd = float(np.std(y)), float(np.std(yr))
            red_ratio.append(red_sd / (ir_sd + 1e-9))
            for a in range(0, len(y) - int(10 * fs) + 1, int(5 * fs)):
                ac_rows.append({"t": float(grid[a] + 5.0), "ac_ir": float(np.std(y[a:a + int(10 * fs)]))})

            # Evaluate both peak polarities; choose the polarity yielding the
            # strongest plausible beat count rather than assuming sensor sign.
            candidates: list[np.ndarray] = []
            for sign in (1.0, -1.0):
                peaks, _ = sg.find_peaks(sign * y, distance=max(1, int(0.35 * fs)), prominence=0.35 * max(ir_sd, 1e-9))
                candidates.append(peaks)
            peaks = max(candidates, key=len)
            tb: list[float] = []
            for peak in peaks:
                if 0 < peak < len(y) - 1:
                    y0, y1, y2 = y[peak - 1], y[peak], y[peak + 1]
                    denominator = y0 - 2.0 * y1 + y2
                    offset = 0.5 * (y0 - y2) / denominator if abs(denominator) > 1e-12 else 0.0
                    tb.append(float(grid[peak] + np.clip(offset, -1, 1) / fs))
            tb_arr = np.asarray(tb, dtype=float)
            for i in range(1, len(tb_arr)):
                ibi = float(tb_arr[i] - tb_arr[i - 1])
                beats.append((float(tb_arr[i]), ibi))

    B = pd.DataFrame(beats, columns=PULSE_COLUMNS)
    AC = pd.DataFrame(ac_rows, columns=["t", "ac_ir"])
    ratio = float(np.median(red_ratio)) if red_ratio else np.nan
    ppg_info = {"ok": False, "red_vs_ir_ac_ratio": ratio, "reason": "no plausible pulse intervals"}
    if B.empty:
        return B, empty_frame(PULSE_RATE_COLUMNS), empty_frame(RESP_COLUMNS), AC, ppg_info

    B = B[np.isfinite(B.ibi) & B.ibi.between(0.4, 1.6)].copy().reset_index(drop=True)
    if not B.empty:
        med = B.ibi.rolling(5, center=True, min_periods=2).median()
        B = B[(B.ibi - med).abs() <= 0.25 * med].copy().reset_index(drop=True)
    if B.empty:
        ppg_info["reason"] = "all pulse intervals rejected by IBI plausibility filters"
        return B, empty_frame(PULSE_RATE_COLUMNS), empty_frame(RESP_COLUMNS), AC, ppg_info

    pulse_rows: list[dict[str, Any]] = []
    for start in np.arange(float(B.t.min()), float(B.t.max()) - 10.0 + 0.01, 5.0):
        subset = B[(B.t >= start) & (B.t < start + 10.0)]
        if len(subset) >= 5:
            pulse_rows.append({"t": float(start + 5.0), "bpm": float(60.0 / np.median(subset.ibi)), "beats": int(len(subset))})
    P = pd.DataFrame(pulse_rows, columns=PULSE_RATE_COLUMNS)

    resp_rows: list[dict[str, Any]] = []
    for start in np.arange(float(B.t.min()), float(B.t.max()) - 60.0 + 0.01, 15.0):
        subset = B[(B.t >= start) & (B.t < start + 60.0)]
        if len(subset) < 35 or subset.t.max() - subset.t.min() < 50:
            continue
        grid = np.arange(subset.t.min(), subset.t.max(), 0.25)
        ibi_series = np.interp(grid, subset.t, subset.ibi)
        ibi_series -= ibi_series.mean()
        freq, power = sg.welch(ibi_series, fs=4.0, nperseg=min(len(ibi_series), 240))
        mask = (freq >= 0.04) & (freq <= 0.4)
        if not mask.any() or float(power[mask].sum()) <= 0:
            continue
        peak_hz = float(freq[mask][np.argmax(power[mask])])
        concentration = float(power[mask & (np.abs(freq - peak_hz) <= 0.02)].sum() / power[mask].sum())
        resp_rows.append({
            "t": float(start + 30.0), "mean_bpm": float(60.0 / subset.ibi.mean()),
            "sdnn_ms": float(subset.ibi.std() * 1000.0),
            "rmssd_ms": float(np.sqrt(np.mean(np.diff(subset.ibi) ** 2)) * 1000.0),
            "ibi_range_ms": float((subset.ibi.max() - subset.ibi.min()) * 1000.0),
            "resp_peak_hz": peak_hz, "resp_breaths_per_min": peak_hz * 60.0,
            "resp_peak_ratio": concentration,
            "paced_like": bool(0.07 <= peak_hz <= 0.13 and concentration >= 0.35),
        })
    R = pd.DataFrame(resp_rows, columns=RESP_COLUMNS)
    ppg_info = {"ok": bool(not P.empty), "red_vs_ir_ac_ratio": ratio, "reason": None if not P.empty else "IBIs found but no 10-second pulse windows met beat-count threshold"}
    return B, P, R, AC, ppg_info


# --------------------------------------------------------------------------- eye state
def eye_windows(
    blinks: pd.DataFrame,
    arrs: dict[str, Any],
    acc_ev: pd.DataFrame,
    musc: pd.DataFrame,
    wf: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    end = max(0.0, (len(arrs["any"]) - 2) / arrs["hz"])
    bt = blinks["t"].to_numpy(float) if len(blinks) else np.array([], dtype=float)
    rows: list[dict[str, Any]] = []
    for start in np.arange(0.0, end - args.eye_win + 0.01, args.eye_step):
        stop = start + args.eye_win
        usable = frac_good(arrs, start, stop, "any")
        blink_count = int(((bt >= start) & (bt < stop)).sum())
        moving = False
        if not acc_ev.empty and {"t_start", "t_end"}.issubset(acc_ev.columns):
            moving = bool(((acc_ev.t_end >= start - 1.0) & (acc_ev.t_start <= stop + 1.0)).any())
        muscle = False
        if not musc.empty and {"t_start", "t_end"}.issubset(musc.columns):
            muscle = bool(((musc.t_end >= start) & (musc.t_start <= stop)).any())
        row: dict[str, Any] = {
            "t0": float(start), "t1": float(stop), "tc": float((start + stop) / 2),
            "usable": usable, "blinks": blink_count, "motion": moving, "muscle": muscle,
        }
        row["guess"] = "unknown" if usable < 0.8 or moving or muscle else ("open_likely" if blink_count >= 1 else "closed_likely")
        selected = wf[(wf.tc >= start) & (wf.tc < stop)] if not wf.empty and "tc" in wf else empty_frame([])
        for k in (1, 2):
            col = f"alpha_db{k}"
            clean_col = f"clean{k}"
            if not selected.empty and col in selected.columns and clean_col in selected.columns:
                vals = pd.to_numeric(selected.loc[selected[clean_col].fillna(False).astype(bool), col], errors="coerce").dropna()
                row[f"{col}"] = float(vals.median()) if not vals.empty else np.nan
            else:
                row[f"{col}"] = np.nan
        rows.append(row)

    EW = pd.DataFrame(rows)
    intervals: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for row in rows:
        state = row["guess"]
        if state == "unknown":
            current = None
            continue
        if current and state == current["state"] and row["t0"] - current["t1"] <= args.eye_step + 1e-6:
            current["t1"] = row["t1"]
        else:
            current = {"state": state, "t0": row["t0"], "t1": row["t1"]}
            intervals.append(current)
    intervals = [i for i in intervals if i["t1"] - i["t0"] >= args.eye_min_s]
    for interval in intervals:
        mask = (bt >= interval["t0"]) & (bt < interval["t1"])
        duration = max(interval["t1"] - interval["t0"], 1e-9)
        interval["blinks"] = int(mask.sum())
        interval["blinks_per_min"] = float(60.0 * interval["blinks"] / duration)
        subset = EW[(EW.tc >= interval["t0"]) & (EW.tc <= interval["t1"])]
        for k in (1, 2):
            col = f"alpha_db{k}"
            interval[col] = float(subset[col].median()) if not subset.empty and col in subset and subset[col].notna().any() else np.nan
    return EW, intervals


# --------------------------------------------------------------------------- connection
def connection_summary(events: list[dict[str, Any]], T0: int) -> dict[str, Any]:
    disconnects: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None
    markers: list[dict[str, Any]] = []
    for event in events:
        kind = event.get("kind")
        host_ns = event.get("host_monotonic_ns")
        t = (float(host_ns) - T0) / 1e9 if host_ns is not None else float(event.get("at_elapsed_s", np.nan))
        if kind == "disconnected":
            pending = {"t_start": float(event.get("at_elapsed_s", t)), "logged_downtime_s": None}
            disconnects.append(pending)
        elif kind == "reconnected" and pending is not None:
            pending["t_end"] = float(t)
            pending["downtime_s"] = max(0.0, float(t) - pending["t_start"])
            pending["logged_downtime_s"] = event.get("downtime_s")
            pending = None
        elif kind == "marker":
            markers.append({"t": float(t), "text": str(event.get("text", ""))})
    failures = sum(1 for event in events if event.get("kind") == "connect_failed")
    stalls = [event for event in events if event.get("kind") == "stream_stalled"]
    connected = []
    for event in events:
        if event.get("kind") == "connected" and event.get("host_monotonic_ns") is not None:
            connected.append((float(event["host_monotonic_ns"]) - T0) / 1e9)
    return {
        "disconnects": disconnects,
        "connect_failures": int(failures),
        "stalls": int(len(stalls)),
        "first_connected_s": min(connected) if connected else None,
        "markers": markers,
    }


# --------------------------------------------------------------------------- labels
def read_labels(path: Path) -> pd.DataFrame:
    labels = pd.read_csv(path)
    labels.columns = [str(c).strip().lower() for c in labels.columns]
    if "start_s" not in labels or "label" not in labels:
        raise ValueError("labels.csv requires at least start_s and label columns")
    if "end_s" not in labels:
        labels["end_s"] = labels["start_s"]
    labels["start_s"] = pd.to_numeric(labels["start_s"], errors="coerce")
    labels["end_s"] = pd.to_numeric(labels["end_s"], errors="coerce")
    labels = labels.dropna(subset=["start_s", "end_s", "label"]).copy()
    if (labels.end_s < labels.start_s).any():
        raise ValueError("labels.csv contains end_s earlier than start_s")
    return labels


def label_report(
    labels: pd.DataFrame,
    blinks: pd.DataFrame,
    acc_ev: pd.DataFrame,
    musc: pd.DataFrame,
    eye_windows_df: pd.DataFrame,
    wf: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    blink_times = blinks.t.to_numpy(float) if len(blinks) else np.array([], dtype=float)
    for _, label_row in labels.iterrows():
        start, end = float(label_row.start_s), float(label_row.end_s)
        def count_overlap(frame: pd.DataFrame) -> int:
            if frame.empty or not {"t_start", "t_end"}.issubset(frame.columns):
                return 0
            return int(((frame.t_end >= start - args.tol) & (frame.t_start <= end + args.tol)).sum())
        row: dict[str, Any] = {
            "label": str(label_row.label), "start_s": start, "end_s": end,
            "expected": label_row.get("count", np.nan),
            "blinks": int(((blink_times >= start - args.tol) & (blink_times <= end + args.tol)).sum()),
            "movements": count_overlap(acc_ev), "muscle_bursts": count_overlap(musc),
        }
        if not acc_ev.empty and "gesture_group" in acc_ev:
            subset = acc_ev[(acc_ev.t_end >= start - args.tol) & (acc_ev.t_start <= end + args.tol)]
            row["movement_groups"] = ",".join(sorted(set(subset.gesture_group.dropna().astype(str)))) if not subset.empty else ""
            row["movement_kinds"] = ",".join(subset.kind.astype(str).tolist()) if not subset.empty else ""
        rows.append(row)
    result = pd.DataFrame(rows)

    metrics: dict[str, Any] = {}
    lab = labels.copy()
    lab["truth"] = lab.label.astype(str).str.lower().map(
        lambda text: "open" if "open" in text else ("closed" if "clos" in text else None)
    )
    lab = lab.dropna(subset=["truth"])
    if not lab.empty and not eye_windows_df.empty:
        pairs: list[tuple[pd.Series, str]] = []
        for _, window in eye_windows_df.iterrows():
            for _, label_row in lab.iterrows():
                if window.t0 >= label_row.start_s + args.margin and window.t1 <= label_row.end_s - args.margin:
                    pairs.append((window, str(label_row.truth)))
        known = [(window, truth) for window, truth in pairs if window.guess != "unknown"]
        if known:
            truth = np.asarray([value for _, value in known])
            pred = np.asarray(["open" if window.guess == "open_likely" else "closed" for window, _ in known])
            majority = max(float(np.mean(truth == "open")), float(np.mean(truth == "closed")))
            metrics["eye_state"] = {
                "windows_in_labelled_blocks": int(len(pairs)),
                "windows_decided": int(len(known)),
                "abstained": int(len(pairs) - len(known)),
                "accuracy": float(np.mean(truth == pred)),
                "majority_baseline": majority,
                "confusion": {
                    f"truth_{t}_pred_{p}": int(np.sum((truth == t) & (pred == p)))
                    for t in ("open", "closed") for p in ("open", "closed")
                },
            }
            open_blinks = [int(w.blinks) for w, y in known if y == "open"]
            closed_blinks = [int(w.blinks) for w, y in known if y == "closed"]
            if open_blinks and closed_blinks:
                metrics["eye_state"]["auc_blink_count_open_gt_closed"] = float(
                    mannwhitneyu(open_blinks, closed_blinks, alternative="two-sided").statistic
                    / (len(open_blinks) * len(closed_blinks))
                )
        for k in (1, 2):
            clean_col, feat_col = f"clean{k}", f"alpha_db{k}"
            if clean_col not in wf or feat_col not in wf:
                continue
            closed_values: list[float] = []
            open_values: list[float] = []
            for _, window in wf.iterrows():
                if not bool(window.get(clean_col, False)) or not np.isfinite(window.get(feat_col, np.nan)):
                    continue
                for _, label_row in lab.iterrows():
                    if window.t0 >= label_row.start_s + args.margin and window.t1 <= label_row.end_s - args.margin:
                        (closed_values if label_row.truth == "closed" else open_values).append(float(window[feat_col]))
            if closed_values and open_values:
                metrics.setdefault("alpha", {})[f"ch{k}"] = {
                    "n_closed": len(closed_values), "n_open": len(open_values),
                    "median_db_closed": float(np.median(closed_values)),
                    "median_db_open": float(np.median(open_values)),
                    "auc_closed_gt_open": float(
                        mannwhitneyu(closed_values, open_values, alternative="two-sided").statistic
                        / (len(closed_values) * len(open_values))
                    ),
                }
    return result, metrics


# --------------------------------------------------------------------------- plotting
def make_plot(path: Path, report: dict[str, Any], args: argparse.Namespace) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(7, 1, figsize=(17, 21), sharex=True)
    end = float(report["duration_s"])
    wf, blinks, emg_series = report["_wf"], report["_blinks"], report["_emg"]
    acc_events, pulse, resp = report["_acc"], report["_pulse"], report["_resp"]
    arrs = report["_arrs"]
    hz = int(arrs["hz"])

    for k, y, color in ((1, 1.0, "tab:blue"), (2, 0.0, "tab:orange")):
        for a, b in runs(arrs[k]):
            ax[0].broken_barh([(a / hz, (b - a) / hz)], (y, 0.8), color=color)
    ax[0].set_yticks([0.4, 1.4])
    ax[0].set_yticklabels(["ch2 usable", "ch1 usable"])
    ax[0].set_title("EEG usable time (blank = invalid / gap / disconnected)")

    for k, color in ((1, "tab:blue"), (2, "tab:orange")):
        col = f"sd{k}"
        if col in wf:
            mask = pd.to_numeric(wf[col], errors="coerce") > 0
            ax[1].semilogy(wf.loc[mask, "tc"], wf.loc[mask, col], ".", ms=3, color=color, label=f"ch{k}")
    ax[1].axhline(args.artifact_uv, color="gray", ls=":")
    ax[1].set_ylabel("1-40 Hz std (uV)")
    ax[1].legend(loc="upper right")

    if not blinks.empty:
        ax[2].vlines(blinks.t, 0, np.clip(blinks.amp_uv, 0, 600), color="k", lw=1)
        rate_times = np.arange(15, max(15, end - 15), 5)
        if len(rate_times):
            rates = [60.0 * ((blinks.t >= t - 15) & (blinks.t < t + 15)).sum() / 30.0 for t in rate_times]
            ax2 = ax[2].twinx()
            ax2.plot(rate_times, rates, color="tab:red")
            ax2.set_ylabel("blinks/min (30 s)", color="tab:red")
    ax[2].set_ylabel("blink amplitude (uV)")

    for k, color in ((1, "tab:blue"), (2, "tab:orange")):
        col = f"alpha_db{k}"
        if col in wf and f"clean{k}" in wf:
            mask = wf[f"clean{k}"].fillna(False).astype(bool) & wf[col].notna()
            ax[3].plot(wf.loc[mask, "tc"], wf.loc[mask, col], ".-", ms=3, lw=0.5, color=color, label=f"ch{k}")
    ax[3].set_ylabel("alpha over 1/f fit (dB)")
    ax[3].legend(loc="upper right")
    for interval in report["_eye_iv"]:
        color = "tab:green" if interval["state"] == "open_likely" else "tab:purple"
        ax[3].axvspan(interval["t0"], interval["t1"], color=color, alpha=0.12)

    if not emg_series.empty:
        if "emg1" in emg_series:
            ax[4].semilogy(emg_series.t, emg_series.emg1, lw=0.6, label="ch1")
        if "emg2" in emg_series:
            ax[4].semilogy(emg_series.t, emg_series.emg2, lw=0.6, label="ch2")
    for _, event in report["_musc"].iterrows():
        ax[4].axvspan(event.t_start, event.t_end, color="tab:red", alpha=0.25)
    ax[4].set_ylabel("30-90 Hz std (uV)")
    ax[4].legend(loc="upper right")

    for times, deviations in report["_acc_series"]:
        ax[5].plot(times, deviations, lw=0.7, color="k")
    color_map = {"small_movement": "tab:green", "large_movement": "tab:orange", "band_handling": "tab:red"}
    for _, event in acc_events.iterrows():
        ax[5].axvspan(event.t_start, event.t_end, color=color_map.get(event.kind, "gray"), alpha=0.3)
        if "gesture_group" in event and pd.notna(event.gesture_group):
            ax[5].text(event.t_start, 0.95, event.gesture_group, transform=ax[5].get_xaxis_transform(), fontsize=7, va="top")
    ax[5].set_ylabel("ACC deviation (raw counts)")

    if not pulse.empty:
        ax[6].plot(pulse.t, pulse.bpm, ".-", ms=3, lw=0.6, label="pulse bpm")
        ax[6].set_ylabel("bpm")
    if not resp.empty:
        ax7 = ax[6].twinx()
        ax7.plot(resp.t, resp.resp_breaths_per_min, "r.", label="respiration peak")
        ax7.set_ylabel("resp. peak (breaths/min)", color="r")
    ax[6].set_xlabel("session time (s)")

    for axis in ax:
        axis.grid(alpha=0.3)
        for disconnect in report["connection"]["disconnects"]:
            if "t_end" in disconnect:
                axis.axvspan(disconnect["t_start"], disconnect["t_end"], color="gray", alpha=0.25)
        for marker in report["connection"]["markers"]:
            axis.axvline(marker["t"], color="m", lw=0.8)
    if report.get("_labels") is not None:
        for _, label in report["_labels"].iterrows():
            ax[0].axvspan(label.start_s, label.end_s, color="gold", alpha=0.2)
            ax[0].text(label.start_s, 1.9, str(label.label), fontsize=7, va="bottom")
    ax[0].set_xlim(0, max(end, 1.0))
    plt.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Blind feature extraction for a Link Band 2.0 session")
    parser.add_argument("session")
    parser.add_argument("--out", default=None)
    parser.add_argument("--labels", default=None, help="CSV: start_s,end_s,label[,count] in session seconds")
    parser.add_argument("--win", type=float, default=4.0, help="EEG spectral window (seconds)")
    parser.add_argument("--step", type=float, default=2.0, help="EEG feature step (seconds)")
    parser.add_argument("--max-repair-ms", type=float, default=40.0, help="Interpolate gaps no longer than this approximate duration")
    parser.add_argument("--glitch-uv", type=float, default=8000.0, help="Single-sample EEG step threshold")
    parser.add_argument("--artifact-uv", type=float, default=60.0, help="1-40 Hz standard deviation clean-window threshold")
    parser.add_argument("--blink-uv", type=float, default=70.0)
    parser.add_argument("--emg-ratio", type=float, default=4.0)
    parser.add_argument("--emg-abs", type=float, default=2.0)
    parser.add_argument("--emg-min-s", type=float, default=1.0)
    parser.add_argument("--acc-thr", type=float, default=768.0, help="ACC deviation threshold in raw counts")
    parser.add_argument("--eye-win", type=float, default=15.0)
    parser.add_argument("--eye-step", type=float, default=5.0)
    parser.add_argument("--eye-min-s", type=float, default=20.0)
    parser.add_argument("--tol", type=float, default=3.0, help="Label event-matching tolerance in seconds")
    parser.add_argument("--margin", type=float, default=3.0, help="Ignore this many seconds at label block edges")
    parser.add_argument("--tz", default="Asia/Baku")
    parser.add_argument("--no-plot", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.win <= 0 or args.step <= 0 or args.eye_win <= 0 or args.eye_step <= 0:
        raise SystemExit("error: window and step durations must be positive")
    if args.max_repair_ms < 0 or args.emg_min_s < 0 or args.eye_min_s < 0:
        raise SystemExit("error: duration thresholds cannot be negative")

    session_dir = Path(args.session)
    output_dir = Path(args.out) if args.out else session_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    meta, events, streams_raw, T0 = load_session(session_dir)

    report: dict[str, Any] = {
        "session": meta.get("session_name", session_dir.name),
        "started_at": meta.get("started_at"),
    }
    stream_info: dict[str, Any] = {}
    nominal = {"eeg": FS, "ppg": PPG_FS, "acc": ACC_FS}
    streams: dict[str, pd.DataFrame | None] = {"eeg": None, "ppg": None, "acc": None}
    for stream_name in ("eeg", "ppg", "acc"):
        frame = streams_raw.get(stream_name)
        if frame is not None:
            streams[stream_name], stream_info[stream_name] = stream_timeline(frame, T0, nominal[stream_name], stream_name)
    report["streams"] = stream_info

    eeg = streams["eeg"]
    if eeg is None or eeg.empty:
        raise SystemExit("error: no usable EEG rows after clock reconstruction")
    stream_ends = [info["last_t"] for info in stream_info.values() if np.isfinite(info.get("last_t", np.nan))]
    measured_end = max(stream_ends) if stream_ends else 0.0
    meta_duration = pd.to_numeric(pd.Series([meta.get("duration_s")]), errors="coerce").iloc[0]
    duration = max(float(meta_duration), measured_end) if pd.notna(meta_duration) and float(meta_duration) > 0 else measured_end
    report["duration_s"] = float(max(duration, 0.0))

    segs = prep_eeg(eeg, args)
    if not segs:
        raise SystemExit("error: no EEG segment longer than four seconds after clock reconstruction")
    arrays = session_arrays(segs, report["duration_s"])
    cover_s = float(arrays["cover"].sum() / arrays["hz"])
    quality = {
        "recorded_s": cover_s,
        "repaired_samples": int(sum(segment["repaired"] for segment in segs)),
        "usable_any_s": float(arrays["any"].sum() / arrays["hz"]),
        "usable_both_s": float(arrays["both"].sum() / arrays["hz"]),
        "usable_ch1_s": float(arrays[1].sum() / arrays["hz"]),
        "usable_ch2_s": float(arrays[2].sum() / arrays["hz"]),
    }
    for key, source in (("usable_both", "both"), ("usable_ch1", 1), ("usable_ch2", 2)):
        quality[f"{key}_pct_of_session"] = round(100.0 * arrays[source].sum() / arrays["hz"] / max(report["duration_s"], 1e-9), 1)
    report["eeg_quality"] = quality

    invalid_intervals: list[dict[str, Any]] = []
    for segment in segs:
        for channel in (1, 2):
            codes = segment["reason"][channel]
            for a, b in runs(codes > 0):
                if (b - a) / FS < 1.0:
                    continue
                counts = np.bincount(codes[a:b].astype(int), minlength=max(REASONS) + 1)
                reason_code = int(np.argmax(counts[1:]) + 1) if counts[1:].sum() else 0
                invalid_intervals.append({
                    "channel": channel, "t_start": float(segment["t"][a]),
                    "t_end": float(segment["t"][b - 1]), "reason": REASONS.get(reason_code, "unknown"),
                })
    report["eeg_invalid_intervals"] = invalid_intervals

    wf = eeg_windows(segs, args)
    blinks = detect_blinks(segs, args)
    muscles, emg_series = detect_muscle(segs, args)

    acc_stream = streams["acc"]
    if acc_stream is not None and not acc_stream.empty:
        acc_events, acc_series, acc_info = detect_acc(acc_stream, stream_info["acc"]["effective_rate_hz"], args)
    else:
        acc_events, acc_series, acc_info = empty_frame(ACC_EVENT_COLUMNS), [], {}

    ppg_stream = streams["ppg"]
    if ppg_stream is not None and not ppg_stream.empty:
        beats, pulse, resp, ppg_ac, ppg_info = analyze_ppg(ppg_stream, stream_info["ppg"]["effective_rate_hz"], args)
    else:
        beats, pulse, resp, ppg_ac = empty_frame(PULSE_COLUMNS), empty_frame(PULSE_RATE_COLUMNS), empty_frame(RESP_COLUMNS), empty_frame(["t", "ac_ir"])
        ppg_info = {"ok": False, "reason": "no PPG stream"}

    eye_df, eye_intervals = eye_windows(blinks, arrays, acc_events, muscles, wf, args)
    connection = connection_summary(events, T0)
    report["connection"] = connection

    # Event timeline. Always provide columns even when no events were detected.
    timeline_rows: list[dict[str, Any]] = []
    for disconnect in connection["disconnects"]:
        timeline_rows.append({
            "t_start": disconnect["t_start"], "t_end": disconnect.get("t_end", np.nan),
            "type": "disconnect",
            "detail": f"real downtime {disconnect.get('downtime_s', float('nan')):.1f}s (logged {disconnect.get('logged_downtime_s')})",
        })
    for invalid in invalid_intervals:
        timeline_rows.append({
            "t_start": invalid["t_start"], "t_end": invalid["t_end"], "type": "eeg_unusable",
            "detail": f"ch{invalid['channel']} {invalid['reason']}",
        })
    for _, blink in blinks.iterrows():
        timeline_rows.append({
            "t_start": blink.t, "t_end": blink.t, "type": "blink",
            "detail": f"{blink.amp_uv:.0f}uV {blink.width_ms:.0f}ms {blink['mode']}",
        })
    for _, event in muscles.iterrows():
        ratio_values = [event.get("peak_ratio_ch1", np.nan), event.get("peak_ratio_ch2", np.nan)]
        max_ratio = max([float(v) for v in ratio_values if pd.notna(v)] or [0.0])
        timeline_rows.append({
            "t_start": event.t_start, "t_end": event.t_end, "type": "muscle_burst",
            "detail": f"ch{event.channels or '?'} x{max_ratio:.0f}",
        })
    for _, event in acc_events.iterrows():
        timeline_rows.append({
            "t_start": event.t_start, "t_end": event.t_end, "type": event.kind,
            "detail": f"{event.gesture_group} peak {event.peak_dev:.0f} ({event.peak_g_frac:.2f} g-frac) axis {event.dominant_axis}, tilt {event.tilt_deg:.0f}deg hint {event.rot_axis_hint}",
        })
    for interval in eye_intervals:
        timeline_rows.append({
            "t_start": interval["t0"], "t_end": interval["t1"], "type": interval["state"],
            "detail": f"{interval['blinks_per_min']:.1f} blinks/min",
        })
    for marker in connection["markers"]:
        timeline_rows.append({"t_start": marker["t"], "t_end": marker["t"], "type": "marker", "detail": marker["text"]})
    TL = pd.DataFrame(timeline_rows, columns=["t_start", "t_end", "type", "detail"])
    if not TL.empty:
        TL = TL.sort_values("t_start", kind="stable").reset_index(drop=True)

    # Add wall-clock display only when metadata timestamp can be interpreted.
    started_at = meta.get("started_at")
    if started_at and not TL.empty:
        try:
            stamp = pd.Timestamp(started_at)
            if stamp.tzinfo is None:
                warnings.warn("session.json started_at has no timezone; interpreting it as UTC for wall_local")
                stamp = stamp.tz_localize("UTC")
            TL["wall_local"] = [
                (stamp + pd.to_timedelta(float(seconds), unit="s")).tz_convert(args.tz).strftime("%H:%M:%S")
                if pd.notna(seconds) else ""
                for seconds in TL.t_start
            ]
        except Exception as exc:
            warnings.warn(f"Could not compute wall_local timestamps: {exc}")

    TL.to_csv(output_dir / "timeline.csv", index=False)
    wf.to_csv(output_dir / "windows_eeg.csv", index=False)
    eye_df.to_csv(output_dir / "windows_eye.csv", index=False)
    beats.to_csv(output_dir / "pulse.csv", index=False)             # beat time + IBI
    pulse.to_csv(output_dir / "pulse_windows.csv", index=False)     # 10-second pulse estimates
    resp.to_csv(output_dir / "respiration.csv", index=False)
    ppg_ac.to_csv(output_dir / "ppg_ac.csv", index=False)

    blink_count = int(len(blinks))
    blink_rate = float(60.0 * blink_count / max(quality["usable_any_s"], 1.0))
    report["blinks"] = {"count": blink_count, "per_min_when_usable": blink_rate}
    report["muscle_bursts"] = int(len(muscles))
    report["movements"] = {
        kind: int((acc_events.kind == kind).sum()) for kind in ("small_movement", "large_movement", "band_handling")
    } if not acc_events.empty else {}
    report["movement_groups"] = acc_events.groupby("gesture_group").size().to_dict() if not acc_events.empty else {}
    report["acc"] = acc_info
    report["eye_intervals"] = eye_intervals
    # Merge dictionaries without duplicate-key errors. ppg_info's 'ok' is
    # diagnostic availability; pulse['ok'] reflects whether pulse windows exist.
    report["pulse"] = {
        **ppg_info,
        "ok": bool(not pulse.empty),
        "median_bpm": float(pulse.bpm.median()) if not pulse.empty else None,
        "min_bpm": float(pulse.bpm.min()) if not pulse.empty else None,
        "max_bpm": float(pulse.bpm.max()) if not pulse.empty else None,
        "paced_like_windows": int(resp.paced_like.sum()) if not resp.empty else 0,
        "note": "PPG is approximately 50 Hz: IBI resolution is roughly 20 ms; RMSSD/SDNN are coarse estimates. Treat pulse rate and respiration peak as exploratory.",
    }

    report["labels"] = None
    labels = None
    label_result = None
    if args.labels:
        labels = read_labels(Path(args.labels))
        label_result, metrics = label_report(labels, blinks, acc_events, muscles, eye_df, wf, args)
        label_result.to_csv(output_dir / "labels_report.csv", index=False)
        report["labels"] = {"path": str(args.labels), "eval": metrics}

    # Warnings are deliberately conservative: none of these detectors proves an action.
    warning_list: list[str] = []
    if quality["usable_both_pct_of_session"] < 70:
        warning_list.append(f"Only {quality['usable_both_pct_of_session']}% of the session has both EEG channels usable.")
    for channel in (1, 2):
        early = [item for item in invalid_intervals if item["channel"] == channel and item["t_start"] < 120 and item["reason"] in ("rail", "flat")]
        for item in early:
            warning_list.append(f"ch{channel} stuck/flat ({item['reason']}) from {fmt(item['t_start'])} to {fmt(item['t_end'])}: not usable EEG.")
    if connection["disconnects"]:
        warning_list.append(f"{len(connection['disconnects'])} disconnect event(s) recorded.")
    for stream_name, stream_data in stream_info.items():
        if stream_data.get("loss_pct", 0) > 1:
            warning_list.append(f"{stream_name}: approximately {stream_data['loss_pct']}% estimated packet samples missing (clear gaps only).")
    if UV_PER_LSB == 0.04006426017255706:
        warning_list.append("EEG microvolt conversion is copied from the vendor formula and has not been independently calibrated.")
    report["warnings"] = warning_list

    # Human-readable summary.
    lines = [
        f"# Session analysis: {report['session']}", "",
        f"Duration {report['duration_s']:.1f} s. Times are session seconds (m:ss), aligned to host monotonic time.", "",
        "## Data quality", "",
    ]
    for stream_name in ("eeg", "ppg", "acc"):
        if stream_name in stream_info:
            item = stream_info[stream_name]
            lines.append(
                f"- **{stream_name}**: {item['samples']} samples, effective rate {item['effective_rate_hz']} Hz, "
                f"{item['segments']} segment(s), {item['clear_gaps']} clear packet gap(s), ~{item['loss_pct']}% estimated lost."
            )
    lines.append(
        f"- EEG usable: both channels {quality['usable_both_s']:.1f} s ({quality['usable_both_pct_of_session']}%), "
        f"ch1 {quality['usable_ch1_pct_of_session']}%, ch2 {quality['usable_ch2_pct_of_session']}% of session; "
        f"{quality['repaired_samples']} grid samples interpolated across short gaps."
    )
    for warning in warning_list:
        lines.append(f"- WARNING: {warning}")
    lines += ["", "## Connection", ""]
    if connection["disconnects"]:
        for disconnect in connection["disconnects"]:
            downtime = disconnect.get("downtime_s")
            downtime_text = f"{downtime:.1f} s" if downtime is not None else "not closed by a reconnect event"
            lines.append(f"- Disconnect at {fmt(disconnect['t_start'])}: real downtime {downtime_text} (logged {disconnect.get('logged_downtime_s')}).")
    else:
        lines.append("- No disconnect events recorded.")
    lines += ["", "## Blinks and eye-state candidates", "", f"- {blink_count} blink-like events ({blink_rate:.1f}/min over estimated usable time)."]
    for interval in eye_intervals:
        lines.append(
            f"- {fmt(interval['t0'])}-{fmt(interval['t1'])}: **{interval['state']}** "
            f"({interval['blinks_per_min']:.1f} blinks/min; alpha dB ch1 {interval.get('alpha_db1', np.nan):.1f}, "
            f"ch2 {interval.get('alpha_db2', np.nan):.1f})."
        )
    lines.append("- `closed_likely` means a long blink-free interval; it does not prove eyes were closed. It may also represent a fixed stare.")
    lines += ["", "## Muscle bursts (30-90 Hz)", ""]
    if not muscles.empty:
        for _, event in muscles.iterrows():
            lines.append(f"- {fmt(event.t_start)}-{fmt(event.t_end)}: channels {event.channels or '?'}")
    else:
        lines.append("- None detected.")
    lines += ["", "## Movements (accelerometer)", ""]
    if not acc_events.empty:
        lines.append(f"- Gravity-dominant axis `{acc_info.get('gravity_axis', '?')}`; movement groups: {report['movement_groups']}")
        for _, event in acc_events.iterrows():
            lines.append(
                f"- {fmt(event.t_start)}-{fmt(event.t_end)}: {event.kind} {event.gesture_group}, "
                f"peak {event.peak_dev:.0f} counts, main axis {event.dominant_axis}, tilt estimate {event.tilt_deg:.0f} deg."
            )
    else:
        lines.append("- None detected.")
    lines += ["", "## Pulse", ""]
    if not pulse.empty:
        p = report["pulse"]
        ratio_value = p.get("red_vs_ir_ac_ratio")
        ratio_text = f"{float(ratio_value):.2f}" if ratio_value is not None and np.isfinite(ratio_value) else "unavailable"
        lines.append(f"- Pulse estimate: median {p['median_bpm']:.1f} bpm (range {p['min_bpm']:.1f}-{p['max_bpm']:.1f}); red/IR AC ratio {ratio_text}.")
        lines.append(f"- Paced-breathing-like candidate windows (0.07-0.13 Hz): {p['paced_like_windows']}.")
        if not resp.empty:
            lines.append(f"- Median respiration spectral peak: {resp.resp_breaths_per_min.median():.1f} breaths/min.")
        lines.append(f"- {p['note']}")
    else:
        lines.append(f"- No usable pulse windows. Reason: {report['pulse'].get('reason', 'not available')}.")
    if report["labels"] is not None:
        lines += ["", "## Validation against labels.csv", "", "```json", json.dumps(json_safe(report["labels"]["eval"]), indent=2, allow_nan=False), "```", "", "See labels_report.csv for per-label detection counts."]
    lines += [
        "", "## Caveats", "",
        "- All detections are heuristic signal candidates, not validated classifiers or medical measurements.",
        "- Blink-free intervals do not prove eye closure; open/closed candidate labels are intentionally conservative.",
        "- EEG microvolt scale comes from the vendor conversion formula and needs calibration against a known signal.",
        "- ACC alone cannot prove that the band was removed, replaced, or deliberately handled.",
        "- PPG-derived IBI variability is low-resolution at approximately 50 Hz and should be treated as exploratory.",
        "- Manually timed labels are approximate; --tol expands event matching and --margin excludes block edges.",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")

    # Strict JSON: recursively replace NaN/Inf with null before serialization.
    json_report = json_safe(report)
    (output_dir / "report.json").write_text(json.dumps(json_report, indent=2, allow_nan=False) + "\n")

    if not args.no_plot:
        plot_report = dict(report)
        plot_report.update({
            "_wf": wf, "_blinks": blinks, "_emg": emg_series,
            "_acc": acc_events, "_pulse": pulse, "_resp": resp,
            "_arrs": arrays, "_eye_iv": eye_intervals,
            "_musc": muscles, "_acc_series": acc_series, "_labels": labels,
        })
        make_plot(output_dir / "overview.png", plot_report, args)

    print("\n".join(lines))
    print(f"\nWrote results to: {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, pd.errors.ParserError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)