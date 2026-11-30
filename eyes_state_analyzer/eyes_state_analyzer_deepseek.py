#!/usr/bin/env python3
"""
Link Band session analyzer (rewritten from scratch).

Reads a session directory (eeg.csv, ppg.csv, acc.csv, events.jsonl, session.json)
and optionally labels.csv (start_s,end_s,label,kind). Produces timeline.csv,
windows.csv, report.json, report.md and overview.png.

Usage:
    python linkband_analyzer.py SESSION_DIR [--labels labels.csv] [--out OUT_DIR]
                                             [--config cfg.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch, find_peaks

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ constants
EEG_UV_PER_LSB = 0.04006426017255706
DEV_HZ = 32768.0
CLIP_RAW = 8_388_607

DEFAULT_CONFIG = {
    "eeg_uv_per_lsb": EEG_UV_PER_LSB,
    "dev_clock_hz": DEV_HZ,
    "max_host_gap_s": 3.0,
    "window_s": 4.0,
    "step_s": 1.0,
    # quality
    "flat_std_uv": 0.5,
    "flat_win_s": 0.1,
    "glitch_uv": 8000.0,             # 8 mV
    "glitch_dilate_s": 0.3,
    "settle_slope_uv_per_s": 100.0,
    "settle_win_s": 1.0,
    "settle_dilate_s": 1.0,
    # blinks
    "blink_band_hz": (0.5, 8.0),
    "blink_prom_uv": 80.0,
    "blink_width_s": (0.04, 0.60),
    "blink_match_tol_s": 0.02,
    # ACC
    "acc_roll_s": 2.0,
    "acc_step_raw": 768,             # 3 * 256
    "acc_giant_raw": 3000,
    "band_removed_stuck_s": 0.5,     # stuck EEG duration to qualify
    "band_removed_horizon_s": 3.0,
    # muscle
    "muscle_band_hz": (30.0, 90.0),
    "muscle_min_s": 1.0,
    "muscle_mad_mult": 6.0,
    # bands
    "alpha_band_hz": (8.0, 13.0),
    "beta_band_hz": (13.0, 30.0),
    "total_band_hz": (1.0, 40.0),
    # eye state
    "closed_alpha_rel": 0.25,
    "closed_alpha_over_1f": 1.30,
    "open_alpha_rel": 0.15,
    "open_alpha_over_1f": 1.05,
    # block
    "default_block_s": 30.0,
}


# ----------------------------------------------------------------------- IO
def load_session(path: Path):
    required = ["eeg.csv", "acc.csv", "session.json"]
    missing = [n for n in required if not (path / n).exists()]
    if missing:
        raise FileNotFoundError(f"missing session files: {missing}")
    meta = json.loads((path / "session.json").read_text())
    eeg = pd.read_csv(path / "eeg.csv")
    acc = pd.read_csv(path / "acc.csv")
    events = []
    evp = path / "events.jsonl"
    if evp.exists():
        for line in evp.read_text().splitlines():
            if line.strip():
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    labels = None
    for name in ("labels.csv",):
        p = path / name
        if p.exists():
            labels = pd.read_csv(p)
    return meta, eeg, acc, events, labels


def _ensure_raw(df, channels):
    for ch in channels:
        raw = f"{ch}_raw"
        uv = f"{ch}_uv"
        if raw not in df.columns:
            if uv in df.columns:
                df[raw] = df[uv] / EEG_UV_PER_LSB
            else:
                raise KeyError(f"missing {raw}/{uv} column")
    return df


# -------------------------------------------------------------------- clock
def build_device_times(df: pd.DataFrame) -> np.ndarray:
    """
    Per-sample device-clock time (seconds) derived from dev_ts_raw at 32768 Hz.

    dev_ts_raw is constant within a packet. Within a packet we linearly
    distribute samples over the packet's device-clock duration. The last
    packet uses the median duration of all preceding packets.
    """
    n = len(df)
    if n == 0:
        return np.array([], dtype=float)
    dev = df["dev_ts_raw"].to_numpy(dtype=np.int64)
    pkt = df["packet_index"].to_numpy(dtype=np.int64)
    if "packet_index" not in df.columns:
        pkt = np.zeros(n, dtype=np.int64)

    change = np.r_[True, pkt[1:] != pkt[:-1]]
    starts = np.where(change)[0].tolist() + [n]
    n_pkts = len(starts) - 1
    pkt_dev = np.array([dev[starts[i]] for i in range(n_pkts)], dtype=np.int64)
    pkt_n = np.array([starts[i + 1] - starts[i] for i in range(n_pkts)])
    pkt_dur = np.zeros(n_pkts, dtype=float)
    if n_pkts > 1:
        deltas = np.diff(pkt_dev) / DEV_HZ
        deltas = np.where(deltas > 0, deltas, np.nan)
        med = float(np.nanmedian(deltas)) if np.isfinite(deltas).any() else 0.0
        for i in range(n_pkts - 1):
            pkt_dur[i] = deltas[i] if np.isfinite(deltas[i]) else med
        pkt_dur[-1] = med

    dev_t = np.empty(n, dtype=float)
    for i in range(n_pkts):
        s, e = starts[i], starts[i + 1]
        pn = e - s
        base = pkt_dev[i] / DEV_HZ
        if pn > 1 and pkt_dur[i] > 0:
            dev_t[s:e] = base + (np.arange(pn) / pn) * pkt_dur[i]
        else:
            dev_t[s:e] = base
    return dev_t


def segment_stream(dev_t: np.ndarray, host_t: np.ndarray, max_host_gap: float):
    """Split where device clock goes backwards or host gap > max_host_gap."""
    n = len(dev_t)
    if n == 0:
        return []
    dev_back = np.r_[False, np.diff(dev_t) < -1e-6]
    host_gap = np.r_[False, np.diff(host_t) > max_host_gap]
    cuts = np.where(dev_back | host_gap)[0]
    bounds = np.r_[0, cuts, n]
    return [(int(bounds[i]), int(bounds[i + 1]))
            for i in range(len(bounds) - 1) if bounds[i + 1] > bounds[i]]


def session_times(dev_t: np.ndarray, host_t: np.ndarray, segments):
    st = np.full(len(dev_t), np.nan)
    offsets = []
    for s, e in segments:
        off = float(np.median(host_t[s:e] - dev_t[s:e]))
        st[s:e] = dev_t[s:e] + off
        offsets.append(off)
    return st, offsets


def measure_rate_hz(dev_t: np.ndarray) -> float | None:
    if len(dev_t) < 2:
        return None
    dt = np.diff(dev_t)
    valid = (dt > 1e-6) & (dt < 1.0)
    if valid.sum() < 2:
        return None
    return 1.0 / float(np.median(dt[valid]))


# ---------------------------------------------------------------- quality
def rolling_std(x, win):
    return pd.Series(x).rolling(win, center=True, min_periods=1).std().to_numpy()


def quality_flags(sig_uv: np.ndarray, raw: np.ndarray, fs: float, cfg: dict):
    n = len(sig_uv)
    masks = {k: np.zeros(n, dtype=bool) for k in ("stuck", "flat", "glitch", "settling")}
    if n == 0:
        return masks, masks["stuck"]

    # 1) stuck at max/min
    masks["stuck"] = np.abs(raw) >= CLIP_RAW - 1

    # 2) flat: rolling std below threshold
    win = max(3, int(cfg["flat_win_s"] * fs))
    if n >= win:
        std = rolling_std(sig_uv, win)
        masks["flat"] = np.nan_to_num(std, nan=0.0) < cfg["flat_std_uv"]

    # 3) step glitches (> threshold |diff| in one sample), dilated
    if n > 1:
        d = np.abs(np.diff(sig_uv, prepend=sig_uv[0]))
        g = d > cfg["glitch_uv"]
        if g.any():
            dil = max(1, int(cfg["glitch_dilate_s"] * fs))
            if dil > 1:
                k = np.ones(2 * dil + 1)
                g = np.convolve(g.astype(float), k, mode="same") > 0
            masks["glitch"] = g

    # 4) settling: large DC slope of rolling mean
    win = max(3, int(cfg["settle_win_s"] * fs))
    if n >= 2 * win:
        rm = pd.Series(sig_uv).rolling(win, center=True, min_periods=1).mean().to_numpy()
        slope = np.abs(np.gradient(rm, 1.0 / fs))
        s_mask = slope > cfg["settle_slope_uv_per_s"]
        if s_mask.any():
            dil = max(1, int(cfg["settle_dilate_s"] * fs))
            if dil > 1:
                k = np.ones(2 * dil + 1)
                s_mask = np.convolve(s_mask.astype(float), k, mode="same") > 0
        masks["settling"] = s_mask

    combined = (masks["stuck"] | masks["flat"] |
                masks["glitch"] | masks["settling"])
    return masks, combined


def mask_to_intervals(mask: np.ndarray, min_len: int = 1):
    if len(mask) == 0 or not mask.any():
        return []
    change = np.r_[True, mask[1:] != mask[:-1]]
    bounds = np.r_[np.where(change)[0], len(mask)]
    out = []
    for i in range(len(bounds) - 1):
        s, e = int(bounds[i]), int(bounds[i + 1])
        if mask[s] and (e - s) >= min_len:
            out.append((s, e))
    return out


# ------------------------------------------------------------- detectors
def detect_blinks(ch1_uv, ch2_uv, fs, st, cfg):
    """Blinks: 0.5-8 Hz, both channels same polarity, prom ≥ 80 µV, 40-600 ms."""
    sos = butter(4, cfg["blink_band_hz"], btype="bandpass", fs=fs, output="sos")
    b1 = sosfiltfilt(sos, ch1_uv)
    b2 = sosfiltfilt(sos, ch2_uv)
    prom = cfg["blink_prom_uv"]
    min_w = int(cfg["blink_width_s"][0] * fs)
    max_w = int(cfg["blink_width_s"][1] * fs)

    def peaks_for(x):
        out = []
        for sign in (+1, -1):
            p, pr = find_peaks(sign * x, prominence=prom, width=(min_w, max_w))
            for pi, pri, wi in zip(p, pr["prominences"], pr["widths"]):
                out.append((int(pi), sign, float(pri), float(wi)))
        return out

    p1, p2 = peaks_for(b1), peaks_for(b2)
    tol = int(cfg["blink_match_tol_s"] * fs)
    used2 = set()
    events = []
    for i1, s1, pr1, w1 in p1:
        best = None
        for j, (i2, s2, pr2, w2) in enumerate(p2):
            if j in used2 or s1 != s2:
                continue
            if abs(i1 - i2) <= tol:
                # prefer higher prominence
                if best is None or pr2 > best[2]:
                    best = (j, i2, pr2, w2)
        if best is not None:
            j, i2, pr2, w2 = best
            used2.add(j)
            center = (i1 + i2) // 2
            width_s = max(0.04, min(0.6, (w1 + w2) / 2.0 / fs))
            size = max(pr1, pr2)
            half = int(width_s * fs / 2)
            s_idx = max(0, center - half)
            e_idx = min(len(st) - 1, center + half)
            events.append({
                "start_s": float(st[s_idx]),
                "end_s": float(st[e_idx]),
                "type": "blink",
                "channel": "both",
                "size": size,
                "confidence": float(min(1.0, size / (2 * prom))),
            })
    return events


def detect_acc(acc, acc_st, cfg):
    """Head/band movement: deviations of ≥ 3 raw steps (256) from 2-s rolling median."""
    axes = [c for c in ("x_raw", "y_raw", "z_raw") if c in acc.columns]
    n = len(acc)
    rate = measure_rate_hz(acc_st) or 30.0
    win = max(3, int(cfg["acc_roll_s"] * rate))
    events = []
    for ax in axes:
        sig = acc[ax].to_numpy(dtype=float)
        med = pd.Series(sig).rolling(win, center=True, min_periods=1).median().to_numpy()
        dev = sig - med
        mask = np.abs(dev) >= cfg["acc_step_raw"]
        for s, e in mask_to_intervals(mask, min_len=2):
            peak = float(np.max(np.abs(dev[s:e])))
            events.append({
                "start_s": float(acc_st[s]),
                "end_s": float(acc_st[e - 1]),
                "type": "acc_movement",
                "channel": ax.replace("_raw", ""),
                "size": peak,
                "confidence": float(min(1.0, peak / (3.0 * cfg["acc_step_raw"]))),
                "_rate_hz": rate,
            })
    return events, rate


def classify_band_removed(acc_events, eeg_masks, eeg_st, cfg):
    """Giant ACC events followed by stuck EEG → 'band_removed/put_on'."""
    eeg_stuck = eeg_masks["stuck"] | eeg_masks["flat"]
    out = []
    horizon = cfg["band_removed_horizon_s"]
    min_stuck = cfg["band_removed_stuck_s"]
    for ev in acc_events:
        if ev["size"] < cfg["acc_giant_raw"]:
            continue
        t0 = ev["end_s"]
        # window [t0, t0 + horizon] in session time
        sel = (eeg_st[s] if False else None)  # placeholder
        idx = np.where((eeg_st >= t0) & (eeg_st <= t0 + horizon))[0]
        if len(idx) == 0:
            continue
        stuck_dur = 0.0
        fs_est = 250.0
        if len(eeg_st) > 1:
            d = np.diff(eeg_st)
            d = d[(d > 1e-4) & (d < 1.0)]
            if len(d):
                fs_est = 1.0 / float(np.median(d))
        stuck_dur = float(eeg_stuck[idx].sum()) / fs_est
        if stuck_dur >= min_stuck:
            out.append({**ev, "type": "band_removed_or_put_on",
                        "size": ev["size"],
                        "confidence": 0.9})
    return out


def detect_muscle(ch1_uv, ch2_uv, fs, st, cfg):
    """Jaw/forehead muscle: 30-90 Hz bursts ≥ 1 s, glitch-flagged samples excluded."""
    sos = butter(4, cfg["muscle_band_hz"], btype="bandpass", fs=fs, output="sos")
    events = []
    for ch, sig in ((1, ch1_uv), (2, ch2_uv)):
        bp = sosfiltfilt(sos, sig)
        env_win = max(3, int(0.1 * fs))
        env = np.sqrt(pd.Series(bp ** 2).rolling(env_win, center=True, min_periods=1).mean().to_numpy())
        med = float(np.nanmedian(env))
        mad = float(np.nanmedian(np.abs(env - med)))
        thr = med + cfg["muscle_mad_mult"] * max(mad, 1.0)
        mask = env > thr
        min_len = int(cfg["muscle_min_s"] * fs)
        for s, e in mask_to_intervals(mask, min_len=min_len):
            peak = float(np.nanmax(env[s:e]))
            events.append({
                "start_s": float(st[s]),
                "end_s": float(st[e - 1]),
                "type": "muscle",
                "channel": f"ch{ch}",
                "size": peak,
                "confidence": float(min(1.0, peak / max(thr, 1e-9))),
            })
    return events


def detect_disconnects(log_events, eeg_st, acc_st, cfg):
    """Recompute real downtime from host/device gaps; compare to logged events."""
    logged = []
    for ev in log_events:
        typ = str(ev.get("type", "")).lower()
        if "disconnect" in typ or "gap" in typ or "reconnect" in typ:
            t = ev.get("ts") or ev.get("time") or ev.get("host_monotonic_ns")
            if t is not None:
                logged.append({"logged_ts": float(t), "type": typ})
    real = []
    for name, st in (("eeg", eeg_st), ("acc", acc_st)):
        if st is None or len(st) < 2:
            continue
        d = np.diff(st)
        for c in np.where(d > cfg["max_host_gap_s"])[0]:
            real.append({
                "start_s": float(st[c]),
                "end_s": float(st[c + 1]),
                "duration_s": float(st[c + 1] - st[c]),
                "stream": name,
                "type": "disconnect_gap",
                "channel": name,
                "size": float(st[c + 1] - st[c]),
                "confidence": 1.0,
            })
    return logged, real


# ------------------------------------------------------------- eye state
def per_channel_features(sig_uv, fs, cfg):
    n = len(sig_uv)
    if n < int(0.5 * fs):
        return {"alpha_power_uv2": np.nan, "total_power_uv2": np.nan,
                "relative_alpha": np.nan, "alpha_over_1f": np.nan}
    nperseg = min(n, int(2 * fs))
    f, pxx = welch(sig_uv, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    a0, a1 = cfg["alpha_band_hz"]
    t0, t1 = cfg["total_band_hz"]
    alpha_mask = (f >= a0) & (f < a1)
    total_mask = (f >= t0) & (f < t1)
    alpha = float(np.trapezoid(pxx[alpha_mask], f[alpha_mask])) if alpha_mask.sum() > 1 else np.nan
    total = float(np.trapezoid(pxx[total_mask], f[total_mask])) if total_mask.sum() > 1 else np.nan
    rel = alpha / total if (total and np.isfinite(total) and total > 0) else np.nan

    fit_mask = (f >= 1.0) & (f <= 40.0) & ~alpha_mask & (pxx > 0)
    a_over_1f = np.nan
    if fit_mask.sum() > 5:
        logf = np.log10(f[fit_mask])
        logp = np.log10(pxx[fit_mask])
        coef = np.polyfit(logf, logp, 1)
        af = f[alpha_mask]
        pred = 10 ** (coef[1] + coef[0] * np.log10(af))
        pred_power = float(np.trapezoid(pred, af)) if len(af) > 1 else np.nan
        if np.isfinite(pred_power) and pred_power > 0:
            a_over_1f = alpha / pred_power

    return {
        "alpha_power_uv2": alpha,
        "total_power_uv2": total,
        "relative_alpha": rel,
        "alpha_over_1f": a_over_1f,
    }


def classify_state(f1, f2, blink_rate, cfg):
    def one(f):
        if not (np.isfinite(f["relative_alpha"]) and np.isfinite(f["alpha_over_1f"])):
            return "unknown"
        if (f["relative_alpha"] > cfg["closed_alpha_rel"]
                and f["alpha_over_1f"] > cfg["closed_alpha_over_1f"]):
            return "closed"
        if (f["relative_alpha"] < cfg["open_alpha_rel"]
                and f["alpha_over_1f"] < cfg["open_alpha_over_1f"]):
            return "open"
        return "unknown"

    s1, s2 = one(f1), one(f2)
    evidence = {
        "ch1_relative_alpha": f1["relative_alpha"],
        "ch1_alpha_over_1f": f1["alpha_over_1f"],
        "ch2_relative_alpha": f2["relative_alpha"],
        "ch2_alpha_over_1f": f2["alpha_over_1f"],
        "blink_rate_per_min": blink_rate,
        "ch1_state": s1,
        "ch2_state": s2,
    }
    if s1 == "unknown" or s2 == "unknown":
        return "unknown", evidence
    if s1 == s2:
        return s1, evidence
    return "unknown", evidence


# ------------------------------------------------------------- windows
def build_window_rows(eeg, ch1_uv, ch2_uv, masks1, masks2, flags1, flags2,
                      eeg_st, fs, blinks, cfg):
    n = len(eeg)
    nwin = int(cfg["window_s"] * fs)
    nstep = int(cfg["step_s"] * fs)
    rows = []
    blink_times = np.array([b["start_s"] for b in blinks])
    for i in range(0, max(0, n - nwin + 1), nstep):
        s, e = i, i + nwin
        center = float(eeg_st[s + nwin // 2])
        ch1_flag = bool(flags1[s:e].any())
        ch2_flag = bool(flags2[s:e].any())

        f1 = per_channel_features(ch1_uv[s:e], fs, cfg) if not ch1_flag else \
            {"alpha_power_uv2": np.nan, "total_power_uv2": np.nan,
             "relative_alpha": np.nan, "alpha_over_1f": np.nan}
        f2 = per_channel_features(ch2_uv[s:e], fs, cfg) if not ch2_flag else \
            {"alpha_power_uv2": np.nan, "total_power_uv2": np.nan,
             "relative_alpha": np.nan, "alpha_over_1f": np.nan}

        t_lo, t_hi = float(eeg_st[s]), float(eeg_st[e - 1])
        dur_min = max((t_hi - t_lo) / 60.0, 1e-6)
        n_blinks = int(((blink_times >= t_lo) & (blink_times <= t_hi)).sum())
        blink_rate = n_blinks / dur_min

        if ch1_flag or ch2_flag:
            state = "unknown"
            evidence = {"reason": "flagged_channel_in_window",
                        "ch1_flag": ch1_flag, "ch2_flag": ch2_flag}
        else:
            state, evidence = classify_state(f1, f2, blink_rate, cfg)

        rows.append({
            "start_s": t_lo,
            "end_s": t_hi,
            "center_s": center,
            "ch1_relative_alpha": f1["relative_alpha"],
            "ch1_alpha_over_1f": f1["alpha_over_1f"],
            "ch1_alpha_power_uv2": f1["alpha_power_uv2"],
            "ch2_relative_alpha": f2["relative_alpha"],
            "ch2_alpha_over_1f": f2["alpha_over_1f"],
            "ch2_alpha_power_uv2": f2["alpha_power_uv2"],
            "blink_rate_per_min": blink_rate,
            "n_blinks_in_window": n_blinks,
            "ch1_valid": not ch1_flag,
            "ch2_valid": not ch2_flag,
            "state": state,
            "evidence": json.dumps(evidence),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------- validation
def auc_score(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    m = np.isfinite(y_score)
    y_true, y_score = y_true[m], y_score[m]
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return np.nan
    order = np.argsort(y_score)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(y_score) + 1)
    pos = y_true == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def assign_blocks(windows: pd.DataFrame, labels: pd.DataFrame | None,
                  default_block_s: float):
    """Map each window to a block id (label period or fixed-size block)."""
    centers = windows["center_s"].to_numpy()
    if labels is not None and len(labels):
        kind = labels.get("kind", pd.Series(["eyes"] * len(labels))).fillna("eyes")
        eyes = labels[kind.str.lower() == "eyes"].reset_index(drop=True)
        if len(eyes):
            block_ids = np.full(len(centers), -1, dtype=int)
            block_labels = [None] * len(centers)
            for i, row in eyes.iterrows():
                m = (centers >= row["start_s"]) & (centers <= row["end_s"])
                block_ids[m] = i
                block_labels = [row["label"] if mm else block_labels[j]
                                for j, mm in enumerate(m)]
            return block_ids, np.array([b if b is not None else "unknown"
                                        for b in block_labels], dtype=object), "label_blocks"
    # fixed-size blocks
    t0 = float(centers.min()) if len(centers) else 0.0
    ids = np.floor((centers - t0) / default_block_s).astype(int)
    return ids, None, "fixed_blocks"


def block_bootstrap_ci(labels, preds, block_ids, n_boot=1000, alpha=0.05):
    uniq = np.unique(block_ids)
    if len(uniq) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(0)
    accs = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        n_ok = 0
        n_tot = 0
        for b in pick:
            m = block_ids == b
            if m.sum() == 0:
                continue
            n_ok += int((labels[m] == preds[m]).sum())
            n_tot += int(m.sum())
        if n_tot:
            accs.append(n_ok / n_tot)
    if not accs:
        return np.nan, np.nan
    return (float(np.percentile(accs, 100 * alpha / 2)),
            float(np.percentile(accs, 100 * (1 - alpha / 2))))


def run_validation(windows: pd.DataFrame, labels: pd.DataFrame, cfg):
    kind = labels.get("kind", pd.Series(["eyes"] * len(labels))).fillna("eyes")
    eyes = labels[kind.str.lower() == "eyes"].reset_index(drop=True)
    blinks_lbl = labels[kind.str.lower() == "blink"].reset_index(drop=True)

    # Assign true label per window (by center_s)
    centers = windows["center_s"].to_numpy()
    truth = np.array(["unknown"] * len(windows), dtype=object)
    for _, row in eyes.iterrows():
        m = (centers >= row["start_s"]) & (centers <= row["end_s"])
        truth[m] = row["label"]
    preds = windows["state"].to_numpy()
    keep = (truth != "unknown") & (preds != "unknown")
    n = int(keep.sum())

    result = {"n_windows": len(windows), "n_labelled": int((truth != "unknown").sum()),
              "n_scored": n}

    if n == 0:
        result["warning"] = "No windows with both label and prediction; cannot score."
        return result

    y_true = truth[keep]
    y_pred = preds[keep]
    acc = float((y_true == y_pred).mean())
    classes = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    cm = {c: {c2: int(((y_true == c) & (y_pred == c2)).sum()) for c2 in classes}
          for c in classes}

    # Majority baseline (on the scored subset)
    vals, cnts = np.unique(y_true, return_counts=True)
    maj = vals[np.argmax(cnts)]
    baseline = float((y_true == maj).mean())
    result.update({
        "accuracy": acc,
        "majority_label": str(maj),
        "majority_baseline": baseline,
        "confusion_matrix": cm,
        "n_correct": int((y_true == y_pred).sum()),
        "n_incorrect": int((y_true != y_pred).sum()),
    })

    # AUC per feature for closed-vs-open (need both classes present)
    binary_true = (y_true == "closed").astype(int)
    if 0 < binary_true.sum() < len(binary_true):
        aucs = {}
        for feat in ("ch1_relative_alpha", "ch1_alpha_over_1f",
                     "ch2_relative_alpha", "ch2_alpha_over_1f",
                     "blink_rate_per_min"):
            if feat in windows.columns:
                vals = windows[feat].to_numpy()[keep]
                aucs[feat] = auc_score(binary_true, vals)
        result["auc_per_feature"] = aucs
        # flipping: for open-vs-closed, subtract from 1
        aucs_flip = {k: (v if np.isnan(v) else 1.0 - v)
                     for k, v in aucs.items()}
        result["auc_per_feature_open_vs_closed"] = aucs_flip

    # Event precision/recall for blinks if labels include blink kind
    if len(blinks_lbl):
        pred_blink_windows = windows[windows["state"] == "open"]  # placeholder
        # we actually need blink events, not windows; caller passes timeline
        result["blink_label_count"] = int(len(blinks_lbl))
        result["note"] = "Blink P/R computed against blink events (see report.json)."

    # Block bootstrap
    block_ids, block_labels, block_kind = assign_blocks(windows, labels, cfg["default_block_s"])
    block_ids_scored = block_ids[keep]
    lo, hi = block_bootstrap_ci(y_true, y_pred, block_ids_scored)
    result["block_bootstrap"] = {"kind": block_kind,
                                 "n_blocks": int(len(np.unique(block_ids_scored))),
                                 "ci95_low": lo, "ci95_high": hi}

    # Warn on confounded design: few alternations in label blocks
    if block_labels is not None:
        seq = [b for b in block_labels if b not in (None, "unknown")]
        alt = sum(1 for a, b in zip(seq[:-1], seq[1:]) if a != b)
        result["label_block_alternations"] = int(alt)
        if alt < 2:
            result["warning"] = ("Label blocks are not alternated "
                                 "(time and state are confounded; "
                                 "settling/order effects cannot be separated).")
    return result


def blink_event_prf(pred_blinks, true_labels, tolerance_s=2.0):
    true_ts = []
    kind = true_labels.get("kind", pd.Series(["eyes"] * len(true_labels))).fillna("eyes")
    for _, row in true_labels[kind.str.lower() == "blink"].iterrows():
        true_ts.append((row["start_s"], row["end_s"]))
    if not true_ts:
        return None
    pred_ts = [(b["start_s"], b["end_s"]) for b in pred_blinks]
    tp = 0
    matched_pred = set()
    for ts, te in true_ts:
        for j, (ps, pe) in enumerate(pred_ts):
            if j in matched_pred:
                continue
            if (ps <= te + tolerance_s) and (pe >= ts - tolerance_s):
                matched_pred.add(j)
                tp += 1
                break
    fp = len(pred_ts) - len(matched_pred)
    fn = len(true_ts) - tp
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    recall = tp / (tp + fn) if (tp + fn) else np.nan
    return {"n_true": len(true_ts), "n_pred": len(pred_ts),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall,
            "tolerance_s": tolerance_s}


# ------------------------------------------------------------ outputs
def write_report_md(path, meta, seg_rows, usable, det_counts, disconnects,
                    state_summary, validation=None):
    lines = [f"# Session analysis: {meta.get('session_name','?')}", ""]
    lines.append(f"- Session duration: {meta.get('duration_s', 'n/a')} s")
    lines.append(f"- Usable ch1: {usable['ch1_s']:.1f} s "
                 f"({usable['ch1_pct']:.1f} %)")
    lines.append(f"- Usable ch2: {usable['ch2_s']:.1f} s "
                 f"({usable['ch2_pct']:.1f} %)")
    lines.append(f"- Usable both: {usable['both_s']:.1f} s "
                 f"({usable['both_pct']:.1f} %)")
    lines.append("")
    lines.append("## Segments per stream")
    for s in seg_rows:
        lines.append(f"- {s['stream']}: {s['start_s']:.2f}-{s['end_s']:.2f} s "
                     f"(dur {s['duration_s']:.2f} s)")
    lines.append("")
    lines.append("## Detector counts")
    for k, v in det_counts.items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Disconnects")
    lines.append(f"- logged events: {len(disconnects['logged'])}")
    lines.append(f"- recomputed gaps: {len(disconnects['real'])}")
    if disconnects["real"]:
        lines.append(f"- total recomputed downtime: "
                     f"{sum(d['duration_s'] for d in disconnects['real']):.2f} s")
        for d in disconnects["real"]:
            lines.append(f"  - {d['stream']} gap {d['start_s']:.2f}"
                         f"→{d['end_s']:.2f} s ({d['duration_s']:.2f} s)")
    lines.append("")
    lines.append("## Eye state (per-window)")
    lines.append(f"- windows: {state_summary['n_windows']}")
    lines.append(f"- open: {state_summary['n_open']}")
    lines.append(f"- closed: {state_summary['n_closed']}")
    lines.append(f"- unknown: {state_summary['n_unknown']}")
    if validation:
        lines.append("")
        lines.append("## Validation")
        for k, v in validation.items():
            if isinstance(v, dict):
                lines.append(f"- {k}: {json.dumps(v, default=str)}")
            else:
                lines.append(f"- {k}: {v}")
    lines.append("")
    path.write_text("\n".join(lines))


def plot_overview(path, eeg_st, ch1_masks, ch2_masks, blinks, windows,
                  acc_events, acc_st, labels):
    fig, axes = plt.subplots(5, 1, figsize=(14, 11), sharex=True)
    # 1) quality timeline
    for ch, masks in (("ch1", ch1_masks), ("ch2", ch2_masks)):
        y = 0 if ch == "ch1" else 1
        for name, color in (("stuck", "red"), ("flat", "orange"),
                            ("glitch", "purple"), ("settling", "gray")):
            m = masks[name]
            if m.any():
                axes[0].fill_between(eeg_st, y + 0.05, y + 0.15,
                                     where=m, color=color, alpha=0.7,
                                     label=f"{ch} {name}" if y == 0 else None,
                                     step="mid")
    axes[0].set_yticks([0.1, 1.1]); axes[0].set_yticklabels(["ch1", "ch2"])
    axes[0].legend(loc="upper right", fontsize=6)
    axes[0].set_title("Quality flags")

    # 2) blink rate per fixed 30 s block
    if blinks:
        bt = np.array([b["start_s"] for b in blinks])
        bins = np.arange(0, eeg_st[-1] + 30, 30)
        h, _ = np.histogram(bt, bins=bins)
        rate = h / 0.5  # per minute
        axes[1].bar(bins[:-1] + 15, rate, width=28, color="tab:blue")
    axes[1].set_ylabel("blinks/min")

    # 3) per-channel relative alpha
    if len(windows):
        axes[2].plot(windows["center_s"], windows["ch1_relative_alpha"],
                     label="ch1", lw=0.8)
        axes[2].plot(windows["center_s"], windows["ch2_relative_alpha"],
                     label="ch2", lw=0.8)
    axes[2].set_ylabel("rel. alpha"); axes[2].legend(fontsize=7)

    # 4) ACC event sizes
    if acc_events:
        axes[3].scatter([e["start_s"] for e in acc_events],
                        [e["size"] for e in acc_events],
                        c="tab:red", s=12)
    axes[3].set_ylabel("ACC dev (raw steps)")

    # 5) labels
    if labels is not None and len(labels):
        kind = labels.get("kind", pd.Series(["eyes"] * len(labels))).fillna("eyes")
        eyes = labels[kind.str.lower() == "eyes"]
        for _, row in eyes.iterrows():
            color = {"closed": "green", "open": "blue"}.get(row["label"], "gray")
            axes[4].axvspan(row["start_s"], row["end_s"], color=color, alpha=0.4)
    axes[4].set_ylabel("labels"); axes[4].set_xlabel("session seconds")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# -------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    cfg = dict(DEFAULT_CONFIG)
    if args.config:
        cfg.update(json.loads(args.config.read_text()))

    meta, eeg, acc, log_events, auto_labels = load_session(args.session)
    if args.labels:
        labels = pd.read_csv(args.labels)
    else:
        labels = auto_labels

    _ensure_raw(eeg, ["ch1", "ch2"])
    fs_eeg = measure_rate_hz(build_device_times(eeg)) or 250.0
    fs_acc = measure_rate_hz(build_device_times(acc)) or 30.0

    # ---- session clock
    eeg_dev_t = build_device_times(eeg)
    acc_dev_t = build_device_times(acc)
    eeg_host = eeg["host_monotonic_ns"].to_numpy(dtype=np.int64) / 1e9
    acc_host = acc["host_monotonic_ns"].to_numpy(dtype=np.int64) / 1e9
    eeg_segs = segment_stream(eeg_dev_t, eeg_host, cfg["max_host_gap_s"])
    acc_segs = segment_stream(acc_dev_t, acc_host, cfg["max_host_gap_s"])
    eeg_st, _ = session_times(eeg_dev_t, eeg_host, eeg_segs)
    acc_st, _ = session_times(acc_dev_t, acc_host, acc_segs)

    # session start = min over all streams
    session_start = min(np.nanmin(eeg_st), np.nanmin(acc_st))
    eeg_st = eeg_st - session_start
    acc_st = acc_st - session_start

    # ---- quality
    ch1_uv = eeg["ch1_raw"].to_numpy(dtype=float) * cfg["eeg_uv_per_lsb"]
    ch2_uv = eeg["ch2_raw"].to_numpy(dtype=float) * cfg["eeg_uv_per_lsb"]
    ch1_raw = eeg["ch1_raw"].to_numpy(dtype=float)
    ch2_raw = eeg["ch2_raw"].to_numpy(dtype=float)
    ch1_masks, ch1_flags = quality_flags(ch1_uv, ch1_raw, fs_eeg, cfg)
    ch2_masks, ch2_flags = quality_flags(ch2_uv, ch2_raw, fs_eeg, cfg)

    session_dur = float(max(np.nanmax(eeg_st), np.nanmax(acc_st)))
    usable = {
        "ch1_s": float((~ch1_flags).sum() / fs_eeg),
        "ch2_s": float((~ch2_flags).sum() / fs_eeg),
        "both_s": float((~ch1_flags & ~ch2_flags).sum() / fs_eeg),
    }
    usable["ch1_pct"] = 100.0 * usable["ch1_s"] / session_dur
    usable["ch2_pct"] = 100.0 * usable["ch2_s"] / session_dur
    usable["both_pct"] = 100.0 * usable["both_s"] / session_dur
    usable["session_duration_s"] = session_dur

    # ---- detectors
    blinks = detect_blinks(ch1_uv, ch2_uv, fs_eeg, eeg_st, cfg)
    acc_events, acc_rate = detect_acc(acc, acc_st, cfg)
    band_events = classify_band_removed(acc_events, ch1_masks, eeg_st, cfg)
    muscle_events = detect_muscle(ch1_uv, ch2_uv, fs_eeg, eeg_st, cfg)
    logged_disc, real_disc = detect_disconnects(log_events, eeg_st, acc_st, cfg)

    # ---- windows + state
    windows = build_window_rows(eeg, ch1_uv, ch2_uv, ch1_masks, ch2_masks,
                                ch1_flags, ch2_flags, eeg_st, fs_eeg, blinks, cfg)

    # ---- events -> timeline
    timeline = []
    for name, masks, uv in (("ch1", ch1_masks, ch1_uv), ("ch2", ch2_masks, ch2_uv)):
        for kind, m in masks.items():
            for s, e in mask_to_intervals(m):
                if e - s < 2:
                    continue
                timeline.append({
                    "start_s": float(eeg_st[s]),
                    "end_s": float(eeg_st[e - 1]),
                    "type": f"quality_{kind}",
                    "channel": name,
                    "size": float(e - s) / fs_eeg,
                    "confidence": 1.0,
                })
    timeline += blinks + muscle_events + real_disc + band_events
    for ev in acc_events:
        timeline.append({k: ev[k] for k in
                         ("start_s", "end_s", "type", "channel", "size", "confidence")})
    for _, row in windows.iterrows():
        if row["state"] in ("open", "closed"):
            timeline.append({
                "start_s": row["start_s"], "end_s": row["end_s"],
                "type": f"state_{row['state']}",
                "channel": "both",
                "size": float(row["ch1_relative_alpha"]),
                "confidence": float(np.nanmean([
                    row["ch1_alpha_over_1f"] if np.isfinite(row["ch1_alpha_over_1f"]) else 0,
                    row["ch2_alpha_over_1f"] if np.isfinite(row["ch2_alpha_over_1f"]) else 0,
                ])),
            })
    timeline_df = pd.DataFrame(timeline).sort_values("start_s").reset_index(drop=True)

    # ---- state summary
    state_summary = {
        "n_windows": int(len(windows)),
        "n_open": int((windows["state"] == "open").sum()),
        "n_closed": int((windows["state"] == "closed").sum()),
        "n_unknown": int((windows["state"] == "unknown").sum()),
    }

    # ---- validation
    validation = None
    blink_prf = None
    if labels is not None and len(labels):
        validation = run_validation(windows, labels, cfg)
        blink_prf = blink_event_prf(blinks, labels, tolerance_s=2.0)

    # ---- outputs
    outdir = args.out or (args.session / "analysis_rewrite")
    outdir.mkdir(parents=True, exist_ok=True)

    timeline_df.to_csv(outdir / "timeline.csv", index=False)
    windows.to_csv(outdir / "windows.csv", index=False)

    seg_rows = []
    for name, segs, st in (("eeg", eeg_segs, eeg_st), ("acc", acc_segs, acc_st)):
        for s, e in segs:
            seg_rows.append({
                "stream": name,
                "start_s": float(st[s]),
                "end_s": float(st[e - 1]),
                "duration_s": float(st[e - 1] - st[s]),
                "n_samples": int(e - s),
            })

    det_counts = {
        "blinks": len(blinks),
        "acc_events": len(acc_events),
        "band_removed_or_put_on": len(band_events),
        "muscle_events": len(muscle_events),
        "real_disconnects": len(real_disc),
        "logged_disconnects": len(logged_disc),
    }

    report = {
        "session_name": meta.get("session_name"),
        "session_duration_s": session_dur,
        "fs_eeg_hz": fs_eeg,
        "fs_acc_hz": fs_acc,
        "config": cfg,
        "segments": seg_rows,
        "usable": usable,
        "detector_counts": det_counts,
        "disconnects": {"logged": logged_disc, "real": real_disc},
        "state_summary": state_summary,
        "validation": validation,
        "blink_prf": blink_prf,
        "warnings": [],
    }
    if acc_rate and abs(acc_rate - 30.0) > 1.0:
        report["warnings"].append(
            f"ACC rate measured from device clock is {acc_rate:.2f} Hz "
            f"(not 30 Hz); rolling window scaled accordingly.")
    if validation and validation.get("warning"):
        report["warnings"].append(validation["warning"])

    (outdir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    write_report_md(outdir / "report.md", meta, seg_rows, usable,
                    det_counts, report["disconnects"], state_summary, validation)

    plot_overview(outdir / "overview.png", eeg_st, ch1_masks, ch2_masks,
                  blinks, windows, acc_events, acc_st, labels)

    # ---- console
    print(f"Session: {meta.get('session_name')}  duration={session_dur:.1f}s")
    print(f"EEG fs={fs_eeg:.2f} Hz  ACC fs={fs_acc:.2f} Hz")
    print(f"Usable ch1={usable['ch1_s']:.1f}s ({usable['ch1_pct']:.1f}%)  "
          f"ch2={usable['ch2_s']:.1f}s ({usable['ch2_pct']:.1f}%)  "
          f"both={usable['both_s']:.1f}s ({usable['both_pct']:.1f}%)")
    print(f"Blinks={len(blinks)}  ACC={len(acc_events)}  "
          f"muscle={len(muscle_events)}  real gaps={len(real_disc)}")
    print(f"Windows: {len(windows)}  open={state_summary['n_open']}  "
          f"closed={state_summary['n_closed']}  unknown={state_summary['n_unknown']}")
    if validation:
        print(f"Validation: accuracy={validation.get('accuracy')} "
              f"baseline={validation.get('majority_baseline')} "
              f"n={validation.get('n_scored')}")
    print(f"Wrote outputs to {outdir.resolve()}")


if __name__ == "__main__":
    main()