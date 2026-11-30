#!/usr/bin/env python3
"""
Link Band eyes-open/eyes-closed exploratory analyzer.

This is an unsupervised signal-analysis tool, not a validated clinical classifier.
It produces candidate high-alpha / low-alpha intervals and evaluates H1-H5
against the recorded session. It never treats technical events as ground truth.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.mixture import GaussianMixture

FS = 250.0
WINDOW_S = 4.0
STEP_S = 1.0
ALPHA = (8.0, 13.0)
BETA = (13.0, 30.0)
EEG_UV_PER_LSB = 0.04006426017255706


def load_session(path: Path):
    required = ["eeg.csv", "acc.csv", "session.json"]
    missing = [name for name in required if not (path / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing session files: {', '.join(missing)}")
    meta = json.loads((path / "session.json").read_text())
    eeg = pd.read_csv(path / "eeg.csv")
    acc = pd.read_csv(path / "acc.csv")
    events_path = path / "events.jsonl"
    events = []
    if events_path.exists():
        for line in events_path.read_text().splitlines():
            if line.strip():
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return meta, eeg, acc, events


def add_estimated_elapsed(df: pd.DataFrame, fs: float, origin_ns: int) -> pd.DataFrame:
    """Reconstruct approximate sample times from packet arrival + packet position."""
    out = df.copy()
    # Every row in a packet shares a host timestamp. pos_in_packet estimates
    # within-packet ordering; this is approximate, not hardware sample timing.
    out["t_ns_est"] = (
        out["host_monotonic_ns"].astype(np.int64)
        + (out["pos_in_packet"].astype(float) / fs * 1e9).astype(np.int64)
    )
    # Use sample index for within-stream windowing; packet arrival timestamps
    # are retained separately for gap checks and cross-sensor alignment.
    out["t"] = out["sample_index"].astype(float) / fs
    return out


def contiguous_runs(t: np.ndarray, max_gap: float):
    if len(t) == 0:
        return []
    cuts = np.where(np.diff(t) > max_gap)[0] + 1
    bounds = np.r_[0, cuts, len(t)]
    return [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= int(FS * 2)]


def band_power(freq, psd, band):
    mask = (freq >= band[0]) & (freq < band[1])
    if mask.sum() < 2:
        return np.nan
    return float(np.trapezoid(psd[mask], freq[mask]))


def safe_filter(x, fs):
    # 1-40 Hz keeps the bands of interest while suppressing slow drift/high noise.
    sos = butter(4, [1.0, 40.0], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def acc_motion_features(acc: pd.DataFrame, host_start_ns: int, host_end_ns: int):
    if acc.empty:
        return np.nan, np.nan
    stamps = acc["host_monotonic_ns"].to_numpy(dtype=np.int64)
    mask = (stamps >= host_start_ns) & (stamps <= host_end_ns)
    if mask.sum() < 3:
        return np.nan, np.nan
    xyz = acc.loc[mask, ["x_raw", "y_raw", "z_raw"]].to_numpy(dtype=float)
    mag = np.linalg.norm(xyz, axis=1)
    return float(np.std(mag)), float(np.sqrt(np.mean(np.diff(xyz, axis=0) ** 2)))


def window_features(eeg: pd.DataFrame, acc: pd.DataFrame):
    ch_cols = ["ch1_uv", "ch2_uv"]
    for c in ch_cols:
        if c not in eeg.columns:
            raw = c.replace("_uv", "_raw")
            eeg[c] = eeg[raw].astype(float) * EEG_UV_PER_LSB

    t = eeg["t"].to_numpy()
    host_ns = eeg["host_monotonic_ns"].to_numpy(dtype=np.int64)
    packet = eeg["packet_index"].to_numpy()
    x = eeg[ch_cols].to_numpy(dtype=float)
    rows = []
    nwin, nstep = int(WINDOW_S * FS), int(STEP_S * FS)

    for start in range(0, max(0, len(eeg) - nwin + 1), nstep):
        end = start + nwin
        ts = t[start:end]
        if len(ts) < nwin:
            continue
        packet_starts = np.r_[start, np.where(packet[start+1:end] != packet[start:end-1])[0] + start + 1]
        packet_times = host_ns[packet_starts]
        # Large gaps indicate lost packets / disconnects; don't filter across them.
        if len(packet_times) > 1 and np.max(np.diff(packet_times)) > 0.50e9:
            continue

        seg = x[start:end]
        elapsed0, elapsed1 = float(ts[0]), float(ts[-1])
        row = {
            "start_s": elapsed0, "end_s": elapsed1,
            "center_s": (elapsed0 + elapsed1) / 2,
            "start_wall_utc": eeg["host_wall_iso"].iloc[start],
            "end_wall_utc": eeg["host_wall_iso"].iloc[end-1],
        }
        ch_alpha, ch_beta, ch_total, ch_quality = [], [], [], []
        for ci in range(2):
            sig = seg[:, ci]
            finite = np.isfinite(sig)
            raw_sig = sig / EEG_UV_PER_LSB
            clipped = np.mean(np.abs(raw_sig) >= 8_388_000.0) if finite.all() else 1.0
            flat = np.std(raw_sig) < 5.0 if finite.all() else True
            quality = bool(finite.all() and clipped < 0.02 and not flat)
            ch_quality.append(quality)
            if not quality:
                ch_alpha.append(np.nan); ch_beta.append(np.nan); ch_total.append(np.nan)
                continue
            try:
                filtered = safe_filter(sig, FS)
            except Exception:
                ch_alpha.append(np.nan); ch_beta.append(np.nan); ch_total.append(np.nan)
                ch_quality[-1] = False
                continue
            f, pxx = welch(filtered, fs=FS, nperseg=500, noverlap=250)
            ap = band_power(f, pxx, ALPHA)
            bp = band_power(f, pxx, BETA)
            tp = band_power(f, pxx, (1.0, 40.0))
            ch_alpha.append(ap); ch_beta.append(bp); ch_total.append(tp)

        valid_alpha = [v for v, ok in zip(ch_alpha, ch_quality) if ok and np.isfinite(v)]
        valid_beta = [v for v, ok in zip(ch_beta, ch_quality) if ok and np.isfinite(v)]
        alpha = float(np.mean(valid_alpha)) if valid_alpha else np.nan
        beta = float(np.mean(valid_beta)) if valid_beta else np.nan
        total = float(np.nanmean(ch_total)) if np.isfinite(ch_total).any() else np.nan
        motion_std, motion_jerk = acc_motion_features(acc, int(host_ns[start]), int(host_ns[end-1]))
        row.update({
            "alpha_power_uv2": alpha,
            "beta_power_uv2": beta,
            "alpha_relative": alpha / total if np.isfinite(alpha) and total > 0 else np.nan,
            "beta_alpha_ratio": beta / alpha if np.isfinite(beta) and alpha > 0 else np.nan,
            "ch1_valid": ch_quality[0],
            "ch2_valid": ch_quality[1],
            "valid_channels": int(sum(ch_quality)),
            "acc_magnitude_std_raw": motion_std,
            "acc_jerk_rms_raw": motion_jerk,
        })
        rows.append(row)
    return pd.DataFrame(rows)

def infer_alpha_states(features: pd.DataFrame):
    out = features.copy()
    out["state_candidate"] = "unknown"
    out["state_confidence"] = np.nan
    valid = out["alpha_relative"].replace([np.inf, -np.inf], np.nan).notna()
    values = out.loc[valid, "alpha_relative"].to_numpy()
    # Need enough valid windows and actual separation; otherwise do not fabricate labels.
    if len(values) < 12 or np.nanstd(values) < 1e-8:
        return out, {"model": "not_fitted", "reason": "insufficient valid/variable EEG windows"}
    z = np.log(np.maximum(values, 1e-12)).reshape(-1, 1)
    try:
        gm = GaussianMixture(n_components=2, random_state=7, n_init=10)
        labels = gm.fit_predict(z)
        probs = gm.predict_proba(z)
        means = gm.means_.ravel()
        low_component, high_component = int(np.argmin(means)), int(np.argmax(means))
        separation = abs(means[high_component] - means[low_component])
        pooled = np.sqrt(np.mean(gm.covariances_.reshape(-1)))
        if pooled <= 0 or separation / pooled < 0.8:
            return out, {"model": "not_fitted", "reason": "alpha feature clusters are not sufficiently separated"}
        chosen = np.where(labels == high_component, "likely_eyes_closed", "likely_eyes_open")
        conf = probs.max(axis=1)
        out.loc[valid, "state_candidate"] = chosen
        out.loc[valid, "state_confidence"] = conf
        info = {
            "model": "2-component Gaussian mixture on log(alpha_relative)",
            "low_alpha_mean": float(np.exp(means[low_component])),
            "high_alpha_mean": float(np.exp(means[high_component])),
            "separation_over_pooled_sd": float(separation / pooled),
            "interpretation": "high alpha is labelled likely_eyes_closed; low alpha likely_eyes_open",
            "warning": "Unsupervised labels are hypotheses, not ground truth.",
        }
        return out, info
    except Exception as exc:
        return out, {"model": "not_fitted", "reason": str(exc)}


def merge_events(features: pd.DataFrame):
    known = features[features["state_candidate"] != "unknown"].copy()
    if known.empty:
        return pd.DataFrame(columns=["start_s", "end_s", "duration_s", "event", "mean_confidence", "mean_alpha_relative", "mean_motion"])
    known = known.sort_values("center_s")
    groups, current = [], []
    prev_end, prev_state = None, None
    for row in known.to_dict("records"):
        state = row["state_candidate"]
        if current and (state != prev_state or row["start_s"] - prev_end > 1.5):
            groups.append(current); current = []
        current.append(row)
        prev_end, prev_state = row["end_s"], state
    if current:
        groups.append(current)
    events = []
    for g in groups:
        if len(g) < 2:
            continue
        events.append({
            "start_s": min(x["start_s"] for x in g),
            "end_s": max(x["end_s"] for x in g),
            "duration_s": max(x["end_s"] for x in g) - min(x["start_s"] for x in g),
            "event": g[0]["state_candidate"],
            "mean_confidence": float(np.nanmean([x["state_confidence"] for x in g])),
            "mean_alpha_relative": float(np.nanmean([x["alpha_relative"] for x in g])),
            "mean_motion": float(np.nanmean([x["acc_magnitude_std_raw"] for x in g])),
        })
    return pd.DataFrame(events)


def evaluate_hypotheses(features: pd.DataFrame, model_info: dict):
    valid = features.dropna(subset=["alpha_relative"]).copy()
    results = []
    enough = len(valid) >= 12
    def add(h, status, evidence):
        results.append({"hypothesis": h, "status": status, "evidence": evidence})
    if not enough:
        for h in ["H1", "H2", "H3", "H4", "H5"]:
            add(h, "INCONCLUSIVE", "Fewer than 12 valid EEG windows.")
        return results

    states = features[features["state_candidate"] != "unknown"]
    if len(states) >= 8 and states["state_candidate"].nunique() == 2:
        means = states.groupby("state_candidate")["alpha_relative"].mean().to_dict()
        hi = means.get("likely_eyes_closed", np.nan)
        lo = means.get("likely_eyes_open", np.nan)
        ratio = hi / lo if lo and np.isfinite(lo) else np.nan
        add("H1", "SUPPORTED_BY_UNSUPERVISED_PATTERN" if ratio > 1.15 else "NOT_SUPPORTED_BY_PATTERN",
            f"High-alpha cluster / low-alpha cluster mean relative alpha ratio={ratio:.3f}. No labels available.")
        add("H2", "SUPPORTED_BY_UNSUPERVISED_PATTERN" if ratio > 1.15 else "NOT_SUPPORTED_BY_PATTERN",
            f"Same inverse-state contrast as H1; this is not independent confirmation (ratio={ratio:.3f}).")
        add("H3", "CANDIDATE_SEPARATION" if model_info.get("model") != "not_fitted" else "INCONCLUSIVE",
            f"Two-cluster alpha separation={model_info.get('separation_over_pooled_sd', 'n/a')}.")
        changes = np.sum(states["state_candidate"].to_numpy()[1:] != states["state_candidate"].to_numpy()[:-1])
        add("H4", "CANDIDATE_TRANSITIONS_FOUND" if changes else "NO_TRANSITIONS_FOUND",
            f"{int(changes)} adjacent window state changes. Window overlap limits timing precision.")
    else:
        for h in ["H1", "H2", "H3", "H4"]:
            add(h, "INCONCLUSIVE", "No defensible two-state separation in the valid EEG windows.")

    # H5: compare low-motion vs higher-motion valid windows. It is only a robustness diagnostic.
    motion = features.dropna(subset=["alpha_relative", "acc_magnitude_std_raw"])
    if len(motion) >= 10:
        cutoff = motion["acc_magnitude_std_raw"].quantile(0.60)
        low = motion[motion["acc_magnitude_std_raw"] <= cutoff]["alpha_relative"]
        high = motion[motion["acc_magnitude_std_raw"] > cutoff]["alpha_relative"]
        if len(low) >= 4 and len(high) >= 4:
            low_med, high_med = float(low.median()), float(high.median())
            rel = abs(high_med - low_med) / max(abs(low_med), 1e-12)
            add("H5", "MOTION_SENSITIVITY_OBSERVED" if rel > 0.25 else "NO_LARGE_MOTION_EFFECT_OBSERVED",
                f"Median alpha-relative difference between lower/higher motion windows={rel:.1%}. Not proof of movement invariance.")
        else:
            add("H5", "INCONCLUSIVE", "Not enough windows in both motion groups.")
    else:
        add("H5", "INCONCLUSIVE", "ACC overlap/quality insufficient for motion comparison.")
    return results


def seconds_to_local(start_iso: str, elapsed: float):
    try:
        return (pd.Timestamp(start_iso) + pd.to_timedelta(elapsed, unit="s")).isoformat()
    except Exception:
        return ""


def main():
    parser = argparse.ArgumentParser(description="Explore eyes-open/closed EEG hypotheses in a Link Band session.")
    parser.add_argument("session", type=Path, help="Directory containing eeg.csv, acc.csv and session.json")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: SESSION/analysis_eyes)")
    args = parser.parse_args()

    outdir = args.out or (args.session / "analysis_eyes")
    outdir.mkdir(parents=True, exist_ok=True)
    meta, eeg, acc, technical_events = load_session(args.session)
    origin_ns = int(meta.get("start_monotonic_ns") or min(eeg["host_monotonic_ns"].min(), acc["host_monotonic_ns"].min()))
    eeg = add_estimated_elapsed(eeg, FS, origin_ns)
    acc = add_estimated_elapsed(acc, 30.0, origin_ns)

    features = window_features(eeg, acc)
    if features.empty:
        raise SystemExit("No valid analysis windows. Check EEG timing, gaps and sample rate.")
    features, model_info = infer_alpha_states(features)
    events = merge_events(features)
    hypotheses = evaluate_hypotheses(features, model_info)

    start_iso = meta.get("started_at", "")
    if not events.empty:
        starts, ends = [], []
        for _, ev in events.iterrows():
            subset = features[(features["center_s"] >= ev["start_s"]) & (features["center_s"] <= ev["end_s"])]
            starts.append(pd.Timestamp(subset.iloc[0]["start_wall_utc"]).tz_convert("Asia/Baku").isoformat())
            ends.append(pd.Timestamp(subset.iloc[-1]["end_wall_utc"]).tz_convert("Asia/Baku").isoformat())
        events["start_local_est"], events["end_local_est"] = starts, ends
    features["center_local_est"] = features["start_wall_utc"].map(
        lambda x: pd.Timestamp(x).tz_convert("Asia/Baku").isoformat()
    )

    features.to_csv(outdir / "window_features.csv", index=False)
    events.to_csv(outdir / "candidate_events.csv", index=False)
    report = {
        "session_name": meta.get("session_name"),
        "recording_started_at": start_iso,
        "duration_s": meta.get("duration_s"),
        "valid_windows": int(features["alpha_relative"].notna().sum()),
        "total_windows": int(len(features)),
        "model": model_info,
        "hypothesis_results": hypotheses,
        "technical_disconnections": meta.get("disconnects", []),
        "interpretation_warning": (
            "Candidate events are inferred from unsupervised frontal EEG alpha features. "
            "Without externally recorded eyes-open/closed labels, H1-H5 cannot be scientifically validated. "
            "High alpha is not definitive evidence of eyes closed, especially with prefrontal electrodes."
        ),
    }
    (outdir / "analysis_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"Session: {meta.get('session_name')}")
    print(f"Windows: {len(features)} total; {report['valid_windows']} with usable EEG")
    print(f"State model: {model_info.get('model')} — {model_info.get('reason', model_info.get('interpretation', ''))}")
    print(f"Candidate events: {len(events)}")
    if events.empty:
        print("No sufficiently long candidate state intervals were found.")
    else:
        print(events[["start_local_est", "end_local_est", "event", "mean_confidence"]].to_string(index=False))
    print("\nHypothesis checks:")
    for item in hypotheses:
        print(f"{item['hypothesis']}: {item['status']} — {item['evidence']}")
    print(f"\nWrote results to: {outdir.resolve()}")
    print("See analysis_report.json, window_features.csv and candidate_events.csv.")


if __name__ == "__main__":
    main()
