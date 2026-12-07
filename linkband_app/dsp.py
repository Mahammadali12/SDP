"""Band powers and the published EEG indices the dashboard shows.

Everything here is a plain formula on Welch band powers. No model, no training.
Sources for each formula are in INDICES below and in linkband_app/README.md.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

FS_EEG = 250.0
FS_PPG = 50.0

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}
TOTAL = (1.0, 45.0)

# Shown in the UI next to each index. Keep this list and the README in sync.
INDICES = {
    "calm_rel_alpha": {
        "state": "Calm / relaxation",
        "formula": "alpha / total(1-45 Hz), mean of both channels",
        "direction": "higher = more relaxed wakefulness",
        "source": "Klimesch W. (1999). EEG alpha and theta oscillations reflect cognitive and memory performance. Brain Research Reviews 29(2-3):169-195.",
    },
    "focus_engagement": {
        "state": "Focus / engagement",
        "formula": "beta / (alpha + theta)",
        "direction": "higher = more engaged",
        "source": "Pope A.T., Bogart E.H., Bartolome D.S. (1995). Biocybernetic system evaluates indices of operator engagement in automated task. Biological Psychology 40(1-2):187-195.",
    },
    "stress_faa": {
        "state": "Stress (asymmetry)",
        "formula": "FAA = ln(alpha right, ch2) - ln(alpha left, ch1)",
        "direction": "lower (negative) = relatively more right-frontal activity, linked to withdrawal / negative affect",
        "source": "Coan J.A., Allen J.J.B. (2004). Frontal EEG asymmetry as a moderator and mediator of emotion. Biological Psychology 67(1-2):7-50.",
    },
    "stress_beta_alpha": {
        "state": "Stress (arousal)",
        "formula": "beta / alpha",
        "direction": "higher = more arousal",
        "source": "Katmah R. et al. (2021). A review on mental stress assessment methods using EEG signals. Sensors 21(15):5043.",
    },
    "load_theta_alpha": {
        "state": "Cognitive load",
        "formula": "theta / alpha",
        "direction": "higher = more load",
        "source": "Holm A., Lukander K., Korpela J., Sallinen M., Muller K.M.I. (2009). Estimating brain load from the EEG. TheScientificWorldJOURNAL 9:639-651.",
    },
    "load_frontal_theta": {
        "state": "Cognitive load (frontal theta)",
        "formula": "theta / total(1-45 Hz), mean of both channels",
        "direction": "higher = more working-memory load",
        "source": "Gevins A., Smith M.E., McEvoy L., Yu D. (1997). High-resolution EEG mapping of cortical activation related to working memory. Cerebral Cortex 7(4):374-385.",
    },
}


_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 2 renamed it


def _bandpower(f, p, lo, hi):
    m = (f >= lo) & (f < hi)
    return float(_trapz(p[m], f[m])) if m.any() else 0.0


def band_powers(x, fs=FS_EEG):
    """Absolute (uV^2) and relative band powers of one channel window."""
    x = np.asarray(x, dtype=float)
    x = x - np.median(x)
    nper = int(min(len(x), 2 * fs))
    f, p = welch(x, fs=fs, nperseg=nper, noverlap=nper // 2, detrend="linear")
    total = _bandpower(f, p, *TOTAL) or 1e-12
    out = {}
    for name, (lo, hi) in BANDS.items():
        a = _bandpower(f, p, lo, hi)
        out[name] = {"abs": a, "rel": a / total}
    out["total"] = total
    return out


def indices(bp1, bp2):
    """bp1 = left (ch1), bp2 = right (ch2), each from band_powers()."""
    eps = 1e-12

    def mean(band, kind="abs"):
        return (bp1[band][kind] + bp2[band][kind]) / 2

    a, b, t = mean("alpha"), mean("beta"), mean("theta")
    return {
        "calm_rel_alpha": mean("alpha", "rel"),
        "focus_engagement": b / (a + t + eps),
        "stress_faa": float(np.log(bp2["alpha"]["abs"] + eps) - np.log(bp1["alpha"]["abs"] + eps)),
        "stress_beta_alpha": b / (a + eps),
        "load_theta_alpha": t / (a + eps),
        "load_frontal_theta": mean("theta", "rel"),
    }


_SOS_EEG = butter(4, [1.0, 40.0], btype="bandpass", fs=FS_EEG, output="sos")
_SOS_PULSE = butter(3, [0.7, 3.5], btype="bandpass", fs=FS_PPG, output="sos")


def display_eeg(x):
    """1-40 Hz band-pass, for the plot only. Features use the raw window."""
    x = np.asarray(x, dtype=float)
    if len(x) < 64:
        return x - (x.mean() if len(x) else 0)
    return sosfiltfilt(_SOS_EEG, x - x.mean())


def display_ppg(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 32:
        return x - (x.mean() if len(x) else 0)
    return sosfiltfilt(_SOS_PULSE, x - x.mean())


def pulse_bpm(ir, fs=FS_PPG):
    """Dominant 0.7-3.5 Hz frequency of the PPG, in beats/min. Exploratory only:
    50 Hz PPG is too coarse for HRV, and this is not validated."""
    ir = np.asarray(ir, dtype=float)
    if len(ir) < 8 * fs:
        return None
    y = sosfiltfilt(_SOS_PULSE, ir - ir.mean())
    f, p = welch(y, fs=fs, nperseg=len(y))
    m = (f >= 0.7) & (f <= 3.5)
    return round(float(f[m][np.argmax(p[m])] * 60.0), 1)
