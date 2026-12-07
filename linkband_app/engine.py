"""Data sources (live band, mock band, replay) and the engine that turns packets
into what the dashboard shows: filtered signals, band powers, indices, and an
optional recording.

The engine treats the samples in its buffer as back to back at the nominal rate.
That ignores packet loss, which is fine for a live view and not for analysis.
"""

import asyncio
import csv
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from linkband_capture import proto
from linkband_capture.transport import BleTransport, MockTransport, TransportError
from linkband_capture.writer import SessionWriter, iso

from . import dsp

BUFFER_S = 30
RAW_COLS = {
    "eeg": ["ch1_raw", "ch2_raw", "leadoff_ch1", "leadoff_ch2"],
    "ppg": ["red_raw", "ir_raw"],
    "acc": ["x_raw", "y_raw", "z_raw"],
}
RATES = {"eeg": 250.0, "ppg": 50.0, "acc": 25.0}  # acc: measured, not the nominal 30


# ------------------------------------------------------------------ sources


class LiveSource:
    """Real band (or the capture tool's mock) through linkband_capture.transport."""

    def __init__(self, engine, device=None, mock=False):
        self.engine = engine
        self.mock = mock
        self.label = "mock band" if mock else f"band {device}"
        self.transport = MockTransport() if mock else BleTransport(device)
        self.transport.on_disconnect = self._on_disconnect
        self.down = False
        self.task = None

    def _on_disconnect(self):
        self.down = True
        self.engine.status("disconnected, retrying")

    def _on_packet(self, stream, payload, mono_ns, wall):
        try:
            ts_raw, samples = proto.DECODERS[stream](payload)
        except proto.ProtoError as exc:
            self.engine.status(f"decode error: {exc}")
            return
        arr = np.array([[int(s[c]) for c in RAW_COLS[stream]] for s in samples], dtype=np.int64)
        self.engine.push(stream, arr, ts_raw, mono_ns, wall)

    async def run(self):
        backoff = 1.0
        while True:
            try:
                await self.transport.connect()
                await self.transport.start(self._on_packet)
            except TransportError as exc:
                self.engine.status(f"connect failed: {exc}")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 10)
                continue
            backoff = 1.0
            self.down = False
            self.engine.status(f"streaming from {self.label}")
            while not self.down:
                await asyncio.sleep(0.5)
            await self.transport.disconnect()

    async def close(self):
        try:
            await self.transport.stop()
            await self.transport.disconnect()
        except Exception:
            pass


class ReplaySource:
    """Plays a recorded session folder (eeg.csv, ppg.csv, acc.csv) back at its
    original packet timing, using the host arrival clock it was recorded with."""

    def __init__(self, engine, session_dir, speed=1.0, loop=True):
        self.engine = engine
        self.dir = Path(session_dir)
        self.speed = max(0.1, float(speed))
        self.loop = loop
        self.label = f"replay {self.dir.name} x{self.speed:g}"
        self.packets = None

    def _load(self):
        packets = []
        for stream in proto.STREAMS:
            path = self.dir / f"{stream}.csv"
            if not path.exists():
                continue
            cols = ["packet_index", "dev_ts_raw", "host_monotonic_ns"] + RAW_COLS[stream]
            df = pd.read_csv(path, usecols=cols)
            if stream == "eeg":
                for c in ("leadoff_ch1", "leadoff_ch2"):
                    df[c] = df[c].astype(str).str.lower().eq("true").astype(np.int64)
            raw = df[RAW_COLS[stream]].to_numpy(dtype=np.int64)
            # one notification = one host arrival time
            keys = df["host_monotonic_ns"].to_numpy()
            ts = df["dev_ts_raw"].to_numpy()
            cut = np.flatnonzero(np.diff(keys) != 0) + 1
            starts = np.r_[0, cut]
            ends = np.r_[cut, len(df)]
            for s, e in zip(starts, ends):
                packets.append((int(keys[s]), stream, int(ts[s]), raw[s:e]))
        packets.sort(key=lambda p: p[0])
        if not packets:
            raise FileNotFoundError(f"no eeg/ppg/acc csv in {self.dir}")
        return packets

    async def run(self):
        self.engine.status(f"loading {self.dir.name} ...")
        self.packets = await asyncio.to_thread(self._load)
        dur = (self.packets[-1][0] - self.packets[0][0]) / 1e9
        while True:
            self.engine.status(f"streaming from {self.label} ({dur:.0f} s session)")
            t_rec0 = self.packets[0][0]
            t_wall0 = time.monotonic()
            for mono, stream, ts_raw, raw in self.packets:
                due = (mono - t_rec0) / 1e9 / self.speed
                wait = due - (time.monotonic() - t_wall0)
                if wait > 0:
                    await asyncio.sleep(wait)
                self.engine.replay_pos = (mono - t_rec0) / 1e9
                self.engine.push(stream, raw, ts_raw, time.monotonic_ns(), time.time())
            if not self.loop:
                self.engine.status("replay finished")
                return

    async def close(self):
        pass


# ------------------------------------------------------------------ recording


class Recording:
    """Raw rows in the capture tool's exact format (so `report` and replay work
    on them), plus features.csv with one row per analysis update, plus a
    summary.json of mean indices per marker segment for comparing people."""

    def __init__(self, out_dir, name, subject, source_label):
        self.writer = SessionWriter(
            out_dir,
            name,
            {
                "subject": subject,
                "source": source_label,
                "nominal_rates_hz": proto.RATES,
                "eeg_uv_per_lsb": proto.EEG_LSB_UV,
                "units_unverified": ["ppg_raw", "acc_raw"],
                "host_time_is_reference": True,
                "filtering": "none",
                "recorded_by": "linkband_app",
            },
        )
        self.dir = self.writer.dir
        self.subject = subject
        self.t0 = time.monotonic()
        self.idx = {s: 0 for s in proto.STREAMS}
        self.pkt = {s: 0 for s in proto.STREAMS}
        self.segment = "start"
        self.features = open(self.dir / "features.csv", "w", newline="", encoding="utf-8")
        self.fw = None
        self.rows = []  # (segment, indices) for the summary
        self.last_sync = time.monotonic()

    def elapsed(self):
        return time.monotonic() - self.t0

    def packet(self, stream, raw, ts_raw, mono_ns, wall):
        iso_wall = iso(wall)
        cols = RAW_COLS[stream]
        for pos, vals in enumerate(raw):
            row = {
                "stream": stream,
                "sample_index": self.idx[stream] + pos,
                "packet_index": self.pkt[stream],
                "pos_in_packet": pos,
                "dev_ts_raw": ts_raw,
                "host_monotonic_ns": mono_ns,
                "host_wall_iso": iso_wall,
            }
            for c, v in zip(cols, vals):
                row[c] = bool(v) if c.startswith("leadoff") else int(v)
            if stream == "eeg":
                row["ch1_uv"] = row["ch1_raw"] * proto.EEG_LSB_UV
                row["ch2_uv"] = row["ch2_raw"] * proto.EEG_LSB_UV
            self.writer.row(stream, row)
        self.idx[stream] += len(raw)
        self.pkt[stream] += 1
        if time.monotonic() - self.last_sync > 2:
            self.writer.flush(sync=True)
            self.features.flush()
            self.last_sync = time.monotonic()

    def marker(self, text):
        self.segment = text
        self.writer.event("marker", text=text, at_elapsed_s=round(self.elapsed(), 3))

    def feature_row(self, bp1, bp2, idx):
        row = {"t_s": round(self.elapsed(), 3), "segment": self.segment}
        for ch, bp in (("ch1", bp1), ("ch2", bp2)):
            for band in dsp.BANDS:
                row[f"{ch}_{band}_abs"] = bp[band]["abs"]
                row[f"{ch}_{band}_rel"] = bp[band]["rel"]
        row.update(idx)
        if self.fw is None:
            self.fw = csv.DictWriter(self.features, fieldnames=list(row))
            self.fw.writeheader()
        self.fw.writerow(row)
        self.rows.append((self.segment, idx))

    def close(self):
        self.features.close()
        summary = summarize(self.rows)
        self.writer.close(
            "complete",
            sample_counts=dict(self.idx),
            duration_s=round(self.elapsed(), 3),
        )
        (self.dir / "summary.json").write_text(
            json.dumps({"subject": self.subject, "name": self.dir.name, **summary}, indent=2) + "\n",
            encoding="utf-8",
        )
        return summary


def summarize(rows):
    def stats(items):
        out = {}
        for k in dsp.INDICES:
            v = np.array([i[k] for i in items], dtype=float)
            out[k] = {"mean": float(np.mean(v)), "sd": float(np.std(v)), "n": int(len(v))} if len(v) else None
        return out

    segments = {}
    for seg, idx in rows:
        segments.setdefault(seg, []).append(idx)
    return {
        "overall": stats([i for _, i in rows]),
        "segments": {seg: stats(items) for seg, items in segments.items()},
        "segment_order": list(segments),
    }


# ------------------------------------------------------------------ engine


class Engine:
    def __init__(self, recordings_dir):
        self.recordings_dir = Path(recordings_dir)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.window_s = 4.0
        self.display_s = 5.0
        self.source = None
        self.task = None
        self.recording = None
        self.replay_pos = None
        self.status_text = "idle"
        self.clients = set()
        self.baseline = None  # {index: (mean, sd)}
        self.baseline_collect = None  # {"until": t, "rows": []}
        self.history = deque(maxlen=300)
        self._reset_buffers()
        self.counts = {s: 0 for s in proto.STREAMS}
        self.count_hist = deque(maxlen=6)

    def _reset_buffers(self):
        self.buf = {
            "eeg": deque(maxlen=int(BUFFER_S * RATES["eeg"])),
            "ppg": deque(maxlen=int(BUFFER_S * RATES["ppg"])),
            "acc": deque(maxlen=int(BUFFER_S * RATES["acc"])),
        }
        self.leadoff = (0, 0)

    def status(self, text):
        self.status_text = text

    # -- source control -------------------------------------------------
    async def start(self, source):
        await self.stop()
        self._reset_buffers()
        self.history.clear()
        self.replay_pos = None
        self.source = source
        self.task = asyncio.create_task(self._guard(source))

    async def _guard(self, source):
        try:
            await source.run()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.status(f"source error: {exc}")

    async def stop(self):
        if self.recording:
            self.stop_recording()
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):
                pass
        if self.source:
            await self.source.close()
        self.source = None
        self.task = None
        self.replay_pos = None
        self.baseline_collect = None  # a baseline needs a running stream
        self.status("stopped")

    # -- data in --------------------------------------------------------
    def push(self, stream, raw, ts_raw, mono_ns, wall):
        if stream == "eeg":
            uv = raw[:, :2] * proto.EEG_LSB_UV
            self.buf["eeg"].extend(map(tuple, uv))
            self.leadoff = (int(raw[-1, 2]), int(raw[-1, 3]))
        elif stream == "ppg":
            self.buf["ppg"].extend(map(tuple, raw.astype(float)))
        else:
            self.buf["acc"].extend(map(tuple, raw.astype(float)))
        self.counts[stream] += len(raw)
        if self.recording:
            self.recording.packet(stream, raw, ts_raw, mono_ns, wall)

    # -- recording ------------------------------------------------------
    def start_recording(self, name, subject):
        if self.recording:
            raise RuntimeError("already recording")
        if not self.source:
            raise RuntimeError("start a source first")
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name) or "session"
        self.recording = Recording(self.recordings_dir, safe, subject, self.source.label)
        return self.recording.dir.name

    def stop_recording(self):
        rec, self.recording = self.recording, None
        if rec:
            rec.close()
            return rec.dir.name
        return None

    def marker(self, text):
        if self.recording:
            self.recording.marker(text)

    # -- baseline -------------------------------------------------------
    def start_baseline(self, seconds):
        if not self.source:
            raise RuntimeError("start a source first: the baseline is collected from the running stream")
        self.baseline = None
        self.baseline_collect = {"until": time.monotonic() + seconds, "rows": [], "seconds": seconds}

    # -- periodic computation ------------------------------------------
    def features(self):
        n = int(self.window_s * RATES["eeg"])
        if len(self.buf["eeg"]) < n:
            return None
        eeg = np.array(list(self.buf["eeg"])[-n:])
        bp1 = dsp.band_powers(eeg[:, 0])
        bp2 = dsp.band_powers(eeg[:, 1])
        idx = dsp.indices(bp1, bp2)
        if self.recording:
            self.recording.feature_row(bp1, bp2, idx)
        bc = self.baseline_collect
        if bc:
            bc["rows"].append(idx)
            if time.monotonic() >= bc["until"]:
                self.baseline = {
                    k: (float(np.mean([r[k] for r in bc["rows"]])), float(np.std([r[k] for r in bc["rows"]])))
                    for k in dsp.INDICES
                }
                self.baseline_collect = None
        z = None
        if self.baseline:
            z = {k: (idx[k] - m) / (sd if sd > 1e-9 else 1e-9) for k, (m, sd) in self.baseline.items()}
        self.history.append({"t": time.time(), **idx})
        ppg = np.array(list(self.buf["ppg"])[-int(10 * RATES["ppg"]):])
        bpm = dsp.pulse_bpm(ppg[:, 1]) if len(ppg) else None
        return {"bands": {"ch1": bp1, "ch2": bp2}, "indices": idx, "z": z, "pulse_bpm": bpm}

    def signals(self):
        out = {}
        n = int(self.display_s * RATES["eeg"])
        pad = int(1.0 * RATES["eeg"])
        eeg = np.array(list(self.buf["eeg"])[-(n + pad):])
        if len(eeg):
            out["eeg_ch1"] = _dec(dsp.display_eeg(eeg[:, 0])[-n:], 2)
            out["eeg_ch2"] = _dec(dsp.display_eeg(eeg[:, 1])[-n:], 2)
        ppg = np.array(list(self.buf["ppg"])[-int(self.display_s * RATES["ppg"] + 50):])
        if len(ppg):
            out["ppg_ir"] = _dec(-dsp.display_ppg(ppg[:, 1])[-int(self.display_s * RATES["ppg"]):], 1)
        acc = np.array(list(self.buf["acc"])[-int(self.display_s * RATES["acc"]):])
        if len(acc):
            mag = np.linalg.norm(acc, axis=1)
            out["acc_mag"] = _dec(mag - np.median(mag), 1)
        return out

    def rates(self):
        now = time.monotonic()
        self.count_hist.append((now, dict(self.counts)))
        if len(self.count_hist) < 2:
            return {s: 0.0 for s in proto.STREAMS}
        (t0, c0), (t1, c1) = self.count_hist[0], self.count_hist[-1]
        return {s: round((c1[s] - c0[s]) / (t1 - t0), 1) for s in proto.STREAMS}

    def state(self):
        return {
            "status": self.status_text,
            "source": self.source.label if self.source else None,
            "recording": self.recording.dir.name if self.recording else None,
            "recording_s": round(self.recording.elapsed(), 1) if self.recording else None,
            "segment": self.recording.segment if self.recording else None,
            "replay_pos": round(self.replay_pos, 1) if self.replay_pos is not None else None,
            "window_s": self.window_s,
            "baseline": "collecting" if self.baseline_collect else ("set" if self.baseline else None),
            "baseline_left_s": max(0, round(self.baseline_collect["until"] - time.monotonic()))
            if self.baseline_collect else None,
            "baseline_total_s": self.baseline_collect["seconds"] if self.baseline_collect else None,
            "leadoff": self.leadoff,
        }


def _dec(a, step):
    return [round(float(v), 2) for v in a[::step]]
