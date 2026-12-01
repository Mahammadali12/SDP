# Phase 1 status — 1 December 2026 seminar

**Project:** closed-loop meditation / neuro-guidance engine on the Looxid Link Band 2.0
**Team:** Latafat Guliyeva, Laman Jananova, Malik Hasanzada, Mahammadali Zamanli
**Supervisor:** <confirm>
**Period covered:** 16 Nov – 1 Dec 2026 (status tags last updated 24 Nov)

> This is a **phase-1 status report**, not a final report. The project runs to May.
> What it contains: a working capture tool, three real hardware recordings, an
> exploratory analysis pipeline. What it does **not** contain: ground-truth labels,
> a trained classifier, or any validated statement about meditation, stress or
> attention. Section 2 separates those four things explicitly.

---

## 1. Headline

1. The band now records. `linkband_capture` reads the real device over BLE and writes
   raw EEG / PPG / ACC to disk. **Three real sessions recorded** (28 and 30 Nov),
   including one clean 802 s run with zero disconnects.
2. The analysis pipeline runs end-to-end on that data: quality gating, blinks, muscle
   bursts, movement, pulse and respiration candidates.
3. **No session contains a single marker.** There is no ground truth anywhere in this
   project. Every state claim is therefore a signal candidate, not a result.
4. One decision blocks everything else: **which project direction is current.** Two of
   our own documents say different things and the code supports neither (Section 3).

---

## 2. Status: designed / implemented / run on hardware / validated

| component | designed | implemented | run on real hardware | validated against ground truth |
|---|---|---|---|---|
| BLE capture `linkband_capture` | yes | yes, 6 modules | **yes — 3 sessions** | decoders: 7/7 unit tests pass (run 1 Dec) |
| Session audit (`linkband_capture report`) | yes | yes | yes | **no** — thresholds chosen, never calibrated |
| EEG / eye-state analysis | yes | yes, 3 script versions | yes | **no** — 0 labels |
| PPG pulse / respiration | yes | yes | yes | **no** — exploratory by our own note |
| 4-state or stress/calm classifier | **paper only** | **no** | no | no |
| Ethics application | no | no | — | — |

Reading the table: "implemented" means it runs and produces output. "Validated" means
we can say how often it is right. Nothing in this project is in the last column except
the byte-level decoders, which are checked against the vendor SDK's own byte layout.

---

## 3. The open decision: what are we actually building?

Two documents disagree, and neither matches the code:

| source | date | target |
|---|---|---|
| `SDP_agenda.docx` | 24 Nov | 4 states — focused / distracted / tense / deep — driving meditation cues |
| `SDP_Agenda_Professor_Questions_Answered.docx` | 16 Nov | valence–arousal: stress / calm / joy, anchored by mental arithmetic and liked songs |
| actual code | 28–30 Nov | eyes open/closed candidates, blinks, muscle, movement, pulse, respiration |

The code detects what the hardware can physically deliver. Neither document's target
state set is implemented, and no plan exists to bridge that gap in the time left.

**Why the 4-state version is the weakest option** (this is my opinion, labelled as such):
our own 24 Nov agenda already admits the problem — theta "rises with focused meditation
(Cahn & Polich, 2006; Lomas et al., 2015), but also with mind wandering (Braboszcz &
Delorme, 2011) and drowsiness (Klimesch, 1999)". With two prefrontal dry electrodes we
cannot separate those three, so "focused vs distracted vs tense" rests on a feature that
is ambiguous by our own literature review. Add that FAA effects are small and
person-specific (as our 16 Nov document itself notes) and the honest ceiling is
coarse, per-person, within-subject change — not a discrete 4-way state machine.

**Options, with consequences:**

- **A. Keep 4-state meditation engine.** Highest novelty claim, lowest evidence base.
  Needs labelled meditation blocks from ≥3 participants before December ends. Risk: a
  demo that labels states we cannot defend under questioning.
- **B. Narrow to 2–3 anchors (eyes open / eyes closed / mental arithmetic), continuous
  output, per-person baseline.** Defensible with the hardware we have, matches the code,
  and still supports a closed-loop demo. Lower novelty.
- **C. Deliver the loop, not the classifier.** Treat state inference as out of scope;
  ship capture + quality gating + a pacing/guidance loop driven by a small number of
  robust signals. Safest, least novel, easiest to demo.

**Recommendation: B.** It is the only option where the claim we make in May is the claim
the data can support. A and C both cost something we cannot buy back: A costs
credibility, C costs the research contribution the committee grades.

---

## 4. Hardware evidence

All numbers below come from `linkband_capture report` on the three session directories,
run on 1 Dec 2026. Device: `E5:93:92:94:7A:8C`.

| | sub01_rest | sub02_eyes | sub03-final-test |
|---|---|---|---|
| date | 28 Nov | 28 Nov | 30 Nov |
| duration | 602.8 s | 370.0 s | 802.2 s |
| disconnects | 0 | **3 (46.0 s down)** | 0 |
| EEG samples / loss | 145 600 / 3.39% | 72 725 / 10.22% | 192 875 / 3.83% |
| PPG samples / loss | 29 540 / 2.00% | 14 868 / 8.23% | 39 396 / 1.78% |
| ACC samples / loss | 15 030 / 16.89% | 7 530 / 22.54% | 20 070 / 16.61% |
| EEG device clock | monotonic, −130 ppm | **not monotonic, −218.6 s step** | monotonic, −122 ppm |
| usable EEG (both ch.) | not analysed | **0.0%** | 84.6% of session |
| verdict | — | degraded, unusable EEG | clean run |

### Three findings that are ours and defensible

1. **The ACC "loss" is most likely a wrong nominal rate, not lost data.** Effective rate
   on sub03 is 25.233 Hz against the vendor's 30 Hz. 1 − 25.233/30 = 15.9%, which is the
   loss we report. Either the device runs ACC at ~25 Hz or it drops one packet in six.
   Unresolved, and it matters: every ACC-based movement threshold inherits it.
2. **The EEG device clock does not survive a reconnect.** sub02 shows a −218.6 s backward
   step across a disconnect. Host monotonic arrival time is the only clock we can use,
   which is what the tool already assumes — but any future firmware-side timestamping
   plan is dead unless this is explained.
3. **sub02 is unusable and the analysis correctly refused it.** 11.8% of ch1 and 27.4% of
   ch2 samples sit exactly on the +8 388 607 ADC rail. This is a contact/saturation
   failure, consistent with the three disconnects and 0.5% lead-off. The 0.0% usable
   output is the quality gate doing its job, not a bug.

### What sub03 shows (the only usable long recording)

802 s, zero disconnects, 84.6% of the session usable on both channels. Blink candidates:
1. Muscle bursts: 5. Movement: 15 small, 0 large, 0 band-handling. Pulse: median 67.4 bpm
(range 60.9–86.1), red/IR AC ratio 1.41. Respiration spectral peak: 8.1 breaths/min,
13 paced-breathing-like windows. Seven blink-free intervals ≥ 25 s were labelled
`closed_likely` — which means "no blinks detected", not "eyes verified closed".

Two different loss figures appear for sub03 (3.83% from the capture audit, 1.06% from the
analyzer). They are not in conflict: the audit divides by host duration × nominal rate,
the analyzer estimates only clear packet gaps. Both are real; the audit number is the
conservative one and should be the one we quote.

---

## 5. What the data does not show

State these in the meeting before anyone else does:

- **No markers in any session.** `events.jsonl` contains only session/connection events
  in all three recordings. Nothing is labelled.
- **No held-out evaluation.** No sensitivity, specificity, balanced accuracy or LOSO
  number exists anywhere in the repo, because there are no labels to compute them from.
- **n = 1 usable subject.** LOSO is impossible with one subject. The minimum is 3.
- **PPG at 50 Hz cannot give real HRV.** IBI resolution is ~20 ms. Pulse rate and the
  respiration peak are exploratory; RMSSD/SDNN from this device are not reportable.
- **EEG µV is uncalibrated.** The 0.040064 µV/LSB scale is copied from the vendor formula
  and has never been checked against a known signal.
- **ACC absolute scale is unresolved.** The vendor export carries 1/64 g resolution; our
  own capture implies on the order of 16 500 counts per g if the resting magnitude is
  1 g. Both cannot be right and neither is documented. Treat ACC as unitless until this
  is settled.

---

## 6. Risks

| # | risk | why it bites |
|---|---|---|
| 1 | Direction not fixed | every week of work can be invalidated by a direction change |
| 2 | No ground truth | the pilot is the critical path; nothing downstream can be validated before it |
| 3 | Ethics not submitted | blocks the pilot, therefore blocks everything in row 2 |
| 4 | ACC rate/scale unknown | movement rejection is the core artifact defence; its thresholds are currently guesses |
| 5 | One usable subject | a single bad electrode session (sub02) already cost us a whole recording |
| 6 | Analysis code has no tests | only the byte decoders are tested; the feature and detector code is untested |

---

## 7. Decisions needed today

1. **Direction: A, B or C (Section 3).** Recommendation: B. Owner: whole team, today.
2. **Ethics application: submit this week?** Nothing else can start without it.
3. **Pilot design: 3–5 participants, and are timestamped markers mandatory?** They must
   be. Without markers we will be in the same position in January.
4. **Does attention stay a secondary outcome?** If yes, we need a behavioural ground
   truth for it, and we currently have none.
5. **Is a second EEG site (occipital) on the table?** The eyes-closed alpha effect we are
   relying on is strongest posteriorly; two frontal channels may not carry it.

---

## 8. Next milestones

| by | milestone | done when |
|---|---|---|
| next seminar | direction fixed, ethics submitted | both written down |
| +2 weeks | labelled pilot, ≥3 participants | eyes-open / eyes-closed / arithmetic blocks with markers |
| +4 weeks | first honest numbers | LOSO accuracy with confidence intervals, or a documented failure |
| +6 weeks | pipeline frozen | no feature or threshold changes after this date |

---

## 9. Follow-ups on the repo (not done in this report)

- `README.md` and `NOTES.md` still say the tool has **"never run against a physical
  band"**. That is now false — three sessions exist. Fix before anyone reads the repo.
- `sessions/sub02_test/analysis_rewrite/report.md` reports `logged_disconnects: 0` where
  `events.jsonl` has 3. That output is stale or buggy; do not cite it.
- The analysis scripts live in `sessions/sub03-final-test/test/` — three versions, no
  tests, not importable as a package. Needs consolidating before the pilot.

---

## Appendix A — reproduce

```sh
.venv-lb/bin/python -m linkband_capture report sessions/sub03-final-test
.venv-lb/bin/python -m unittest discover -s tests -v      # 7/7 pass
.venv-lb/bin/python -m linkband_capture record --device LXB-02630008 --duration 600 --name subNN_block
```

## Appendix B — file map

| path | what |
|---|---|
| `linkband_capture/` | capture tool: BLE transport, protocol decoders, session writer, audit |
| `tests/test_proto.py` | 7 decoder unit tests |
| `sessions/sub01_rest, sub02_test, sub03-final-test` | the three real recordings |
| `eyes_state_analyzer/` | first analysis attempt, superseded |
| `sessions/sub03-final-test/test/linkband_feature_analyzer*.py` | current analysis pipeline (unconsolidated) |
| `results/sub03-final-test-v2/` | current analysis output for sub03 |
| `NOTES.md` | every unknown and assumption the capture tool makes — read before trusting a number |

## Appendix C — references

Carried over from the 24 Nov agenda. **Not re-verified for this report.** Verify each
before it goes into the thesis.

Cahn & Polich (2006); Lomas et al. (2015); Braboszcz & Delorme (2011); Klimesch (1999);
Russell (1980); Hemakom et al. (2023); Salimpoor et al. (2011); Pham et al. (2021);
Coan & Allen (2004); Donoghue et al. (2020); Rousseeuw & Croux (1993);
Quaedflieg et al. (2015); Muñoz et al. (2015).
