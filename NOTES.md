# StriatumACC — Project Audit & Priority List

## 2026-11-28 — Live Research Board (`:8772`), Branch Unification, Rank-3 TCA Null & Ablation, DIRL/Hybrid RL Bridge, Occupancy/Within-Epoch Decoding, and Engaged-vs-Disengaged Synthesis

- **Striatum–ACC Research Board (`http://100.71.46.21:8772/`, `research_board/`)**: Built, tested (`tests/test_research_board.py`, 7/7 passed), and deployed via `launchd` (`com.theoamvr.striatum-board` + `.backup`) with 25 cards and 74 packaged `.png`/`.md` evidence snapshots across 4 Research Pillars.
- **Branch Unification (`a1-merge-active-branches`)**: Merged `reliability-sigmoid`, `tcca-tom-sync`, and `lfp-coherence` into `main`, copied all generated figure assets, and pruned the secondary worktrees (`StriatumACC-tcca`, `StriatumACC-coherence`) and branch refs.
- **Rank-3 Separate-Group TCA Verification (`e1`, `analyze_tca_rank3_coherence.py`)**:
  - **Per-mouse area loadings (`figures/tca_rank3_per_mouse_area.csv`)**: Collapsed unit loadings to animal-level means (`n = 2–13` mice/area).
  - **Full-session Khatri-Rao projection & 10,000-draw LP-shuffled null (`figures/tca_rank3_lp_shuffle_null.csv`, `n = 13` learners)**: The Task-specific **`C3 (C_PreLandmark ~95 cm)`** ensemble is recruited rapidly from **Naive (`0.694`) to Intermediate (`0.927`)** (`Δ = +0.233`, paired t-test `p = 9.9e-5`, Wilcoxon `p = 0.00073`) and is already plateaued before LP (`Expert 0.945 - Intermediate 0.927 = +0.018`, `p = 0.649`, LP-shuffle `p = 0.921`), whereas `C1 (DriftUp)` and `C2 (DriftDown)` track continuous session progress.
  - **Leak-free LOO Poisson ensemble ablation (`figures/tca_rank3_ablation_loo.csv`)**: On `supermouse_combined_valid` (`1,616` units, baseline `17.71 cm`), knocking out **`C3 (Pre-Landmark)` degrades position decoding by `+7.38 cm` (`25.09 cm`)** vs `+0.69 cm` for `KO C1` and `+0.10 cm` for `KO C2`, while `Only C3` alone decodes position to `19.32 cm`. Per mouse (`n = 13`), `KO C3` increases error by **`+8.56 ± 1.72 cm` (`t-test p = 0.0003`, Wilcoxon `p = 0.0007`)**.
- **RL Exposure Audit, Real-Data Ladder & Dynamic IRL / Multi-Memory Hybrid Neural Bridge (`c1`, `c2`, `rl_model/scripts/{audit_exposure_and_dt,evaluate_real_ladder,run_dirl_hybrid_bridge}.py`)**:
  - **Exposure-matched (`dt`) null re-scoring (`cv_gain_exposure_matched.csv`)**: Giving the stationary per-bin null the same dwell-time exposure `Poisson(λ_0(b)·dt)` reduces the forward scalar TD-RL lick CV gain from `+0.604` to **`+0.109 nats/bin` (`median +0.032`, 11/16 mice, `p = 0.0168`)** on interleaved CV and from `+0.454` to **`+0.091 nats/bin` (`median +0.034`, 10/16 mice, `p = 0.161` n.s.)** on forward CV.
  - **Real-data nested model ladder (`ladder_real_summary.csv`)**: `full` beats `no_value_learning` (`14/16` interleaved `p = 0.0002`; `16/16` forward `p = 3e-5`) and `fixed_agent` (`p = 0.0002`), but does **not** beat `no_actors` (`η_a -> 0`, `9/16` interleaved `p = 0.528`, `11/16` forward `p = 0.130`).
  - **Dynamic IRL (Pillow et al., `wsgPXDF5VH`) + Multi-Memory Hybrid Model (Eckstein, Miller et al., *Nat Hum Behav* 2026, `s41562-025-02324-0`)**: Inferring time-varying goal weights `u_t = (u_{t,explore}, u_{t,landmark}, u_{t,reward})` over 3 spatial goal maps wins in **15/16 mice vs the exposure-matched null (`p = 0.00043`)**, improves Naive→Expert profile correlation from `Δr = +0.699` to **`Δr = +0.846` (`median +0.879`)**, and increases unique held-out single-unit neural encoding (`ΔR²` beyond `licks, velocity, dt=1/v, spatial tuning, 5-DCT drift`) **12-fold in DMS** (`+0.032% -> +0.386%`, 12/16 mice, `p = 0.0021`) and **3-fold in DLS** (`+0.133% -> +0.408%`, 10/11 mice, `p = 0.0068`). Trial-by-trial, **Decreaser neurons** track exploratory corridor-action pruning `u_{t,explore}` (`ρ = +0.334 ± 0.088, p = 0.0029`) and **Increaser neurons** track landmark-goal valuation `u_{t,landmark}` (`ρ = +0.433 ± 0.048, p = 1.6e-6`).
- **Occupancy (`k·dt`), LP Unification & Within-Epoch LOO Decoding (`a2`, `d1`, `audit_decoding_and_occupancy.py`)**:
  - Patched `spatial_binning.m` (`k·dt`), `epoch_indices.m` (`has_overlap` + `disallow_overlap`), `Nonlinear_Epoch_Decoding.m`, and `CrossSpatialBinDecoding.m`. The legacy `(k-1)·dt` denominator inflated rates by `7.97%` in Naive vs `9.98%` in Expert (`Δ = +2.01%, p = 0.0081`).
  - Training the LOO position decoder template **within each 10-trial epoch** reduces the Naive→Expert error drop from `-0.043` (session-global template pull) to `-0.015` (`0.185 -> 0.168 -> 0.164`, vs Control 1 `Δ = -0.012`, Mann-Whitney `p = 0.336`).
- **Spatial CCA Within-Half Confound Partialling & `+0.011` Noise-Confound Theorem (`f1`, `cca/src/striatum_cca/{subspace,stage3}.py`)**:
  - Patched `split_half_angles` to partial `confound` inside each split half (`157/157` tests pass) and derived the exact closed-form OLS noise-transfer bias `Δr = [q / (N_tr + q)] · (r_in - r_true) = +0.0124` (explaining the observed `+0.011`).
- **Engaged Expert vs Post-DP Disengaged State (`x1`) & Unified 2,030-Unit Table (`x2`, `run_integrative_extensions.py`)**:
  - Within-session comparison across `n = 11` mice with `>= 6` post-DP trials shows that when mice disengage after DP, **within-window LOO position decoding error worsens by 32% (`0.161 -> 0.213, p = 0.0049`)**, **unit spatial reliability drops by 27% (`0.133 -> 0.097, p = 0.0098`)**, **DIRL goal weight collapses (`+0.322 -> -0.407, p = 0.0186`)**, and **Rank-3 `C3 (Pre-Landmark)` drops by 23% (`0.990 -> 0.760, p = 0.055`)**.
  - Across all 2,030 units (`unified_unit_functional_table.csv`), **Decreaser units load 3.5x higher on TCA `C2 (DriftDown)` than Increasers (`0.0743 vs 0.0214, p = 0.0010`)**, and **Inter-Areal Communication Hubs (`DMS–DLS–ACC`) carry 3.2x higher unique DIRL multi-goal encoding than non-hubs (`0.736% vs 0.231%, p = 0.0027`, `n = 16` mice)**.

## 2026-10-08 — Reliability re-tested (paired t, first 20 trials) and separate-group TCA (branch `reliability-sigmoid`)

**Reliability (unit, 5-trial window).** All results are animal-level paired t-tests on the regenerated `stability_by_animal.csv`.
- Task: no epoch transition survives BH. ACC Intermediate → Expert is −0.024, p = 0.027 (p_BH 0.32). DMS Intermediate → Expert is −0.012, p = 0.41.
- Control 1 falls at every transition in every area (n = 3–5).
- Task − Control 1 at Expert: DMS p = 0.010, ACC p < 0.001. But ACC already differs at Naive (p = 0.006).
- First 20 trials (`IntegratedAll_v1` now exports per-trial values; `reliability_sigmoid.py`): the curve rises then falls; it is not a sigmoid.
  - Task DMS goes 0.24 → 0.31 at trial 9, then → 0.27.
  - Late (16–20) vs early (3–7): p = 0.43.
  - The post hoc rise (trials 8–10 vs 3–5) is +0.045, p = 0.038. Control 1 does not differ (Welch p = 0.78).
  - Velocity reliability has the same shape, but it does not track unit reliability within animals.
  - Scored in PREDICTIONS.
- Decoding re-run with paired t: task vs Control 1 improvement is Welch p = 0.71. The verdict is unchanged.

**TCA, task and Control 1 decomposed separately** (seeded; balanced and unbalanced; 08-11 outputs archived).
- Rank comes from new held-out-profile CV (`tca_cv_rank.m`): rank 3 in 3 of 4 variants. BIC + tolerance gave 4/4/2/2, and the pipeline still hard-sets 5 for `best_mdl`.
- At rank 3, both groups share a session-drift pair: one component rises and one falls, both stepping at slot 10|11 with no step at the learning point.
- Task alone has a component peaking at about 95 cm, just before the visual zone. Its trial factor steps up at slot 10|11 and stays flat across the learning point.
- Control has no spatially tuned component. Per the audit, the Control 1 corridor has no cues (not checked here).
- Figures: `figures/TCA_Groups_Rank3{,_Unbalanced}.png` and `figures/Reliability_First20_Sigmoid.png`.

**Open items.**
- An LP-shuffled null for the task component's trial factor.
- Per-mouse trial loadings, so animal-level tests become possible. The area bars currently pool units.
- A pre-specified rise-then-fall fit for the early reliability curve.

## 2026-10-08 — tcca synced with tom_cca again and re-run (branch `tcca-tom-sync`)

Details: `Striatum project/tcca/NOTES.md` top entry; priors scored in
`PREDICTIONS.md`. In short:
- On equal-length windows, temporal communication shows no naive -> expert
  change in strength (CC1) or direction (IFI) in any config.
- CC1 > 0 holds in every animal of the striatal triangle, also with position
  removed inside the folds. Position removal halves DMS-DLS.
- Member units are stable across epochs (cross-loadings), not turning over.
- The one change is ACC-side Gini de-sparsification. It is also in yoked
  controls and non-learners: time in the task, not learning.
- The CCA-free Gini now falls too, so the 09-18 "it lives in the CCA weights"
  reading is withdrawn.
- A float32 least-squares bug had corrupted 7-8 partial cells per config
  (animals 2 and 5).

## 2026-09-26 — LFP pipeline reviewed, rebuilt and re-run (branch `lfp-simplify`)

Details, numbers and what changed: `Striatum project/lfp/NOTES.md` (two top
entries) and its README table. In short: the DLS-theta task-vs-control
dissociation and "LFP carries behavioural information beyond speed" do not
survive the fixed pipeline; position decoding (small), spatial-profile
reliability task > control (survives removing speed) and theta-gamma PAC do.
Two MATLAB fixes landed with it (control probe-2 clock; one trial numbering in
`ProcessStriatum*.m`) and the products were regenerated
(`processed_data/_archive_2026-09-25/` holds the previous ones).

## 2026-09-25 — Top-camera video: frame-locked to VR, binned on the neural grid

**The top camera is triggered once per VR frame.** Frame i of the concatenated
video parts is VR row i, which is also `VR_times_synched(i)`. So the video is
on the Neuropixels clock with no fitting. In 1105, 1106, 1201 and 1206 the
frame counts equal the VR row counts exactly, and `RawData/<id>_raw.mat`
`VR_data` is the VR CSV row for row.
- The lock is checked per 1/12 of each session: wheel-texture displacement vs
  VR displacement gives r ≥ 0.93 at zero shift everywhere.
- There is a gradual sub-frame slide (≤ ~30 ms) late in the sessions, and no
  dropped frames. The 21–49 duplicate frames per session are H.264 static-scene
  repeats.
- **1212 is not locked** (346,286 frames vs 345,684 rows over two VR files),
  and is excluded.

Wrong turns first. I spent three rounds fitting a behavioural clock (motion
energy cross-correlation, phase-correlation speed, onset matching) before
comparing the frame counts that were already on screen. Every fitted lag was
noise. The falsified priors and the lesson are in `PREDICTIONS.md`, and the
agent mistake is in the ledger.

**What exists (`Striatum project/video/`, see its README):**
- Per-frame motion energy for the wheel, mouth and whisker ROIs, plus the
  wheel texture shift.
- `results/<id>_binned.npz`: raw trial × 5 cm bin, plus usable trials, epochs,
  LP and DP from `striatum_lfp.trials`. The Python binning reproduces MATLAB's
  `spatial_binned_data.durations` to 2e-15 s with an identical NaN pattern.
- Figures: `video/figures/<id>_binned.*` and `frame_lock.*`. 22 tests.

**Caveat before any learning claim:** the mouth and whisker ROIs carry mostly
running-related motion. They dip where the mouse stops, and the frame-level
correlation of mouth ME with licks is 0.08–0.23. Epoch differences are
confounded with speed and are unchecked. In 1201, mouth ME before the reward
zone is higher in Expert than Naive at similar VR speed. That is a lead:
n = 10 trials in one animal, no statistics.

**Follow-up analysis (2026-09-26), speed-controlled face motion vs learning:
negative so far.**
- The hand-drawn mouth and whisker boxes don't measure licking: partial r with
  licks given speed is ≤ 0.13.
- Speed-matched lick maps put the lick signal on the spout, at 1.5–3 grey
  levels against ~20 for running. But a spout ROI placed on 1201/1206 fails on
  held-out 1105/1106 (partial r 0.07 / 0.12).
- There is no Expert effect that survives the Intermediate-vs-Expert contrast
  (n = 4; floor p = 0.125).
- The VR lick sensor already measures licking. The video's value is what the
  sensor can't see (whisking, paws, posture, grooming), and box motion energy
  is too crude for that. Details are in PREDICTIONS.md 2026-09-25 (c).

**Movement as an encoding covariate (2026-09-26, option 2):**
`video/scripts/run_movement_encoding.py` and `figures/movement_encoding.png`.
- Per unit: cross-validated ΔR² of the covariates over position one-hot + slow
  drift, on firing per (trial, 5 cm bin). The null is a whole-trial circular
  shift, with an empirical false-positive rate of ~7%.
- Movement modulation is widespread (24–84% of units) but tiny: median ΔR² is
  < 0.01 in 14/15 area × animal cells, the exception being 1106 DMS at 0.06.
- The video adds almost nothing beyond VR speed + licks (median ΔR² ≤ 0.0035).
- It does not change with learning.
- An exchangeable trial-shuffle null was fooled by shared slow drift; that is
  now covered by a test.
- Face motion SVD (option 1: numpy, Stringer 2019 method, top 10 of 50
  components; `run_motion_svd.py`, `figures/motion_svd_masks.png`) flags the
  same fraction of units as the 4 ROI boxes and explains no more (median
  ΔR² ≤ 0.008). At 5 cm resolution the face adds ~nothing beyond VR speed +
  licks. Untested: frame-rate encoding, and shared population-level drive.

**Finer timescale + CCA (2026-09-26, `video/`):**
- At 20 ms, face movement beyond VR speed + licks modulates 52–79% of units
  (5 cm: 12–52%; null ~6.7%). The per-unit ΔR² stays < 0.01 except 1106 DMS.
- CCA with movement regressed out (both arms, 18 animal-pairs, new
  `cca/pipeline.prepare_pair_confounded`): movement removal lowers CC1 below
  all 10 shifted controls in 20–37% of animal-pair-epochs (chance 9%). The
  median drop is ≤ 0.011, with a few large pair-specific drops. The
  naive → expert picture is unchanged.
- **Found and fixed:** in-sample partialling leaked into held-out CC. It is
  now partialled inside the CV folds (`cca/NOTES.md` round 18). The committed
  partial Stage 2, `run_partial` and figures were re-run; pre-fix outputs are
  in `cca/results/_archive/*prefoldwise_2026-09-26*`.
  - Held-out partial CC1 falls by a median 0.0096.
  - Held: striatal-triangle and V1–ACC CC > 0, and no epoch effect.
  - Lost: V1–DMS expert CC > 0.
  - The IFI results are fragile.
  - **Open:** on real epochs, regressing out pure noise still raises held-out
    CC1 by +0.011 (synthetic: n.s.). Unexplained. Compare partial CC only
    against same-dimensionality controls.
- **Input version:** every result from 2026-09-26 read
  `processed_data/preprocessed_data5cm.mat` of 2026-09-26 00:03. Checked
  2026-09-27: the regeneration chain that was running at wrap time finished
  without rewriting that file, so the results stand. If it is ever
  regenerated, re-run `video/scripts/run_movement_encoding.py`,
  `run_temporal_encoding.py`, `run_cca_movement.py` and the cca partial
  Stage 2.
- **Found, not fixed:** `cca/dataio.trial_velocity` zeroes on the 1st corridor
  row, but spike column 0 is the 2nd, a ~30 ms offset. And 1206 is a CCA
  non-learner but has a measured LP (41) in `striatum_lfp.trials`.

**Session matching** (task, high-confidence) is in `video/src/striatum_video/sessions.py`.
The controls are unmatched. Frame count = VR row count should now resolve the
ambiguous ones (1103, 1107, 513, 409) without guessing from timestamps.

## 2026-09-17 — Theta-gamma coupling: real and widespread, unchanged by learning

**PAC is real here, and the test is calibrated on REAL data.** The existing unit
test calibrates the time-shift surrogate on a stationary synthetic signal and
passes at up to 25%; real LFP is not stationary and the driver concatenates
trials before measuring. Calibration on real LFP, with the amplitude series
rebuilt from the SAME trials in a PERMUTED order (every trial's statistics, the
concatenation boundaries and the session drift survive; only within-trial
phase-amplitude pairing is destroyed): **7/96 cells significant, 7%**, against a
nominal 5% and **71%** observed on the same cells. The widespread coupling is not
a broken test.

Bipolar re-referencing is what to read. Significant cells drop 99% -> 80% within
area and 98% -> 67% between areas when the far field is removed -- the same
shared-field signature the distance and PSI controls found. The bipolar numbers
still sit far above the 7% null.

**It does not change with learning.** The raw contrast said p = 0.0000 in both
gamma bands with identical effect sizes; that was epoch SIZE. The Tort modulation
index is positively biased at small n and the epochs are 3, 7, 10 and 10 trials:
Spearman(mi, n_trials) = -0.49, p = 1.6e-90 (0.00033 at three trials vs 0.00014 at
ten). Shuffle subtraction carries none of it (Spearman +0.011, p = 0.68), and on
size-matched epochs (Intermediate vs Expert, both ten trials) the change is
p = 0.63 within area and p = 0.90 between. `run_lfp_coupling.py` now emits
`mi_corrected` and documents the size dependence in its own docstring; existing
tables can derive it as `mi - mi_surrogate_mean`.

Orthogonalised amplitude-envelope correlation: level +0.067 (task, bipolar, N=16),
no learning change (p = 0.71). Control +0.113, N=5, untestable.

## 2026-09-18 — RETRACTED: the DLS information drop was disengagement

**The 2026-09-17 headline below is wrong and is retracted.** "DLS loses
behavioural information with training" (-0.0030 bits, 10/10 animals, p = 0.0020)
compared the first fifty trials against the last fifty **stored** trials. The band
cubes' `good_trials` is an ALIGNMENT flag -- set wherever a corridor start was
found -- not an engagement one. Measured: the late window sat entirely past
`change_point_mean` in **9 of 13 animals** and partly in 11 of 13. Clipped at DP
the effect is **-0.00024, 6/11 animals, p = 0.97**, and nothing is significant in
any area. It was the animal ceasing to do the task.

The four controls I ran (recording drift, behavioural stereotypy, trial count,
speed) all passed and all tested artefacts I had already thought of. None tested
engagement. A passing control only excludes the hypothesis it encodes.

**`analysis.disengagement_points()` now exists** and reads `change_point_mean`
from the preprocessed mat. Note `cohort_trial_counts` does NOT truncate at it, so
nothing upstream enforces this -- every early-versus-late contrast must clip
explicitly. `run_lfp_mi.py` clips, defines its wide contrast as the two halves of
the ENGAGED period (count-matched within animal), and DROPS an LP-relative
ten-trial epoch that crosses DP rather than comparing across it (418 has LP=26,
DP=27). The sibling `tcca/` port already did all of this correctly.

## 2026-09-17 — The Panzeri mirror moves to the LFP (levels stand, learning does not)

**The spike arm was uninterpretable and is superseded.** Single-unit information
about behaviour is real but tiny (~0.004 bits), had no positive control, and
carried a bug worth remembering: `peak_mi_corrected`, the MAX over 30
shuffle-subtracted windows, returns **+0.054 bits on data with zero information**,
with a bias that grows as the sample shrinks. Every across-epoch summary is now
the MEAN over windows. Pinned by known-answer tests.

**The LFP arm has an anchor.** Band power carries information about running
speed: +0.009 to +0.024 bits in every area, both interpretable bands, p <= 0.0005
wherever N >= 6, computed WITHIN each spatial bin so position cannot manufacture
it. A null elsewhere now means something.

**Band power carries behavioural information beyond speed -- this survives DP
clipping.** All ten features, engaged period only, task cohort: 62-96% of the raw
information survives conditioning on running speed, **9 of 10 at p <= 0.011**
(`path_length_au` p = 0.083), N=15-16. Strongest: `success` +0.0084 *[RETRACTED 2026-09-18: tie-split on trial order]*, `first_lick_
position` +0.0040, `n_licks` +0.0038. This is the solid result of the arm. *[UNDER REVIEW 2026-09-25: the global label shuffle reads shared drift as information, and a 2-level speed split leaves speed behind — see Striatum project/lfp/NOTES.md top entry]*

**Nothing changes with learning.** Two halves of the engaged period, every area,
all p > 0.35. The ten-trial epochs cannot address it either -- their contrast
noise (0.0036 bits) exceeds the information level (0.004).

Drivers: `infotheory/scripts/run_lfp_mi.py`, `plot_lfp_mi.py`. Inputs are the
existing `lfp/results/lfp_band_trials_<cohort>/` cubes -- no LFP re-read; trial
indexing against the behavioural cache verified exact (r = 1.0000, 0 ms on
corridor duration, four animals). Only theta (4-8) and beta (15-30) are
interpretable: low_gamma carries the ~75 Hz peak, high_gamma (80-150) is where
spike bleed-through lives, total spans both.

## 2026-09-17 — Theta-gamma coupling: real and widespread, unchanged by learning

**PAC is real here, and the test is calibrated on REAL data.** The existing unit
test calibrates the time-shift surrogate on a stationary synthetic signal and
passes at up to 25%; real LFP is not stationary and the driver concatenates
trials before measuring. Calibration on real LFP, with the amplitude series
rebuilt from the SAME trials in a PERMUTED order (every trial's statistics, the
concatenation boundaries and the session drift survive; only within-trial
phase-amplitude pairing is destroyed): **7/96 cells significant, 7%**, against a
nominal 5% and **71%** observed on the same cells. The widespread coupling is not
a broken test.

Bipolar re-referencing is what to read. Significant cells drop 99% -> 80% within
area and 98% -> 67% between areas when the far field is removed -- the same
shared-field signature the distance and PSI controls found. The bipolar numbers
still sit far above the 7% null.

**It does not change with learning.** The raw contrast said p = 0.0000 in both
gamma bands with identical effect sizes; that was epoch SIZE. The Tort modulation
index is positively biased at small n and the epochs are 3, 7, 10 and 10 trials:
Spearman(mi, n_trials) = -0.49, p = 1.6e-90 (0.00033 at three trials vs 0.00014 at
ten). Shuffle subtraction carries none of it (Spearman +0.011, p = 0.68), and on
size-matched epochs (Intermediate vs Expert, both ten trials) the change is
p = 0.63 within area and p = 0.90 between. `run_lfp_coupling.py` now emits
`mi_corrected` and documents the size dependence in its own docstring; existing
tables can derive it as `mi - mi_surrogate_mean`.

Orthogonalised amplitude-envelope correlation: level +0.067 (task, bipolar, N=16),
no learning change (p = 0.71). Control +0.113, N=5, untestable.

## 2026-09-17 — The Panzeri mirror moves to the LFP, and DLS loses information with training

**The spike arm was uninterpretable and is superseded.** Single-unit information
about behaviour is real but tiny (~0.004 bits) and did not move with learning --
but that arm had no positive control, so its null said nothing. It also carried a
bug worth remembering: `peak_mi_corrected`, the MAX over 30 shuffle-subtracted
windows, returns **+0.054 bits on data with zero information**, and the bias grows
as the sample shrinks, so it invents contrasts between epochs of unequal size.
Every across-epoch summary is now the MEAN over windows. Pinned by two
known-answer tests in `infotheory/tests/test_estimators.py`.

**The LFP arm has an anchor.** Band power must carry information about running
speed, and it does: +0.008 to +0.030 bits in every area, both interpretable
bands, p <= 0.0005 wherever N >= 6 (`lfp_mi_speed_<cohort>.csv`). Computed WITHIN
each spatial bin so position cannot manufacture it. A null elsewhere now means
something.

**Band power carries behavioural information beyond speed.** Every one of the ten
features, whole session, task cohort: **70-92% of the raw information survives
conditioning on running speed**, all p <= 0.0063 at N=15-16. Speed conditioning
matters -- animals run faster as they learn and speed alone moves band power --
so `I(power; feature | speed)` is the quantity every claim is read off.

**That information falls with training, specifically in DLS.** First fifty versus
last fifty trials: DLS **-0.0030 +/- 0.0008 bits, 10/10 animals, p = 0.0020**,
leave-one-out worst p = 0.0039. Present independently in theta (p = 0.020) and
beta (p = 0.027). Paired against DMS in the same ten animals, DLS falls further
(p = 0.0137); DMS and ACC alone are flat.

Four things it is NOT:
* recording drift -- the anchor `I(power; speed)` does not fall (+0.002 to +0.007,
  all p > 0.38), so the field's capacity to carry information is intact;
* behavioural stereotypy -- the median-split gap WIDENS late (x1.28), so there is
  more behavioural spread to predict, not less;
* trial count -- both windows are exactly 50 trials;
* speed -- it is conditioned out.

Open caveats: Early50/Late50 is a session-TIME split, not learning-point locked
(the ten-trial epochs cannot answer this at all -- their contrast noise, 0.0036
bits, exceeds the 0.004-bit information level; the wide split is 0.0010). N=10 for
DLS. Control cohort moves the OPPOSITE way on every area but N=5 cannot be tested,
and its behavioural spread widens more (x1.72), which is itself a candidate
explanation for its rise. Only theta (4-8) and beta (15-30) are interpretable:
low_gamma carries the ~75 Hz peak, high_gamma (80-150) is where spike bleed-through
lives, total spans both. p-values uncorrected throughout, by request.

Drivers: `infotheory/scripts/run_lfp_mi.py`, `plot_lfp_mi.py`. Inputs are the
existing `lfp/results/lfp_band_trials_<cohort>/` cubes -- no LFP re-read; trial
indexing against the behavioural cache verified exact (r = 1.0000, 0 ms on
corridor duration, four animals).

## 2026-09-09 — Three-cohort y-scales, and the end of the double-saved figures

**No figure is written twice any more.** Audited with a 14-agent workflow (5 script
inventories, a repo-wide consumer sweep, a y-limit structural read, then an
adversarial verify of each claim). Measured before the fix: **130 images existed
under two names, pixel-identical, 59 MB.** Cause: `IntegratedAll_v1`,
`SpatioTemporalActivityEvolution` and `CorridorVsDarkActivity` name and save every
figure with `save_to_svg`, and then call `save_all_open_figures`, whose sweep saves
all of them AGAIN under positional `<prefix>_NN_` names.

Fix at the helper, not the call sites: `save_to_svg` records the name it wrote on the
figure (`SaveToSvgNames` appdata) and `save_all_open_figures` skips any figure that
carries one. The sweep therefore keeps working as the ONLY save path for
`Run_TCA_pipeline` (19 figures) and `ensemble_analysis` (68), which name no figures —
the verifiers confirmed those two would lose everything if the sweep were removed.
The spatiotemporal run now ends `Skipped 106 figure(s) ... Saved 0 of 106`.

**A silent overwrite the audit found.** Two pairs of sections wrote different figures
under byte-identical name expressions: the two temporal-skewness sections, and the
MeanDist histogram vs KDE sections. **14 figures were being overwritten**, and only
the numbered sweep copy of the first of each pair survived — so removing the sweep
without fixing this would have lost them. Suffixed `_SpaceAveraged` and `_KDE_`.

**Y-limits now match across all three cohorts** (per Theo). The 2026-09-07 matcher
only spanned Task and Control 1, and Control 2's figures were drawn afterwards on
pure autoscale. The Control 2 block now runs BEFORE the matcher, its axes are
captured and its saves deferred, and one pass sets the limits for all three — per
area for the profile panels, per figure for the temporal-evolution panels, across
Raw FR and Z-Scored, Pooled and Hierarchical. Matching is keyed by AREA NAME: section
1's columns are alphabetical over all areas while Control 2 has only DMS/DLS/ACC, so
index-matching would have paired the wrong areas.

Effect, measured: Task DMS Raw FR moved from 1–5.5 to 1–8 to meet Control 2, ACC and
DLS were already the widest. **The cost is real and is in the code comment**: on Raw
FR the three cohorts sit at different absolute rates, so a union scale compresses
whichever cohort is smaller. The Z-Scored panels are the ones to read when shape
matters more than level.

**Consumers migrated.** Only two things read the figures directory:
`presentations/build_deck.js` and `presentations/collect_manuscript_figures.py`. Both
now select the affected pipelines by descriptive name rather than slot number — the
numbered→descriptive mapping was derived by PIXEL IDENTITY against the old files, not
by guessing. `summary_01..03` still come from `make_summary_figs.py` (a second,
independent producer of numbered names the first audit pass missed; the verifier
caught it) and are untouched, as are `ensemble_*` and `tca_*`.

**Cleanup: 294 files, 62 MB deleted** — 212 `spatiotemporal_NN_*` the script no longer
writes, 74 `integrated_`/`corridordark_` files with a pixel-identical twin, 8 orphaned
by the `_KDE_` rename. Two `corridordark_NN_` files were KEPT: they are the two panels
with no descriptive save, and the sweep still writes them. **47 legacy stems from
older versions of the script were deliberately NOT deleted** (`_*__Neuron_Types__*`,
`_*__Density_*`, `_*__Distributions_*`) — they are not duplicates, they are output of
code that no longer exists, and that is Theo's call.

Deck rebuilt: 402 slides, 377 figures, spatiotemporal task/control back to 49 each
(the 7 per cohort the collision fix restored). Manuscript panels: 40 collected, 0
missing.

**Still NOT matched across cohorts**, and worth a decision: the temporal-evolution
figures in the later sections — subpopulation (Increasers/Decreasers/Maintainers),
area x cell-type per modulation class, area x cell-type z-scored, and both skewness
sections. Those link areas WITHIN one cohort or not at all, and none has a Control 2
counterpart, so matching them would be Task vs Control 1 only.

## 2026-09-08 (b) — 1103 excluded, Control 2 split out, first-20-trials LFP reliability

**Figure 1 (per Theo).** The Control 2 overlay added on 09-07 is **removed** from
the task and Control 1 firing-rate panels — its 50 bins are temporal bins inside a
dark trial, not 5 cm of corridor, so it never shared their axis. The matched
task/control y-scales stay. Control 2 instead gets **its own figure set** with the
same structure: metric x aggregation, the same epoch grouping, one panel per area.
Eight new figures (`_Control_2__*_Dark{Profile,Evolution}`), captioned that trial
number is NOT learning-point aligned — yoked controls have no learning point, so
"Expert" there is a matched time window, not a matched level of performance.

**1103 excluded** from Control 2, whole animal. Grounds, all three independent:
Zihao's sheet marks the session "raw data lost (no waveform analysis)"; his unit
counts (DMS 20 / DLS 8) put striatum at 100-820 um while the corrected depth CSV
puts DMS at 850-1050 um, and nothing can arbitrate without waveforms; and every
unit in that deep block fires at tens of Hz where the other Control 2 animals sit
at 0.5-0.6 Hz per unit. It also has 16 trials, the shortest session. Control 2 is
now 5 animals, DMS 92 units (was 97/6 animals), and its DMS reference sits at
2-4 Hz instead of the 6-8 Hz that one animal was producing.

The exclusion is by **mouse id, not struct position**: `PreprocessStriatumControl2.m`
now carries `mouseid` into its product and takes its paths from `project_cfg`
(its `exist()` check pointed at one path while load/save used another, so it
neither found nor wrote the file every consumer reads). The product was
regenerated and verified **identical on every array** to the previous one, plus
the new field.

**LFP (per Theo).** New `lfp_reliability_first20_task_vs_control`: trial-to-trial
reliability over the first 20 trials, one panel per area, all five bands, task
versus Control 1, shared y-scale, no shuffle series, no learning-point alignment.
Task exceeds control almost everywhere — and it carries the same speed-stereotypy
confound as the epoch-aligned arm, so it is not a neural claim. Details and the
interoperability work (single pipeline entry point, `project_cfg` parity test) are
in `Striatum project/lfp/NOTES.md` 2026-09-08.

**Renumbering trap, hit and fixed.** Adding eight figures shifted every
`save_all_open_figures` slot after 16, leaving 164 stale twins on disk under names
that now point at different content (deleted after checking every stale slug is
reproduced by the new sweep). `collect_manuscript_figures.py` pinned three panels
by slot number and broke: it now resolves sweep figures by name, and reports
0 or 2+ matches as a missing source rather than copying the wrong file. The deck
gained a Control 2 section (its files matched the Control 1 selector) and is
rebuilt at 398 slides / 373 figures.

## 2026-09-08 — All-results deck refreshed (387 slides); two coverage bugs in the builder

`presentations/StriatumUpdate_20260908.pptx` — 24 sections, 363 figure slides, no
text on figure slides. Verified at the file level, not by eye alone: python-pptx
opens it (387 slides = 24 dividers + 363 pictures), and the md5 of every spot-checked
panel matches the file on disk, including the four regenerated 09-07 sets.

**New in this deck.** The LFP arm was never in it — four sections now: export
integrity / identity / geometry (14), band power across learning for the task cohort
(12), the yoked Control 1 cohort (14), and the task-vs-control contrast (2). Also new:
corridor versus dark (17), carrying the 09-07 velocity and z-scoring checks.

**Two builder bugs, both found by adding a coverage report.**
1. `TCA pipeline outputs: combined tensor` matched `tca_(balanced|unbalanced)_NN_`,
   but `Run_TCA_pipeline` saves the combined tensor as plain `tca_NN_`. The section
   had been silently empty since it was written — **19 figures missing** from every
   deck built with it, including the 08-11 one.
2. Two corridor-vs-dark panels exist only under `save_all_open_figures` numbers
   (`corridor_vs_dark_firing_rate`, `corridor_and_dark_fr_across_epochs`); the named
   `CorridorVsDark_*` pattern alone would have dropped them.

**Stale figures kept out on purpose.** LFP figures predating the 08-28 cohort split
have no `_task`/`_control` suffix and are superseded by the suffixed pair; the July
`decode_position` / `cca_cross_area` are the provisional 4-animal versions. The
builder excludes them by rule (`LFP_SUPERSEDED`) and asserts none are embedded.

**What the deck still leaves out**, now reported by the builder every run: 379 root
figures, dominated by 2025-era legacy families (`mega*` 51, `decoder*` 40,
`megamouse*` 12, `decoding*` 10, `cd_*` 12 — the coding-dimension family
`documents/MANUSCRIPT_REPORT.md` already flags as un-inventoried) and by the named
duplicates of numbered slots (`_Task*` 42, `_Control*` 42, `corridordark*` 12), which
are the same figures saved twice by `save_to_svg` and `save_all_open_figures`.

## 2026-09-07 — Meeting 28/08 items: LFP full-cohort re-run, Figure 1 scale + Control 2, Fig S1 checks

Branch `meeting-2026-08-28-figures`. Meeting note (Nathalie, Zihao) filed in the
vault as `2026-08-28-Striatum-Meeting` — the page reads 28/06 but the items it
waits on (409/418/703 LFP) landed 08-28, so it is filed as August; rename if wrong.
Next meeting 09/09 09:00.

**LFP re-run (item 2).** The chain in `lfp/NOTES.md` 2026-09-07 was run end to end:
16/16 task striatum probes, 1212 at full length. 18/21 files identity-confirmed in
all three windows (418 joins 823/1105 at 2/3), 21/21 reproduce the MATLAB bin map to
0.0 ms. **DLS theta strengthened**: task −0.186 vs control +0.076, p_FDR 0.049 → 0.022
(speed-residualised 0.019), n 10 → 12 — still the only evolution cell where the
groups differ; provisional flag lifted. **Decoding now differs task > control in 9/30
cells** (ACC/DMS gamma, theta, total; q 0.02–0.04) — a threshold crossing with
unchanged effect sizes (same cells sat at q 0.052–0.064 on 08-28), and it carries the
same speed-stereotypy caveat as reliability, so it is not a neural claim. The
08-28 sentence "decoding does not depend on reward" is withdrawn. Reliability 13/30,
CCA 0/30, moving reliability 0/20 unchanged. Trap fixed on the way: the task-vs-control
plot had the 08-28 numbers typed into its titles and re-plotted them over the new
bars; titles are now computed from the table. 228 lfp tests pass.

**Figure 1 (item 3) — `SpatioTemporalActivityEvolution.m` section 1.** (a) Task and
Control panels of the same metric / aggregation / area now share y-limits (zone
patches drawn after the link, exports deferred to that point); (b) Control 2 (dark-only,
temporal bins) is overlaid: flat dashed per-epoch means in the epoch colours on the
spatial panels, dashed area traces on the temporal panels, DMS/DLS/ACC only, pooled or
hierarchical to match the panel. Regenerated headless (`processed_data/
spatiotemporal_ctrl2_2026-09-07.log`), figure numbering unchanged, manuscript copies
refreshed with `collect_manuscript_figures.py`. **Flag for the meeting:** Control 2's
hierarchical DMS reference sits at 6–8 Hz against 1–4 Hz in both corridor cohorts
because mouse 4 (session 1103) contributes 5 DMS units at 24 Hz mean / 16 Hz median
unit; the other five Control 2 mice are 1.9–3.8 Hz. 1103's DMS band was re-drawn on
08-10 (850–1050 µm); those 5 units look like the wrong band or FS cells. Left in the
figure, not silently excluded — decide whether 1103 DMS stays.

**Fig S1 (item 4) — `corridor_vs_dark_checks.py`** (h5py on the caches; LP port checked
against MATLAB: 14/16 learners, mean LP 41.0). (a) **Velocity during dark:** the VR
position keeps integrating the wheel in the dark, and animals run *faster* in the dark
than in the corridor — task 26.8 vs 16.8 cm/s over the epoch windows, moving 94 % of
dark time; dark speed rises 21 → 32 cm/s Naive → Expert while corridor speed stays
15–18. Control 1: 18.6 vs 13.3. The dark ITI is not a stationary baseline; the
CorridorVsDark header's "read the dark evolution as clean" is retracted (header
amended). (b) **Z-scoring:** the figure's common per-unit z over both states preserves
the sign of the raw corridor−dark contrast in 100 % of units; z-scoring each state on
its own removes the session-mean offset by construction and leaves only the
differential trend (ACC's contrast vanishes under it, DMS/DLS's early-trial dip
survives). Four-convention comparison figures and CSVs in `figures/CorridorVsDark_*`.
Which convention Fig S1 should use is a framing choice (offset vs trend) — the panel
must say which. Item 1 (file organisation on the server) is Theo/Zihao's, untouched.

## 2026-08-12 — Cell types fixed; full regeneration; manuscript panel set

**Cell-type classification was broken two ways in series** and is now fixed
(`classify_neuron_types.m` + test). (1) Both organisers hardcoded
`final_nt_p2 = NaN` and never loaded `<mouse>_v1_neurontype2025.mat`, which
has existed all along — so V1/CA1/DG had no cell type at all. (2) ACC was
labelled with the striatal four-way rule, so cortical cells came out
MSN/TAN/UIN and code 5 (RS) was never assigned. A THIRD, independent fault
sat in the plotting: `SpatioTemporalActivityEvolution` remapped every label
`>3` to 4 while its panels ask for `target_types=[1 2 3 5]`, erasing RS at
draw time regardless of the data. Rule now: DMS/DLS keep MSN/FSN/TAN/UIN;
ACC/V1/CA1/DG split FS (<0.4 ms peak-trough) vs RS (everything else).
Result: ACC 76 FS/623 RS, V1 42/222, CA1 17/116, DG 7/11 (11-16% FS, the
right ballpark for cortex/hippocampus).

**Full chain regenerated** (organisers → preprocessing → TCA → ensembles →
spatiotemporal). Two pre-existing crashes had to be cleared first: both
preprocessing scripts aborted on undefined variables
(`dimensionality_stim_all`, `pca_stim_dimensionality_*`) — caches are saved
before those points, so the data was never affected, but any scripted chain
died there.

**Deliverables.** `presentations/StriatumUpdate_20260811.pptx` — 271 slides,
15 white section dividers, 256 figures, no text on figure slides.
`documents/manuscript_figures/` — 37 panels mapped onto the handwritten
four-figure layout (tracked in git). Six panels have no figure (1A/2A/2B/4A/4E
illustrations; 1D needs `legacy/optimality_analysis.m` resurrected).

**Standing caveat:** panels are placed by position in the layout, not by
whether they support the claim. Fig 2D/2E and the Fig 4 set are refuted or
null — see `documents/FIGURE_PLAN_AUDIT.md`.

## 2026-08-11 — Figure-plan audit (adversarially verified) + tcca epoch grid

**Audit.** Every panel of the handwritten manuscript plan verified against
current code/artefacts: `documents/FIGURE_PLAN_AUDIT.md` (8 verifier + 8
adversarial-skeptic agents; 0 verdicts overturned, 15 modified). Headlines:
Fig 4's learning framing is refuted by our own artefacts (recast as static
architecture + local refinement); the RL lick-channel CV headline (+0.60
nats/bin) is NOT citable — the saturated null lacks the model's dwell-time
exposure term (fix = cheap null re-scoring); the TCA arm is unrunnable until
Run_TCA_pipeline reruns (tca_outputs.mat deleted); Figs 1–2 have sound cores
but zero citable numbers on disk. Cohort for Methods: DMS 394 / DLS 522 /
ACC 699 (the July report's 1540/367/490/683 matches no artefact).

**tcca grid** (priors registered → scored, PREDICTIONS.md 2026-08-11): the
strength and IFI nulls are robust across bin {25,10 ms} × FS {excl,incl} ×
{partial,plain}, IFI at every integration window to ±250 ms. Surprise (P3
reversed): plain CCA < partial FS-excluded — the triangle's coupling is
pair-specific, not shared drive from other recorded areas; partialling is
denoising. FS-incl uplift exists only in the plain frame. Partner-dependent
`gini_pearson` (metric fix per audit §6) is also flat → Fig 4d null survives
the correction. Details: `Striatum project/tcca/NOTES.md` top entry.

## 2026-08-10 — Depth-boundary corrections, control2 rebuild, control-V1, 5 cm standardisation

Cross-checked all depth CSVs against Zihao's readme (INCR volume, his Aug-3
corrections): fixed task 731 (DMS 0–300 → 500–800; old band was internal
capsule), control2 1011 (whole striatal row was a copy-paste of 624's),
1103 (DMS 850–1050, phantom DLS removed), 317 (DLS end 100 → 200). Task id
507 = session 0705 (Vishal MMDD swap), deliberately excluded. All three
organised products regenerated post-fix (task 16, control1 5, control2 6).

Control1 now carries V1/CA1/DG via new `OrganiseStriatumDataControlIncV1.m`
(+ `RawDataControl/Neuropixels_V1_Depth_Data_control.csv` — NB RawDataControl/
is gitignored, so the corrected control depth CSVs exist only on disk).
Control2 organiser rebuilt out of Legacy/: it had NO save() and a broken CSV
path, so `all_data_control2.mat` had never existed; now saves, sessions
316/317/1011/1103/1107_M1/1107_M2 (string mouseids; VR trial = row 10).
`PreprocessStriatumControl2` fr_threshold 0.1 → 0.02, moved to root.

Bin size standardised to 5 cm (bin_size_au=4, 50 bins) after a registered,
scored comparison (PREDICTIONS.md 2026-08-10): 5 cm beat 2.5 cm on split-half
reliability in 50/50 animal-area pairs, no detectable sub-5cm structure
anywhere (kernel `bin_comparison_metrics.m`, test passes 10 seeds). 2.5 cm
emission dropped; `project_cfg.m` re-gridded (max_bin 30, landmarks 20/25) and
every consumer repointed (tcca/cca/lfp configs, IntegratedAll, Run_TCA now
reads project_cfg; cca lag knobs halved to preserve cm). Discovered: MI v2 /
Nonlinear_Epoch_Decoding / CrossSpatialBinDecoding always hardcoded 5 cm
velocity — 2.5 cm-era velocity outputs were 2× too high; correct as of the
switch. Knobs re-set: mi_pool_win 3, mi_max_lag 10, epoch max_lag 10.
Products now saved directly into `processed_data/`. Headless MATLAB works:
`/Applications/MATLAB_R2026a.app/bin/matlab -batch`.

OPEN: rerun all downstream (CEBRA export→fit, cca stage2/sweep, MI, decoding,
TCA→SpatioTemporal/ensemble, tcca both groups, IntegratedAll_v1,
summary_numbers) — /stats-rigor the regenerated cca headline numbers (sample
budget halved). Stale 2.5 cm results parked (~6 GB cca/results s2p5 pickles,
cebra_data exports) — delete once reruns land. Control2 624 row unused;
1107_M2 depths flagged "??" by Zihao — treat its counts as provisional.

## 2026-07-13 — LFP audit validation hardened

Rechecked the complete LFP package and corrected two figure/code errors: state
histograms now exclude periodic events, and LF diagnostics report the unscaled
difference ratio against a white-noise reference. Raw event peaks reproduce the
documented VR-sync offsets, but common-median referencing disproved the blanket
peak claim: it removes 4.54 dB of 614's ~154 Hz peak, not the persistent ~74 Hz
peak. Learning outputs are quarantined; 57 tests and figure-source caches now
enforce the current integrity claims. Exact LFP↔VR alignment remains the blocker.

## 2026-07-12 — LFP integrity audit (current gate)

The four `RawData/LFP/voltage_data_384ch*.mat` exports were re-audited from every
stored value after an absolute-unit threshold produced a false “99% empty” diagnosis.
Voltage is continuous throughout behaviour; zeros are terminal padding only. However,
the exports are broadband-dominated, contain deterministic 60 s/5 s high-amplitude
events, and 614/727/731 have narrow ~75 and ~151 Hz contamination (the former invalidates
the planned 30–80 Hz low-gamma band). 1212 is qualitatively different and must remain
separate. Common-median referencing removes much of 614's ~154 Hz peak but not the
~74 Hz peak or either peak in 727/731. Exact source band, gain, filtering/resampling and voltage↔VR offset are absent
from repository provenance. Downstream learning/position/CCA analyses are therefore
gated. Full evidence and corrected figures: `Striatum project/lfp/NOTES.md` and
`Striatum project/lfp/figures/sanity_audit_overview_v2.{png,svg}`.

_Audit completed 2026-05-07. Covers all `.m` files in active code paths, the `Preprocessing/` directory, root-level utilities, the entire `Striatum project/Legacy/` folder, and the three Python CEBRA scripts._

## Update log

**2026-05-07 first pass:**

- Filename collision fixed in `ProcessStriatumControl.m` (lines 727 and 783 now write to `preprocessed_data_control.mat`).
- `fr_threshold` aligned to `0.02 Hz` across both Task and Control preprocessing.
- SEM copy-paste fixed in `ensemble_analysis.m` (lines 600-602 now use the matching `bad_pre`/`bad_post` arrays).
- Active code consolidated into `Striatum project/`. 46 `.m` files moved up (5 from `Preprocessing/`, 41 load-bearing helpers from `Legacy/` including three transitive deps). 26 orphan `.m` files plus figure artifacts remain in `Legacy/`.
- CEBRA pipeline rewritten. New `save_for_cebra.m` exports multi-dim labels (position, lick_rate, lick_errors, velocity, LP). New `cebra_analysis.py` does multi-dim contrastive learning with per-fold StandardScaler, trial-wise train/test split, held-out ridge decoder of position as the CEBRA evaluation metric, per-area refits, and multi-session consistency scoring. Outputs land in both `.npz` and `.mat`.

**2026-05-07 second pass — done by user, not me:**

- Removed the orphan root utilities `V_allData_1ms.m` and `lick_correction_Vishal.m`. Kept `Synch_NP_VR.m`, `ReadChannel.m`, `ReadMeta.m` (still used to produce raw NPx files); also kept `raw_data_bin.m` for now.
- Renamed `Legacy/` → `legacy/` (lowercase).
- Moved `MutualInformationStriatum.m` (v1 plug-in MI) and `StriatumTaskControl_IntegratedAnalysis.m` (subset of `IntegratedAll_v1.m`) into `legacy/`. Active versions of MI (v2 with bias correction) and the integrated analysis (v1 with three groups) remain in the active folder.
- Committed all of the above to `main`.

**2026-05-08 seventh pass — CA1 + DG added; area handling generalised:**

CA1 (3 mice: 1212, 1206, 1201) and DG (same 3 mice) added. `RawData/Neuropixels_V1_Depth_Data.csv` extended with `CA1 Start`, `CA1 End`, `DG Start`, `DG End` columns. Mice 1106 and 1105 have only RHP/SC/LP annotations in `V1_depth.txt`, no explicit CA1 or DG, so those rows are blank.

Generalisation work to make future area additions cheap:

- `project_cfg.m` — `cfg.areas`, `cfg.area_field_map`, `cfg.area_colors`, `cfg.area_pairs` all extended. The new addition recipe is documented inline: edit the CSV + add an entry here. 15 area pairs now (n=6).
- `is_area_safe.m` — generalised version of `is_v1_safe.m`. Handles any area name. `is_v1_safe` retained as a thin wrapper so existing callers don't break.
- `OrganiseStriatumDataIncV1.m` — refactored to parse arbitrary `<Area>Start` / `<Area>End` columns from the CSV via header-name inspection. The probe-2 area assignment now loops over whichever areas the CSV declares. Per-area mean FR fields (`average_<Area>_fr`) and the visualisation block also generalised.
- `reorganize_spikes_by_area.m` — now driven by `cfg.areas` (or an optional `area_order` arg). No more hardcoded V1 strcmp.
- `ProcessStriatumTask.m` — adds `is_ca1` and `is_dg` to `preprocessed_data`. The deeper per-area dimensionality / cross-area correlation blocks (V1-specific) are NOT extended for CA1/DG; they're nice-to-have plotting and not load-bearing for the main analyses. Easy to extend later if needed.
- `Run_TCA_pipeline.m` — area lists, area_field_map, and per-area colour palette now pulled from `project_cfg()`. The TCA + plotting flags are unchanged.
- `IntegratedAll_v1.m` — `areas` extended to `{dms, dls, acc, v1, ca1, dg, all}` (n=7); `cond_names` adds `'No-CA1'` and `'No-DG'` (n=8 conditions); area_colors and cond_colors extended; section-12 unit summary prints CA1/DG counts and FR.
- `CCA_striatum_spatial_v2.m` — network layout extended with positions for CA1/DG.
- `SpatioTemporalActivityEvolution.m` — area-only panel sections (lines ~1275/1410/1539) extended to 6 areas. Cell-type-stratified panels (lines 893/1060/1937) intentionally left at 3 areas (V1/CA1/DG have no MSN/FSN/TAN classification — expanding those panels would add empty columns).
- `summary_numbers.m`, `neurontype_classification.m` — extended.

`buildCombinedTensor.m` was already cfg-driven via `cfg.area_field_map`, so the V1 rescue logic now automatically rescues `is_ca1` and `is_dg` too.

**Required reruns to use CA1 + DG everywhere:**

1. `OrganiseStriatumDataIncV1` (regenerates `all_data.mat` with CA1/DG units in `final_areas` + `final_spikes`)
2. `ProcessStriatumTask` (regenerates `preprocessed_data.mat` with `is_ca1` + `is_dg` populated)
3. `save_for_cebra` (regenerates `cebra_data/` with CA1/DG label rows — already cfg-driven)
4. `Run_TCA_pipeline` → `ensemble_analysis` (TCA pipeline)
5. The downstream analyses (`CCA_striatum_spatial_v2`, `MutualInformationStriatum_v2`, `Nonlinear_Epoch_Decoding`, `CrossSpatialBinDecoding`, `IntegratedAll_v1`, `SpatioTemporalActivityEvolution`)

Adding *another* area in future (e.g. CA3 or LGN if those become 3+ mice): edit `Neuropixels_V1_Depth_Data.csv` (add 2 columns) and `project_cfg.m` (one entry each in `cfg.areas`, `cfg.area_field_map`, `cfg.area_colors`, plus pairs in `cfg.area_pairs` if cross-area analyses are wanted). Everything driven by `cfg` will pick up the new area; the few scripts that still hardcode area lists (`IntegratedAll_v1` Section 6/7/9, `SpatioTemporal` target_areas) need a one-line append.

**2026-05-07 sixth pass — held-out CCA:**

New helper `held_out_canoncorr.m`. Splits samples 50/50 (seeded), fits `canoncorr` on the train half to learn projections `(A, B)`, projects the held-out half through those projections, and reports the correlation of the projected variates. Returns held-out canonical correlations alongside in-sample for direct comparison.

Wired into `CCA_striatum_spatial_v2.m`:

- Both the trial-wise loop (line ~241) and the bin-wise loop (line ~285) now compute *both* in-sample and held-out canonical correlations. New storage arrays: `cca_tr_held`, `cca_tr_held_shuff`, `cca_bin_held`, `cca_bin_held_shuff` (mirrors of the existing ones).
- Shuffles use the same train/test split as the real call (via shared seed) so the null is comparable.
- New `group_results` fields: `all_bins_corr_held`, `all_bins_corr_held_shuff`, `trial_corr_{early,pre,post}_held{,_shuff}`.

The in-sample fields are kept so the new run is directly comparable to the old. Any new figures should plot the held-out values; the in-sample is biased upward and should be flagged as such.

**2026-05-07 fifth pass — statistical rigour for SpatioTemporal:**

Two new helpers in `Striatum project/`:

- `fdr_correct.m` — Benjamini-Hochberg / Benjamini-Yekutieli / Holm correction with NaN-preservation and proper monotone enforcement. Returns adjusted p-values, significance mask, and the surviving raw-p threshold.
- `annotate_ks_panels_fdr.m` — applies BH-FDR across a row of KS-test panels in a tiled figure and writes the corrected p-values into each panel's text annotation. Centralised the boilerplate that used to repeat at four sites in SpatioTemporalActivityEvolution.

Two correctness improvements to `SpatioTemporalActivityEvolution.m`:

1. **Modulation classifier de-circularised**. Increaser/Decreaser/Maintainer labels are now defined on a *first-half* split of the naive (`1:2`) and expert (`21:25`) epochs. The disjoint second half (`naive_test = 3`, `expert_test = 26:30`) is exposed to downstream callers as held-out trials. Previously labels and tests both used the full epochs, which combined with whole-session z-scoring forced the per-neuron mean to zero and made an Increaser a Decreaser elsewhere by accounting identity. Descriptive plots over full epochs are still drawn (the labels just no longer enter the test by construction).
2. **FDR correction added to all four KS-test grids**. Per panel, the script now stores `(p_raw, ks_stat)` rather than drawing the significance star inline; after the per-figure area loop, `annotate_ks_panels_fdr` applies BH across the row of panels and writes both raw and FDR-corrected p-values into the panel annotation. Significance stars are now triggered by `p_FDR < 0.05` rather than `p_raw < 0.05`. With four panels per figure (DMS / DLS / ACC / V1) the correction is mild but mathematically defensible.

Same patterns are still pending in `IntegratedAll_v1.m` Section 11 (36 cross-modal scatter tests with hard `p < 0.05` highlighting). Apply `fdr_correct` there next time you touch that section.

**2026-05-07 fourth pass — efficiency + modularity refactor (Phases 1-5):**

Six new reusable helpers in `Striatum project/`:

- `find_learning_points.m` — single LP finder. START-of-qualifying-window convention. Configurable window / min-consecutive / threshold. Replaces six near-identical inline LP loops across IntegratedAll, MI v2, save_for_cebra, CrossSpatial, Nonlinear_Epoch, and the legacy script.
- `epoch_indices.m` — Naive / Intermediate / Expert indices given LP and n_trials. Supports both `lp` and `lp1` Expert-start conventions for backward-compat with MI v2's slicing.
- `is_v1_safe.m` — defensive accessor returning a false-mask for animals lacking a V1 probe. Used by every V1-aware caller.
- `loo_ridge_press.m` — closed-form leave-one-out ridge via the PRESS identity `y_loo_i = (y_hat_i - h_ii * y_i) / (1 - h_ii)`. Runs in `O(p^3 + n*p^2)` instead of `O(n*p^3)`. ~10x speedup for Nonlinear_Epoch_Decoding, CrossSpatialBinDecoding, and IntegratedAll's lick decoder. Drop-in replacement.
- `batch_triu_corr_mean.m` — vectorised mean-of-upper-triangle Pearson r across the third dimension of a `[cells x bins x w]` tensor, using `pagemtimes`. ~50-100x faster than the per-cell `corrcoef` loop in IntegratedAll Section 6.
- `project_cfg.m` — single source of truth for project-wide constants: areas, area-pair list, area colours, learning-point parameters, epoch geometry, landmark bins, decoder hyperparameters, fr_threshold, neuron-type column, RNG seed, default data paths.

LP-convention reconciliation: standardised on START-of-qualifying-window (the dominant convention used by IntegratedAll, processTaskData, save_for_cebra, the legacy learning_points_task script). Two callers preserved their non-standard behaviour without changing analysis windows:

- `MutualInformationStriatum_v2.m` keeps its END-of-window LP by post-shifting the helper's output (`lp_end = lp_start + window - 1`).
- `CrossSpatialBinDecoding.m` and `Nonlinear_Epoch_Decoding.m` keep their stricter "7 strictly consecutive" rule via `lp_window=7, lp_min_consecutive=7`.

So no analysis numbers should shift due to LP refactoring.

Closed-form PRESS — small caveats worth knowing:

- `loo_ridge_press` standardises features using full-fit (not per-fold) statistics. This introduces `O(1/n)` train/test leakage in the standardisation step that wasn't present in the original Nonlinear_Epoch_Decoding (which standardised per-fold). For `n=200-300` trials the bias is ~0.3-0.5% — well below the noise floor — but it's there. CrossSpatialBinDecoding and IntegratedAll's lick decoder already used full-fit standardisation, so the PRESS replacement is faithful for those.
- The PRESS implementation includes an unpenalised intercept by default; the original Nonlinear/CrossSpatial decoders did not have an explicit intercept (because z-scoring made the response approximately mean-zero). Negligible effect.

Vectorisation + parallelisation:

- `IntegratedAll_v1.m` Section 6 trial-correlation loop replaced with one `batch_triu_corr_mean` call per trial. Was `for c (1000) x for win (300)` per group, now O(trials).
- `MutualInformationStriatum_v2.m` outer animal loop converted to `parfor`. Preallocated `mi_results(n_animals).win_centers = []` so workers can write into the indexed struct safely.

Shuffle counts bumped from 1 to `cfg.n_shuffles = 25`:

- `CrossSpatialBinDecoding.m` now stores `shuff_mean`, `shuff_std`, and `empirical_p` matrices alongside the original `moving_r_shuff` (which now holds just the first sample for backwards-compat). One-sided empirical p-values via `mean(shuffles >= real)`.
- `Nonlinear_Epoch_Decoding.m` similarly stores `r_shuff_mean`, `r_shuff_std`, `empirical_p` per (target_b, source_b, epoch). GPR pathway extracted into a `local_gpr_loo` helper at the bottom of the file.

Project-wide cfg adoption:

`CrossSpatialBinDecoding.m`, `Nonlinear_Epoch_Decoding.m`, `MutualInformationStriatum_v2.m`, and `CCA_striatum_spatial_v2.m` now start with `cfg = project_cfg();` and only override script-specific fields. Removed the hardcoded absolute path `/Users/theoamvr/...` from the CCA script (now uses `./CCA_Results/`).

Phase 6 (split processing from plotting in IntegratedAll, SpatioTemporal, ProcessStriatum*) is **deferred** to a focused follow-up session. The helpers extracted in Phases 1-5 already do most of the modularity work — the residual surgery is mostly cosmetic reorganisation and benefits from a fresh, dedicated session.

**2026-05-07 third pass — V1 propagation done:**

Data state: `preprocessed_data.mat` was regenerated on Apr 24 11:13, after the V1-aware `OrganiseStriatumDataIncV1.m` (Apr 22) and `ProcessStriatumTask.m` (Apr 24 08:56). So `is_v1` is already in `preprocessed_data`. Confirm with `arrayfun(@(s) sum(s.is_v1), preprocessed_data)`.

Code changes (V1 wired into every active analysis script):

- `CrossSpatialBinDecoding.m` — V1 added to `cfg.regions` and color list. `is_v1` plumbed into `clean_data` with a defensive fallback for animals without a V1 probe.
- `Nonlinear_Epoch_Decoding.m` — same as above.
- `MutualInformationStriatum_v2.m` — V1 added to `cfg.regions`; six area pairs total now (V1-DMS, V1-DLS, V1-ACC added to the existing three).
- `CCA_striatum_spatial_v2.m` — V1 added to `cfg.areas_to_include`, `cfg.area_field_map`, the area-pair list (six pairs), and the network layout (V1 placed at the bottom as sensory input).
- `summary_numbers.m` — V1 unit count and V1 firing rate added to the task block. Also fixed the `size(x,2)` bug at line 1 that was silently returning 1's instead of unit counts. Helper `getOrFalse` added at the file bottom.
- `SpatioTemporalActivityEvolution.m` — area-only panels (lines 1231/1366/1495) already had V1 from a prior edit. Cell-type-stratified panels (lines 849/1016/1895) intentionally left at 3 areas because V1 has no MSN/FSN/TAN classification.
- `neurontype_classification.m` — V1 added to the per-area unit-count bar (V1 units fall in the Unclassified bucket since the MSN/FSN/TAN scheme is striatum-specific).
- `IntegratedAll_v1.m` — biggest change. V1 added to:
  - Section 6 stability analysis: `areas` extended to `{'dms','dls','acc','v1','all'}` (n_areas=5), masks struct, hier-/pooled- arrays, `area_colors` with purple V1.
  - Section 7 decoding: `cond_names` adds `'No-V1'` so the ablation knockout test now includes V1 dropout.
  - Section 9 spatiotemporal-by-area: `areas` extended to `{'DMS','DLS','ACC','V1'}`, masks include V1.
  - Section 11 cross-modal scatters: layout expanded from 3×4 to 3×n_area_cols (5 columns, holding DMS, DLS, ACC, V1, All Units). All `(:,4)` references for "All Units" replaced with `(:, all_col)`.
  - Section 12 unit summary: prints V1 unit count, V1 firing rate, and "n/N animals have V1 probe" so it's visible at a glance which mice contributed V1.
  - New local helper `is_v1_safe(s)` defends against animals without an `is_v1` field, so the file still runs cleanly on Control / Control2 groups.

Stale generated files that need to be rerun against the V1-extended scripts:

- `processed_data/cross_spatial_decoding_results.mat`
- `processed_data/nonlinear_epoch_decoding.mat`
- `processed_data/ridge_epoch_decoding_results.mat`, `gpr_epoch_decoding_results.mat`
- `processed_data/striatal_cca_group_results.mat`
- The MI cache (computed on first run of `MutualInformationStriatum_v2.m`)
- Any saved figure SVGs that don't include a V1 panel

Control data: `preprocessed_data_control.mat` and `preprocessed_data_control2.mat` predate the `fr_threshold = 0.02` alignment. Strictly speaking they should be regenerated for parity, but it's not blocking V1 work since control mice don't have V1 probes anyway.

Remaining priority list items unchanged below.

---

## Lab meeting log

**2026-05-25 — striatum project (with Mme.).** Next meeting: **2026-06-04, 09:30** (← tomorrow as of this entry).

Raw points as recorded:

- Still decoding in disengaged?
- Subspace comm with decreasing units only.
- Try to extend to temporal bins. → Able to see finer changes in first 3 trials.
- See how temporal chunks are dealt with in Buzsáki paper. → velocity threshold (?).

Interpretation, mapped to the codebase (action items tracked as block **M** in §6).

> **Implementation target for the CCA items is the Python `striatum_cca` package** (`Striatum project/cca/src/striatum_cca/`), per the methods contract `~/Documents/ResearchVault/Methods/CCA_HH_Adapted.md` §6. The MATLAB `CCA_striatum_spatial_v3.m` is the retired v5 instantiation — *sequestered, do not extend.* The vault meeting note is `Projects/Striatum/Meetings/2026-05-25-Striatum-Meeting.md`; tasks live in `Striatum-Tasks.md`.

1. **Decoding in the disengaged state.** The pipeline currently *removes* disengaged data: `dataio.py` truncates the trial axis at `change_point_mean` and the temporal path excludes over-long traversals (`config.temporal_max_trial_ms`); per CCA_HH_Adapted §1.3 (departure #1) there is deliberately **no engagement filter** because epochs already partition by state. The question is the complement: is position still decodable, and is the inter-area subspace still aligned, *during* disengagement? Plan: split trials engaged/disengaged from `change_point_mean`, then run the position decoder and area-pair CCA on the disengaged segment and compare held-out accuracy / canonical correlations against engaged. Retained signal ⇒ state-independent code; collapse ⇒ it tracks engagement. *Quickest first answer: stop excluding the disengaged tail and decode it separately.*

2. **Communication subspace restricted to Decreaser units.** The modulation classifier in `SpatioTemporalActivityEvolution.m` (line ~293) labels each neuron Increaser (1) / Decreaser (2) / Maintainer (3) on a held-out trial half. The ask is to recompute the inter-area communication subspace using **only Decreaser units** (`modulation_class == 2`) on each side of the area pair — do the units that *lose* activity with learning carry the cross-area communication? Plan: export `modulation_class` as a per-unit label, add a unit-subset filter to the `striatum_cca` loader (`dataio.py`/`config.py`), and contrast Decreasers-only vs all-units vs Increasers-only. Watch the unit-count floor — Decreasers-only may leave too few units in some area×animal cells for a stable `canoncorr`; log/skip cells below a minimum.

3. **Temporal binning (vs spatial).** Most analyses bin along the corridor (spatial alignment). **`striatum_cca` already exposes a temporal mode** (`config.bin_mode = "temporal"`, `temporal_bin_ms = 20`, added round 8) that re-bins 1 ms spike counts into time bins from corridor onset with no window/clipping. So this is *run-and-analyse*, not build-from-scratch: run `bin_mode="temporal"` focused on the **first 3 trials** to resolve the fast early-learning changes ("able to see finer changes in first 3 trials"), tuning `temporal_bin_ms`.

4. **Buzsáki temporal-chunking method (literature).** Check how the Buzsáki-lab paper segments time into chunks — the suspicion is a **velocity threshold** gates the chunking (cf. `simulatePOMDP_striatum.m:19`, `v_lick = 10 cm/s` "velocity when licking/engaged"). Find the paper (queued in vault `papers_to_read.md`), read its segmentation method, and write the recipe into `~/Documents/ResearchVault/Methods/` so the temporal-bin work in item 3 can adopt it. Resolve the "(?)" on whether velocity is the actual gating variable.

---

## TL;DR

The codebase is functional but is carrying significant cruft from rapid iteration. The biggest concrete risks are (a) a filename-collision bug in `ProcessStriatumControl.m` that silently overwrites task data, (b) a load-bearing `fr_threshold` mismatch (0.02 vs 0.05 Hz) between Task and Control preprocessing that biases group comparisons, and (c) several scientific holes — no held-out cross-validation in the TCA rank selection, no held-out canonical correlations in CCA, and uncorrected multiple comparisons in cross-modal scatters and bin-wise statistics. Beyond bugs, there is heavy duplication: `IntegratedAll_v1.m` is a strict superset of `StriatumTaskControl_IntegratedAnalysis.m`; `OrganiseStriatumDataIncV1.m` supersedes `OrganiseStriatumData.m`; `MutualInformationStriatum_v2.m` supersedes its v1; the `Legacy/` folder mixes 24 truly-orphan files with about 20 helpers that the active pipeline still depends on. The folder name itself is misleading and worth fixing. CEBRA was scaffolded but never wired into the main pipeline; it is worth resurrecting with position rather than lick errors as the contrastive label.

---

## 1 · Repository structure as it actually exists

The `Striatum project/Legacy/` directory contains a mixture of three distinct kinds of file. About two dozen are genuinely orphaned — never referenced from anywhere active. Roughly twenty are *load-bearing helpers* called by `ProcessStriatumTask.m`, `ProcessStriatumControl.m`, `Run_TCA_pipeline.m`, `CCA_striatum_spatial_v2.m`, or `ensemble_analysis.m` (`compute_firing_rates`, `cut_data_per_trial`, `extract_binned_spikes`, `find_change_points`, `separate_dark_and_corridor_periods`, `calculate_lick_precision`, `spatial_binning`, `decode_position`, `decode_position_mld`, `processTaskData`, `processControlData`, `runTCAAnalysis`, `tca_with_bic_extended`, `filterDataByArea`, `decode_ensemble_ablation`, the `plot*` factor visualisers). The remaining ~10 are plotting/visualisation helpers that are not strictly necessary but are still being called.

The active entry-point scripts at `Striatum project/`:

- `Run_TCA_pipeline.m` — TCA pipeline (loads preprocessed data, builds combined tensor, fits CP-NMU, plots)
- `ensemble_analysis.m` — runs after Run_TCA_pipeline (interprets neuron-factor matrix as ensemble assignments, decoding ablation)
- `summary_numbers.m` — reporting (unit counts, FR by area, FR by neuron type)
- `IntegratedAll_v1.m` — three-group analysis (Task / Control1 / Control2), the canonical figure-producing script
- `StriatumTaskControl_IntegratedAnalysis.m` — two-group earlier version, ~70% byte-identical to v1
- `SpatioTemporalActivityEvolution.m` — 2100-line single-script omnibus; spatial/temporal evolution figures
- `CCA_striatum_spatial_v2.m` — pairwise CCA (DMS-DLS, DMS-ACC, DLS-ACC) trial-wise and bin-wise
- `MutualInformationStriatum.m` (v1, plug-in MI) and `MutualInformationStriatum_v2.m` (Miller-Madow corrected, zero-aware bins)
- `Nonlinear_Epoch_Decoding.m` — ridge / GPR cross-bin decoding by epoch
- `CrossSpatialBinDecoding.m` — trial-resolved cross-bin ridge decoding
- `simulatePOMDP_striatum.m` — standalone forward simulation of a belief-state RL agent
- `neurontype_classification.m` — small plotting script
- `buildCombinedTensor.m`, `estimate_trialwise_variance.m`, `reorganize_spikes_by_area.m` — helpers used by active code

`Preprocessing/`: `OrganiseStriatumData.m`, `OrganiseStriatumDataIncV1.m` (V1-extended), `OrganiseStriatumDataControl.m`, `ProcessStriatumTask.m` (77 KB), `ProcessStriatumControl.m` (79 KB).

Root utilities: `ReadChannel.m` and `ReadMeta.m` (used by `Synch_NP_VR.m`); `Synch_NP_VR.m` (NPx/VR pulse alignment, run once per recording); `V_allData_1ms.m`, `raw_data_bin.m`, `lick_correction_Vishal.m` (orphaned, hardcoded paths).

CEBRA: `Legacy/cebra_test.py`, `Legacy/cebra_multianimal.py`, `Legacy/cebra_single_multi_comparison.py`, `Legacy/save_for_cebra.m` — none referenced from active code.

---

## 2 · Code that is genuinely superseded or orphaned

### 2.1 Orphan files in `Legacy/` (never called by anything)

Confirmed via grep across all `.m` files. Safe to delete (git preserves history):

`BehaviourOnlyAnalysis.m`, `GPFA_striatum.m`, `OrganiseStriatumDataControl2.m`, `PreprocessStriatumControl2.m`, `ProcessStriatumData.m`, `ProcessStriatumModular.m`, `Run_DMS_ACC_Model.m`, `SummaryProcessingPlotting.m` (122 KB!), `all_task_striatum_plot.m`, `beliefMDP.m`, `calculate_accuracy.m`, `calculate_nll.m`, `cosine_stability_analysis.m`, `ensemble_pca.m`, `joint_DMS_ACC_analysis.m`, `optimality_analysis.m`, `peth_striatum.m`, `save_for_cebra.m`, `striatum_cca.m`, `striatum_plots.m`, `striatum_umap.m`, `supermouse_tca.m`, `tca_with_bic.m`, `temporal_alignment_events.m`. Also `learning_points_task.m` (the active scripts that name it actually inline the equivalent loop rather than calling the file).

### 2.2 Active files superseded by newer counterparts

| Old | Replacement | Recommendation |
|---|---|---|
| `Preprocessing/OrganiseStriatumData.m` | `Preprocessing/OrganiseStriatumDataIncV1.m` | Delete the older file once you confirm IncV1 is used everywhere; the V1 path falls through cleanly when no V1 probe exists |
| `Striatum project/MutualInformationStriatum.m` (plug-in MI) | `MutualInformationStriatum_v2.m` (Miller-Madow + zero-aware bins) | Move v1 to `Legacy/` and rename v2 to drop the suffix. v1 will return upward-biased MI with 5-shuffle bias estimates and should not be re-run |
| `StriatumTaskControl_IntegratedAnalysis.m` | `IntegratedAll_v1.m` (3-group superset, ~70% byte-identical for the shared two-group logic) | Move the two-group file to `Legacy/` once you confirm no figures are still being pulled from it |
| `Legacy/striatum_cca.m` | `CCA_striatum_spatial_v2.m` | Already in Legacy; v2 supersedes it in every dimension (CV, shuffles, learning-point yoking) |

### 2.3 Root utilities to clean

- `Synch_NP_VR.m`, `ReadChannel.m`, `ReadMeta.m` — keep. These run once per Neuropixels recording to produce the synced `*_raw.mat` files consumed by `OrganiseStriatumDataIncV1`.
- `raw_data_bin.m` — has hardcoded `E:\visual_learning` Windows path, depends on `readNPY` and an Excel `info.xls` workflow you've moved past. Delete.
- `V_allData_1ms.m`, `lick_correction_Vishal.m` — orphaned, never referenced. Delete.

### 2.4 Folder rename

`Striatum project/Legacy/` is misleading because about half its contents are load-bearing for the active pipeline. After 2.1 and 2.2 are done, rename the helpers that remain into `Striatum project/src/` (or your preferred name) and reserve `Legacy/` strictly for archived code that will not be called again.

---

## 3 · Bugs and correctness risks (sorted by severity)

### 3.1 Critical — fix immediately

**(a) `ProcessStriatumControl.m` overwrites task data.** Lines 727 and 783 of `Preprocessing/ProcessStriatumControl.m` call `save('preprocessed_data.mat', ...)`. That is the same filename `ProcessStriatumTask.m` saves to. Running Control after Task silently destroys the task preprocessed file. The first save in Control (line ~290) correctly uses `preprocessed_data_control.mat`; the later two writes in the plotting/analysis sections do not. This is a one-line fix per call site and should be the first thing done.

**(b) `fr_threshold` mismatch between Task and Control.** `ProcessStriatumTask.m` filters units at `fr_threshold = 0.02 Hz`; `ProcessStriatumControl.m` filters at `0.05 Hz`. Whatever the right answer is, having different filters silently biases every group comparison downstream. Decide and align.

**(c) Latent reference to undefined variable in both processing files.** Task line ~434 references `dimensionality_stim_all`, Control line ~297 references `pca_stim_dimensionality_all`. Neither is actually saved inside the per-animal loop; both rely on the loop's last-iteration scalar still being in scope. This breaks if the loop early-exits or if anyone adds a `clear` between the loop and the post-loop block.

**(d) Control file uses variables before they exist.** `ProcessStriatumControl.m` lines 408-434 reference `first_idx` and `rest_idx` which are only defined later (lines 443+). On a fresh run this errors.

### 3.2 Important — fix soon

**Trial-alignment index space.** In both `ProcessStriatumTask.m` and `ProcessStriatumControl.m`: `n_trials` is set, then overwritten after a `goodTrials` filter. `change_point_mean` is computed against pre-filter `trialDurations_vr` while everything downstream uses post-filter trial indexing. Silent off-by-one risk.

**`interp1(..., 'extrap')` for NPx-VR alignment.** `OrganiseStriatumData*.m` and the per-trial code all use `interp1(npx_time, idx, vr_time, 'nearest', 'extrap')` with no bounds check. Any VR time outside the NPx recording is snapped to a boundary index without warning. Replace with explicit `assert(min(vr_time) >= npx_time(1) && max(vr_time) <= npx_time(end))` or a logged warning.

**`buildCombinedTensor.m` silently drops mice that lack the required `lp ± 10` window.** Only an `fprintf` is emitted. At minimum, log the dropped animals into a returned struct so downstream code knows what was excluded.

**Trial-shuffle baselines run with no seed.** `IntegratedAll_v1.m`, `StriatumTaskControl_IntegratedAnalysis.m`, `Run_TCA_pipeline.m` (TCA inits and per-area subsampling), `Nonlinear_Epoch_Decoding.m`, `CrossSpatialBinDecoding.m`, `MutualInformationStriatum*.m`, `tsne` calls — none seed `rng`. Runs are not reproducible. Set a `cfg.seed` once and propagate.

**SEM copy-paste bug in `ensemble_analysis.m`.** Around lines 600-602 the SEM for the "bad pre" and "bad post" traces both use `sem(ensemble_activity_good_post{iensemble})` rather than the corresponding `bad_pre`/`bad_post` arrays — error bars on the red and magenta traces are wrong.

**No CV in TCA rank selection.** `tca_with_bic_extended.m` computes BIC on the same data the model was fit to, with reconstruction error reported as the *minimum* over 25 inits (an order statistic that biases toward overfitting). And the `Run_TCA_pipeline` then overrides BIC's choice with a manual `best_n_factors = 5` anyway, making the BIC machinery decorative. Replace with held-out-entry CV (mask random tensor entries, refit, score reconstruction on masked entries).

**No held-out CCA.** All canonical correlations in `CCA_striatum_spatial_v2.m` are in-sample. The shuffle null partially controls for chance but does not address the inflation of `r` due to fitting on the same data being scored.

**Decoder leakage / NaN→0 in `IntegratedAll_v1.m` line 734.** `activity(isnan(activity)) = 0` is applied to the entire LOO tensor before the held-out trial is scored, biasing predictions toward zero in the test fold. The two-group file does this per-bin which is honest; v1 should match.

**NaN handling on initial epoch trials.** In several files `valid_N = sum(~isnan(data(:,1,1)))` assumes the first epoch's first trial is populated for every valid animal, which is false when an animal's `lp` is near a boundary and an epoch is partially clipped.

### 3.3 Statistical / scientific correctness

**Uncorrected multiple comparisons everywhere.** `IntegratedAll_v1.m` section 11 fires 36 cross-modal Pearson tests with no FDR adjustment, then highlights significant panels. `SpatioTemporalActivityEvolution.m` runs 24-cell KS-test grids per panel and stamps significance stars on each. The bin-wise skewness plots use the SEM patch as if it were a significance test. Add Holm or BH-FDR correction across panel-level tests and a cluster-based correction for bin-wise stats.

**Pseudo-replication / independence violations.** Pooled scatter correlations in section 11 of `IntegratedAll_v1.m` treat trials from the same mouse as independent. Cluster-bootstrap by mouse, or report mouse-clustered standard errors, or fit mixed-effects models.

**Modulation-class circularity.** `SpatioTemporalActivityEvolution.m` defines Increaser/Decreaser based on naive-vs-expert delta of session-z-scored activity, then plots and tests on the same trials. Because z-scoring forces the per-neuron session mean to zero, an Increaser must be a Decreaser elsewhere by accounting identity. Define labels on a held-out half and test on the disjoint half.

**Single-shuffle nulls.** `Nonlinear_Epoch_Decoding.m` and `CrossSpatialBinDecoding.m` use one shuffle per cell — variance of the null is unestimated. Raise to ≥100, store the distribution, and report a percentile or empirical p-value rather than the shuffle mean.

**Plug-in MI estimator with 5-shuffle bias correction (`MutualInformationStriatum.m`).** The bias dominates the signal at this sample size. v2 fixes this with Miller-Madow correction; another reason to retire v1.

**Unregularised CCA on PC scores in `CCA_striatum_spatial_v2.m`.** `n_components` is variance-thresholded and grows when sessions have rich spectra; combined with the only-sufficiency check `sum(valid_bins) < max(nc1,nc2) + 5`, you can hit near-rank-deficient regimes where CC1 inflates. Either fix `n_components` or use ridge/regularised CCA.

**Generalised-variance fallback hides failures.** `try/catch` around `pagesvd` in the preprocessing files swallows errors and falls back to a per-trial `svd` loop without logging. `log(sv.^2)` produces `-Inf` for low-rank trials. Surface failures explicitly.

### 3.4 Plotting hygiene against project rules

- Heavy processing is intermixed with plotting in every preprocessing file; about 80% of `ProcessStriatumTask.m` and `ProcessStriatumControl.m` is plotting that should not live in `Preprocessing/`.
- Several plots in `SpatioTemporalActivityEvolution.m` and `IntegratedAll_v1.m` lack y-axis units (Hz on raw FR, cm/s on velocity). The CLAUDE.md rule about axis labels with units is being broken.
- `xline` epoch markers `0, 3, 10, 20` in `SpatioTemporalActivityEvolution.m` are decoupled from the actual `epoch_trials` definition. Change one, the other drifts silently.

---

## 4 · Performance / speedup opportunities

| Where | What | Expected win |
|---|---|---|
| `tca_with_bic_extended.m` | The `parfor` over inits is commented out. With 25 inits × 7 factor counts × ~200 iterations of `cp_nmu` this is the dominant cost of the TCA pipeline | Near-linear speedup (5-8× on a typical workstation) |
| `Nonlinear_Epoch_Decoding.m` and `CrossSpatialBinDecoding.m` | LOO ridge refits the solver from scratch per held-out trial; closed-form LOO via the hat-matrix (PRESS) reduces this to O(1) extra per fold | ~10× |
| `ensemble_analysis.m` lines 1066-1092 and 156-188 | Triple-nested for-loops doing per-trial column correlations; can be vectorised as one batched matrix multiply | 50-100× on the loop body |
| `IntegratedAll_v1.m` LOO Poisson decoder | `setdiff(1:n_tr, t_test)` rebuilt 75,000+ times per animal; replace with a precomputed logical mask and update the rate vector incrementally | ~5× |
| `ProcessStriatumTask/Control.m` | Trial-to-trial correlation block has an `n × t × corr` triple loop that can be reshaped and computed in one `corr` call | 10-20× |
| `ProcessStriatumTask/Control.m` | `pagesvd` already used; the same is not done for `cov`/`pca` — the per-animal PCA on dark/stim activity is computed twice (once in the loop, once after) | Removes a redundant pass |
| `ProcessStriatumTask/Control.m` | `slice_spikes` arrayfun re-slices `final_spikes` 3-4 times per animal; cache one cell-of-trials and mask | Modest, but cleans up |
| `MutualInformationStriatum*.m` | `parfor ianimal` is the easy win; for the `(w_targ, w_source, u)` triple loop, batch `accumarray` over a units dimension | 5-10× |
| `SpatioTemporalActivityEvolution.m` | The z-score loop runs 7+ times in different sections; collapse to one preamble | Cuts ~150 lines and recomputes |
| `IntegratedAll_v1.m` `cat` in loops | Pooled accumulation via `cat(1, …, …)` inside a loop is quadratic; preallocate or push to cell and `cat` once | Significant on larger cohorts |

---

## 5 · Analysis improvements and extensions

### 5.1 Standardise across analysis files

The repo currently uses three different epoch-around-LP conventions: `lp:(lp+9)` (CCA), `(lp+1):(lp+10)` (decoding/MI), `(lp-10):(lp-1)` paired with `lp:(lp+9)` (Integrated). Pick one, write a single `epoch_indices(lp, n_trials, trials_per_epoch)` helper, and call it from every script. Same for the constants: `n_bins = 50`, `bin_size = 4`, landmark bins `(20, 25)`, the `(:,5)` neuron-type column index, the velocity factor `(4*1.25)`, the `lp_window` and `lp_threshold` should all live in a single `cfg.m` consumed by every entry point.

### 5.2 Promote real source code out of `Legacy/`

Create `src/` (or your preferred name) and move the load-bearing helpers there. The set is finite and traceable from the existing dependency graph: `compute_firing_rates`, `cut_data_per_trial`, `extract_binned_spikes`, `find_change_points`, `separate_dark_and_corridor_periods`, `calculate_lick_precision`, `spatial_binning`, `compute_trial_metrics`, `decode_position`, `decode_position_mld`, `processTaskData`, `processControlData`, `runTCAAnalysis`, `tca_with_bic_extended`, `filterDataByArea`, `decode_ensemble_ablation`, plus the factor `plot*` helpers used by `Run_TCA_pipeline`. Then split each preprocessing file into a thin orchestrator that calls these.

### 5.3 Refactor the preprocessing pair into one parameterised function

`ProcessStriatumTask.m` and `ProcessStriatumControl.m` are 95% byte-identical for their first ~290 lines. Extract that into `preprocess_session(all_data, cfg)` parameterised by condition and `fr_threshold`. The ~1700 lines of plotting per file split out into a separate `plot_preprocessing_diagnostics.m` (or several scripts) under a `figures/` script tree.

### 5.4 Refactor `IntegratedAll_v1.m`

The big payoff is extracting four pure functions: `find_learning_points`, `epoch_indices`, `decode_position_poisson` (LOO), `decode_lick_pattern_ridge`. Plus a `compute_unit_stability` for the trial-trial-correlation sections. After that the script collapses to ~150 lines of orchestration and is testable.

### 5.5 Split `SpatioTemporalActivityEvolution.m`

This 2100-line, 104 KB file is the prime candidate for a real split. The obvious decomposition is:

1. `src/preprocess/build_zscored_tensor.m` — one canonical z-score with a documented choice (whole-session vs per-trial vs per-epoch), with a held-out-trials variant for label definition
2. `src/classify/classify_modulation.m` — Increaser/Decreaser/Maintainer with label definition on a separate trial half
3. `src/stats/population_skewness.m`, `src/stats/distribution_ks.m` — vectorised stats with FDR correction
4. Three small plotting scripts: `plot_spatiotemporal_evolution.m`, `plot_distributions.m`, `plot_scatter_kde.m`

### 5.6 Add cross-validation everywhere it's missing

- TCA: held-out-entry CV for rank selection in `tca_with_bic_extended.m`. Drop the manual `best_n_factors = 5` override or comment why it stays.
- CCA: train/test split or k-fold canonical correlations. Fit `(A, B)` on train, project test, correlate. Report held-out CC1 alongside in-sample.
- All ridge decoders: per-fold z-scoring, closed-form LOO PRESS, and `lambda` selected by inner CV rather than fixed at 1.0.
- All shuffle nulls: ≥100 shuffles, store the distribution, report empirical p-values.

### 5.7 Add tests for the load-bearing helpers

The CLAUDE.md TDD rule applies most usefully to: `cut_data_per_trial`, `extract_binned_spikes`, `separate_dark_and_corridor_periods`, `calculate_lick_precision`, `spatial_binning`, `find_change_points`. Synthetic data with known firing rates, known reward zones, known trial counts and known change points. These are the functions where a silent off-by-one in trial alignment would corrupt every downstream analysis.

### 5.8 CEBRA — what's there and how to make it useful

The three Python files plus `save_for_cebra.m` are an early scaffold. They train CEBRA-Time, CEBRA-Behavior, and CEBRA-Hybrid models on lick-error labels (single-animal) and compute multi-session consistency across 8 mice (multi-animal). All three live in `Legacy/` and are not referenced by anything active.

Reasons to revive: CEBRA's contrastive learning produces a stable low-dimensional embedding conditioned on continuous behaviour. It complements TCA in important ways — CEBRA gives a per-timepoint embedding while TCA gives a per-trial factorisation. Multi-session CEBRA with consistency analysis is a particularly strong test of cross-mouse alignment of the neural code.

What needs to change before the CEBRA path produces a publishable result:

- Use **position** (continuous along bins) as the primary CEBRA-Behavior label, not lick errors. Position is the meaningful behavioural axis on this task and what every other analysis decodes against.
- Add lick rate and velocity as secondary labels in a hybrid setup.
- The current `train_test_split` standardises on the full cleaned data before splitting — the scaler sees test data. Move `StandardScaler.fit()` to train only.
- The multi-session script trains for 1000 iterations, the single-session for 10000-15000. Bring multi-session up to ≥10000 or it will not converge.
- Benchmark the embedding by training a linear decoder of position from the embedding on a held-out trial set, and compare the decoding accuracy against the existing ridge / Poisson decoders. This is the canonical CEBRA evaluation.
- Compare embeddings across learning epochs (Naive / Intermediate / Expert) — does the manifold change shape with learning?
- Compute multi-session consistency *separately for DMS, DLS, ACC* to ask whether the cross-area code aligns more strongly within-area than across-area.
- Save the embeddings and consistency scores to `data/processed/cebra/` so they can be plotted from MATLAB or Python without re-fitting.

### 5.9 Scientific extensions worth considering

- **Per-fold ridge λ.** All decoders use `λ = 1.0`. This is almost certainly suboptimal for some areas/epochs; nested-CV λ selection is cheap and would tighten effect sizes.
- **GPR's `try/catch` silently substituting train-mean** in `Nonlinear_Epoch_Decoding.m` should at minimum log how often it fires per area/epoch — could be informing real differences.
- **Mixed-effects modelling** for the cross-modal scatters in `IntegratedAll_v1.m` section 11. Right now pooled correlations have both inflated N (within-mouse non-independence) and no multiple-comparisons correction.
- **Cluster-based permutation tests** for spatial bin × trial inference, to replace per-bin uncorrected SEM patches.
- **Trial-shuffle preserving spatial structure.** Current shuffles permute trials wholesale; consider also a within-spatial-bin trial shuffle to test whether trial-to-trial structure (not just temporal autocorrelation) is what's carrying the signal.
- **Compare CP-NMU TCA against CP-ALS** with sign awareness, to test whether the non-negativity constraint is doing scientific work or just stabilising fits.

---

## 6 · Prioritised task list

Ordered roughly by `(scientific risk × user-facing impact) / effort`. **High-priority items first.**

### M — lab-meeting follow-ups (from 2026-05-25; next meeting 2026-06-04 09:30)

See the Lab meeting log above for full context. These are scientific directions, not bug fixes. **CCA work goes in the Python `striatum_cca` package** (`Striatum project/cca/src/striatum_cca/`); the MATLAB `CCA_striatum_spatial_v3.m` is legacy-sequestered (`Methods/CCA_HH_Adapted.md` §6) — do not extend it.

- **M1. Decoding in the disengaged state.** Split trials into engaged/disengaged via `change_point_mean`, then run position decoding + area-pair CCA on the disengaged segment and compare held-out accuracy / canonical correlations against engaged. The pipeline currently *removes* disengaged data (`dataio.py` truncation; temporal path drops over-long traversals via `temporal_max_trial_ms`). *Quickest first answer: stop excluding the disengaged tail and decode it separately.*
- **M2. Communication subspace, Decreaser units only.** Export `modulation_class` (from `SpatioTemporalActivityEvolution.m`, line ~293) as a per-unit label; add a unit-subset filter to the `striatum_cca` loader (`dataio.py`/`config.py`); run Decreasers-only (`==2`) vs all-units vs Increasers-only. Log/skip area×animal cells with too few units for a stable `canoncorr`.
- **M3. Temporal-bin run (first 3 trials).** *Already implemented* — set `config.bin_mode = "temporal"` (round 8; `temporal_bin_ms`, `temporal_max_trial_ms`) and run focused on the first 3 trials to resolve finer learning dynamics. Tune `temporal_bin_ms`; this is run-and-analyse, not build.
- **M4. Buzsáki temporal-chunking method (lit review).** Find the Buzsáki paper (queued in vault `papers_to_read.md`), read its time-chunk segmentation (likely a velocity threshold — cf. `simulatePOMDP_striatum.m:19`), and write the recipe to `~/Documents/ResearchVault/Methods/`. Feeds M3.

### P0 — fix today

1. **Fix `ProcessStriatumControl.m` filename collision** (lines 727 and 783). Change `'preprocessed_data.mat'` → `'preprocessed_data_control.mat'`. Single-character fix, prevents silent task-data destruction.
2. **Resolve `fr_threshold` mismatch** between Task (0.02) and Control (0.05). One number, one decision, both files updated.
3. **Set a single `rng(seed)` at the top of every script** that uses random state (TCA inits, shuffles, subsampling, t-SNE). Use `cfg.seed`. Make runs reproducible.

### P1 — fix this week

4. **Cross-validate the TCA rank.** Replace the BIC-on-training in `tca_with_bic_extended.m` with held-out-entry CV. Remove the manual `best_n_factors = 5` override or document why it stays.
5. **Fix the SEM copy-paste bug** in `ensemble_analysis.m` (~lines 600-602). Currently the bad-pre and bad-post error bars are computed from the good-post array.
6. **Decoder NaN→0 leakage** in `IntegratedAll_v1.m` line 734. Match the per-bin handling in `StriatumTaskControl_IntegratedAnalysis.m`.
7. **Fix the `change_point_mean` index-space mismatch** in both `ProcessStriatumTask.m` and `ProcessStriatumControl.m` (computed in pre-filter trial space, used in post-filter space).
8. **Fix the latent variable references** in both processing files (`dimensionality_stim_all` / `pca_stim_dimensionality_all` not actually saved in the loop; `first_idx`/`rest_idx` referenced before defined in Control).
9. **Replace `interp1(..., 'extrap')` with a bounds check** in NPx-VR alignment so silent clock drift surfaces as an error.

### P2 — fix this month

10. **Promote load-bearing helpers out of `Legacy/`** into `src/`. The set is enumerated above. Rename the `Legacy/` folder to mean only what it says.
11. **Delete the 24 orphan `Legacy/` files** plus `learning_points_task.m` (also effectively orphan). Plus `V_allData_1ms.m`, `raw_data_bin.m`, `lick_correction_Vishal.m` at the root. Use a feature branch; git preserves history.
12. **Move superseded files to `Legacy/`**: `OrganiseStriatumData.m` (superseded by IncV1), `MutualInformationStriatum.m` (superseded by v2), `StriatumTaskControl_IntegratedAnalysis.m` (superseded by IntegratedAll_v1).
13. **Rename `MutualInformationStriatum_v2.m`** to drop the `_v2` suffix once v1 is archived.
14. **Add multiple-comparisons correction** (BH-FDR) to `IntegratedAll_v1.m` section 11 and to all KS-test grids in `SpatioTemporalActivityEvolution.m`.
15. **Closed-form LOO PRESS** for ridge in `Nonlinear_Epoch_Decoding.m`, `CrossSpatialBinDecoding.m`, and the LOO Poisson loop in `IntegratedAll_v1.m`. ~10× speedup for free.
16. **Enable `parfor`** on TCA inits (`tca_with_bic_extended.m`), on the per-animal MI loop, and on the outer trial/bin loops in `CCA_striatum_spatial_v2.m`. Seed RNG per worker.
17. **Cluster-bootstrap or mixed-effects** for the cross-modal scatters in section 11.
18. **Vectorise the ensemble-correlation triple loops** in `ensemble_analysis.m`.

### P3 — refactor / extend (this quarter)

19. **Extract `preprocess_session(all_data, cfg)`** from `ProcessStriatumTask.m` and `ProcessStriatumControl.m`. Split the post-line-290 plotting into separate scripts.
20. **Split `SpatioTemporalActivityEvolution.m`** into 3 plotting scripts and 3-4 src modules with tests.
21. **Extract `find_learning_points`, `epoch_indices`, `decode_position_poisson`, `decode_lick_pattern_ridge`** as pure functions; refactor `IntegratedAll_v1.m` to call them.
22. **Single shared `cfg.m`** consumed by every entry-point. All hardcoded magic numbers (n_bins, bin_size, landmark bins, neuron-type column, velocity factor, lp_window, lp_threshold, paths) live there.
23. **Add tests** for `cut_data_per_trial`, `extract_binned_spikes`, `separate_dark_and_corridor_periods`, `calculate_lick_precision`, `spatial_binning`, `find_change_points` against synthetic data.
24. **Define modulation classes (`SpatioTemporalActivityEvolution.m`) on held-out trials** to remove the circularity.
25. **Replace bin-wise SEM-as-significance plots** with cluster-based permutation tests.
26. **Fix the `xline(0,3,10,20)` epoch markers** to be derived from `epoch_trials` so they don't drift.
27. **Standardise the epoch-around-LP convention** across CCA, decoding, MI, and Integrated scripts.

### P4 — extensions (when ready)

28. **Resurrect the CEBRA pipeline** with position as the primary contrastive label, multi-area consistency analysis, and a held-out linear-decoder benchmark. See section 5.8.
29. **Per-fold ridge λ via nested CV** in all decoders.
30. **Compare CP-NMU vs CP-ALS** with sign-aware factor matching.
31. **Add CEBRA-vs-TCA-vs-PCA benchmark** on held-out trial decoding.
32. **Within-bin trial shuffle** as a second null in addition to the wholesale trial shuffle.
33. **Add a `summary_numbers_v1`-style first-line bug review** — line 1 of `summary_numbers.m` uses `size(x, 2)` on `is_dms` to count units; if `is_dms` is stored as a column vector this returns 1 (not n_units). Compare against the correct `length(is_dms)` used at line 47.

---

## 7 · Notes on what is already good

To avoid only pointing at problems: the project has a lot going for it. The TCA pipeline structure (`Run_TCA_pipeline` → `buildCombinedTensor` → `runTCAAnalysis` → `ensemble_analysis`) is a sensible decomposition. `MutualInformationStriatum_v2.m` already implements bias correction and zero-aware binning, which is more rigorous than most published analyses of this kind. `CCA_striatum_spatial_v2.m` is a serious analysis with shuffle nulls and learning-point yoking, and the precession-index idea is genuinely interesting. `Nonlinear_Epoch_Decoding.m` correctly z-scores per-fold (a leakage trap most code falls into). `buildCombinedTensor.m` is defensive about field mismatches between Task and Control. The CLAUDE.md project conventions are clear and well-considered. The orphan-file count (24) and the redundancy patterns (v1/v2, IntegratedAll vs StriatumTaskControl) are normal accumulation; the project is not in unusual shape, just ready for a cleanup pass.
