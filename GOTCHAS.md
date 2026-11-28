# StriatumACC gotchas

- **Partial CCA in float32 is wrong in high-unit windows.** tcca's z-scored
  activity was float32, so `partial_out` ran its least squares in single
  precision. Windows with 200+ units and silent units are rank-deficient
  (condition ~1e16-1e17): held-out CC1 came out up to 0.74 off (animals 2, 5).
  `zscore_over_reference` now returns float64; keep every regression float64.
- **Epoch windows differ in length; compare them only after matching.** The
  naive window holds ~20 % more running bins than the expert one. Held-out CC1,
  the IFI and the Ginis all depend on length (small at 3-8k bins: CC1 -0.0015
  per 11 % cut), so tcca epoch changes are tested in `run_length_matched.py`
  (whole-trial cuts, 40 draws), never on full windows.
- **Membership needs cross-loadings, not raw CCA weights.** Units sharing a
  signal split its weight, and top-quartile weight sets look like "turnover".
  Chance Jaccard for two random top-quartile sets is 1/7 (0.14), not 0.25.
- **macOS `/bin/bash` is 3.2: no `declare -A`.** Launch parallel jobs from
  Python (`subprocess.Popen` + `wait`), not shell job control.
- **MATLAB products before 2026-09-25 mix two trial numberings.** `ProcessStriatum*.m`
  filtered only `trialData` by `goodTrials`; lick errors (so the learning point)
  and the spatial/dark unit arrays were the first `n_trials` RAW trials. Differs
  only for 1212 (raw 102) and 409 (last trial). Fixed; products now carry
  `preprocessed_data.good_trials`. In Python, get trials only through
  `striatum_lfp.trials` (it reads either generation).
- **Control probe-2 bundles run on their own clock.** `<m>_v1_raw.mat`
  `VR_times_synched` drifts 6-48 ms (513) and 116-159 ms (817) from probe 1's;
  task bundles are identical. Map probe-2 data with `probe2_on_probe1_clock.m`,
  never slice it with probe 1's frame indices.
- **LFP exports are already common-median referenced; channel 191 is the
  Neuropixels reference site** (SD ~14x a normal channel). Depth-sorted
  neighbours c, c+1 share a row (0 um vertical): a bipolar pair is c, c+2.
- Unit depths (`goodcluster2(:,2)`) are Kilosort ycoords, 20-3840 um; the export's
  `depth_to_save` is 0-3820. Area CSVs are in the unit convention.
- zsh `print "--- ..."` reads the leading dashes as options and prints nothing:
  use `print -r -- "..."`. And a chain that echoes `exit $?` without stopping
  hides failures -- `ProcessStriatumTask.m`'s tail used an undefined `task_data`
  for months.
- Top-camera video (`video output/Top (02G55471207)`) is **triggered once per
  VR frame**: frame i of the concatenated parts = row i of the VR log (counts
  are identical; verified at r = 0.98 in 1206). The filename start times are the
  moments the camera was ARMED, often ~11 min early, and the header's 68 fps is
  meaningless. Timestamp frames with the VR `time` column (and hence NP via
  `VR_times_synched`). Never fit a behavioural clock. 1212 is the exception to
  check: 346,286 frames vs 345,684 rows across its two VR files.
- **Partialling before cross-validated CCA leaks.** `striatum_cca.partial.partial_out_tensor`
  fits the confound regression on ALL of an epoch's (trial, bin) samples, then
  `core.cca_cv` holds out trials. The residualising projection mixes training
  rows into test rows. Synthetic, no true coupling: 16 random confounds raise
  held-out CC1 from 0.024 to 0.046. The bias fades as the true CC grows. It
  affected `prepare_pair_partial` (the committed partial CCA) and
  `prepare_pair_confounded`. **Fixed 2026-09-26:** held-out quantities now
  partial inside the folds (`core.cca_cv zx=`, via `pipeline.held_out_cca`).
  Never feed in-sample partialled `scores_*` to `cca_cv`. Cross-fitting is
  not a fix; it measured worse.
- OpenCV 4.10 `cv2.phaseCorrelate(a, b, window)` multiplies `a` and `b` by the
  window IN PLACE. A frame loop that reuses the previous array windows it twice
  and biases every shift. Pass fresh copies (`video/src/striatum_video/motion.py`).
- VR log filenames pad neither date nor time: `Test01_2024116_196.csv` =
  2024-11-6 19:06. The date is ambiguous (2024121 = 1 Dec or 21 Jan), so take it
  from the recording.

- LFP `data_to_save` units and source band are undocumented: never use an
  absolute amplitude threshold to decide whether signal exists; audit exact
  zeros, finite values and scale-free temporal/spectral structure separately.
- Equal LFP/spike array lengths and VR timestamps fitting inside the nominal
  grid are necessary compatibility checks, not proof of sample-zero alignment.
- Referencing effects are session- and frequency-specific: common-median
  referencing suppresses 614's ~154 Hz peak but not its ~74 Hz peak, and does
  not materially change either peak in 727/731.
- MATLAB `run('/abs/path/script.m')` cds into the script's folder for the
  duration: relative `load()` inside resolves there first and can silently
  shadow-load a same-named file (bit us with a synthetic test fixture).
- Never hold two `preprocessed_data*.mat` structs in RAM at once — each
  expands to tens of GB (binned_spikes_trials/darkData/corridorData payloads);
  load sequentially and extract slim fields. Same class: never snapshot
  `all_data` while the per-animal loop mutates it (copy-on-write doubles peak
  RAM); both patterns OOM-killed MATLAB with no error dialog (2026-08-10).
  The same holds ACROSS processes: two `matlab -batch` jobs that each load a
  product (IntegratedAll_v1, Run_TCA_pipeline, ...) SIGKILL one another (exit
  137, empty log tail). Chain MATLAB jobs sequentially. (2026-10-08)
- `clearvars -except all_data` + load-only-if-absent lets a leftover cohort's
  all_data be silently processed under another cohort's filename; the Process
  scripts now assert cohort identity by mouseid — keep that guard.
- Velocity in MutualInformationStriatum_v2 / Nonlinear_Epoch_Decoding /
  CrossSpatialBinDecoding is hardcoded `(4*1.25)./durations` (assumes 5 cm
  bins): every 2.5 cm-era velocity-dependent result was 2× too high.
- Control probe-2 raw files are lowercase `<id>_v1_raw.mat`; task ones are
  uppercase `<id>_V1_raw.mat`. Case-insensitive macOS hides mismatches that
  break on the Linux cluster.
- Task depth-CSV id 507 = recording `0705_M1_Vishal` (MMDD swap), deliberately
  excluded from `all_mouse_ids`; control2 CSV row 624 likewise unused.
- LFP file `727voltage_data_384ch.mat` has **no underscore** before `voltage` while
  every other export does. An f-string pattern `f"{mouse}_voltage_data_384ch.mat"`
  drops mouse 727 silently, with no error. Use `cohort.parse_lfp_filename`. (2026-08-27)
- The probe-2 LFP file is lowercase `<m>_v1_voltage_data_384ch.mat` but the probe-2
  spike bundle is uppercase `<m>_V1_raw.mat`. Deriving one path from the other by
  string substitution works by accident on this case-insensitive volume and fails
  on a case-sensitive one. Use `config.raw_mat(mouse, probe)`. (2026-08-27)
- Depth bands in the CSVs can touch: 1206's probe 2 has DG ending and CA1 starting
  at 1160 µm. MATLAB assigns areas in CSV column order and lets the **last** write
  win (DG), so independent boolean masks double-label that channel.
  `geometry.channel_area_masks` now applies the same precedence. (2026-08-27)
- LFP file identity: raw |r| between an LFP envelope and a candidate's MUA is not
  comparable across candidates. An animal whose MUA carries a synchronous artefact
  correlates with *every* file and steals rows. Divide each candidate column by its
  median across files (`cohort.column_normalise`) before taking the argmax. (2026-08-27)
- A decoding null that permutes TRIALS is no null at all when every trial carries
  the same target sequence: for corridor position, `y` = 0..49 repeated per trial,
  so a trial permutation leaves it bit-identical and the "null" re-runs the real
  decoder. It looked like a real null because it returned a plausible non-zero R².
  Rotate the labels *within* each trial instead (`arms.circular_shift_targets`).
  With the broken null, LFP decoding looked like chance; with the correct one, 12/12
  striatal/ACC cells survive BH-FDR. (2026-08-27)
- MATLAB's `spatial_binned_data.durations` is the UNCLIPPED VR span, while the spike
  sum it feeds uses npx indices clipped to the trial length. Validating a new binning
  against `durations` therefore flags each trial's LAST bin as a mismatch even when
  the binning is correct. Compare against the clipped range. (2026-08-27)
- `npx_index`-style clipping hides a truncated trial: a trial running off the end of
  a short export comes back looking like one that finishes exactly at the last
  sample. Only the UNCLIPPED VR time distinguishes them (`bandpower.truncated_trials`);
  this bites 1212, whose export stops 41 min before its session does. (2026-08-27)
- Two reliability numbers on the same data can both be right and look contradictory:
  split-half over ~100-trial halves measures the reproducibility of the MEAN spatial
  profile (LFP: 0.48–0.92), while the project's 5-trial moving window measures whether
  any SINGLE trial resembles its neighbours (LFP: 0.00–0.09 above shuffle). Say which
  one a number is. The unit pipeline's `stability_by_animal.csv` is the second kind.
  (2026-08-28)
- Any `tcca` result written before 2026-08-12 predates the cell-type fix: FS-exclusion
  was a NO-OP in V1/CA1/DG (no cell type assigned at all) and ACC used the striatal
  four-way rule. Re-running the 2026-08-11 epoch grid on corrected types drops
  122 -> 107 FS-excluded cells at b25 (animal 11's DG falls to 3 units) and moves 83
  of the 107 survivors, worst cc1 0.73. FS-INCLUDED arms are immune (inclusion ignores
  the label) — use them to separate a labelling change from a code change.
- Partial CCA can annihilate rank, and nothing in `epoch_metrics*.csv` shows it:
  `k_eff` is `min(K, n_units_x, n_units_y)`, the PRE-partial dimensionality. Measured:
  animal 14's ACC has 21 units and Z = 13, but only 14 directions survive partialling —
  the rest sit at relative singular values of 1e-9. Such cells' cc1 swings by up to 0.4
  purely on the CCA rank tolerance, so their communication estimate is not trustworthy
  under any implementation. Check the post-partial spectrum before believing a
  partial-CCA cell; a plain-CCA run is unaffected (0/153 cells move on the rank rule).
- At n = 9-11 animals the two-sided Wilcoxon p sits on a coarse discrete lattice
  (0.0020, 0.0039, 0.0156, 0.0391, ...). An unchanged p across two runs is NOT evidence
  of unchanged data — medians moved by up to 40% under identical p-values in the
  2026-08-28 grid re-run. Compare medians and effect sizes, not p-values.
- Control raw bundles use lowercase `<id>_v1_raw.mat` while task uses uppercase
  `<id>_V1_raw.mat`, and the two cohorts' depth CSVs have overlapping mouse-number
  ranges. Never resolve a control animal through a task path or CSV — pass a
  `config.Cohort`. (2026-08-28)
- Control mouse 408 has a raw bundle AND an LFP export but is absent from
  `OrganiseStriatumDataControlIncV1.m:20` (as 507 is on the task side). Any cohort
  built by scanning a directory picks it up. (2026-08-28)
- Split-half reliability grows with trial count, so a task/control comparison of it
  is confounded whenever the groups have different session lengths. Match n before
  believing a group difference — and then check the BEHAVIOUR: task animals'
  speed profile is far more stereotyped than yoked controls' (split-half r 0.98 vs
  0.68), and the LFP spatial profile largely tracks speed, so a "more reliable LFP"
  result can be entirely behavioural. (2026-08-28)
- Yoked controls have no learning point. IntegratedAll_v1 gives them the TASK
  cohort's average LP, so control "epochs" are matched time windows. A change that
  appears in both groups over those windows is time in the apparatus, not learning
  — which is exactly what the LFP gamma rise turned out to be. (2026-08-28)
- The 5 s dark inter-trial period is NOT a stationary baseline. The VR position
  keeps integrating the wheel in the dark (`darkData.trial_position` runs 0 → ~150
  a.u. before the corridor teleports it back to 0), and animals run FASTER in the
  dark than in the corridor (task 27 vs 17 cm/s over the epoch windows, moving
  94% of dark time), with dark speed rising Naive → Expert (21 → 32 cm/s). Any
  dark-vs-corridor or dark-across-epoch rate difference carries a speed
  component. `corridor_vs_dark_checks.py`. (2026-09-07)
- Z-scoring each state on its own removes the session-mean corridor-vs-dark
  offset by construction; only the differential across-epoch trend survives. The
  common per-unit z over both states (CorridorVsDarkActivity.m) preserves the raw
  contrast's sign in 100% of units. State which rule a panel uses. (2026-09-07)
- `preprocessed_data*.mat` small fields (darkData positions/times, dark and
  spatial rates, lick errors) can be read with h5py in seconds; MATLAB `load` of
  the whole struct takes tens of GB. h5py returns MATLAB `(units x bins x trials)`
  as `(trials x bins x units)` — transpose. (2026-09-07)
- Figures are saved twice under different names: `save_to_svg('<Name>')` writes
  `figures/<Name>.png` and `save_all_open_figures('<prefix>')` writes
  `figures/<prefix>_NN_<name>.png` for the same figure. Deck/collector selectors
  must pick ONE family, and a few panels exist only under the numbered name
  (two corridor-vs-dark panels do). Check both before concluding a figure is
  absent. (2026-09-08)
- A deck section whose glob matches nothing fails silently — `build_deck.js`
  dropped 19 TCA pipeline figures for a month because the section matched
  `tca_(balanced|unbalanced)_NN_` while the files are `tca_NN_`. The builder now
  prints unused figures by family every run; read that report. (2026-09-08)
- Adding a figure to a MATLAB plotting script RENUMBERS every `save_all_open_figures`
  slot after it, so the previous sweep's files linger under names that now point at
  different content. The deck builder dedupes by slot and takes the newest, but a
  name-based lookup grabs the wrong vintage. After changing the figure set, delete
  the `<prefix>_NN_*` files older than the sweep (check first that every stale slug
  is reproduced by the new run). 164 such twins were removed on 2026-09-08.
- `PreprocessStriatumControl2.m` checked `exist('Striatum project/preprocessed_data_control2.mat')`
  while its load/save used a bare filename, so it neither found nor wrote the product
  `project_cfg` declares. Paths in a pipeline script come from `project_cfg`, never
  from a literal. (2026-09-08)
- Every figure from `IntegratedAll_v1`, `SpatioTemporalActivityEvolution` and
  `CorridorVsDarkActivity` was written TWICE and pixel-identically: once under its
  descriptive `save_to_svg` name, once under a positional `<prefix>_NN_` name by the
  `save_all_open_figures` safety sweep. 130 images, 59 MB. `save_to_svg` now tags the
  figure (`SaveToSvgNames` appdata) and the sweep skips tagged figures — so it stays
  the only save path for `Run_TCA_pipeline` and `ensemble_analysis`, which name no
  figures at all. Never add a sweep to a script whose figures are already named.
  (2026-09-09)
- Two pairs of sections in `SpatioTemporalActivityEvolution` built DIFFERENT figures
  under byte-identical filename expressions, so the later save silently overwrote the
  earlier: the two temporal-skewness sections, and the MeanDist histogram vs KDE
  sections (14 figures). Only the numbered sweep copy of the first of each pair
  survived. Fixed with `_SpaceAveraged` and `_KDE_` suffixes. When adding a section
  that mirrors an existing one, grep its save name before reusing the expression.
  (2026-09-09)
- A bipolar derivation must average NON-OVERLAPPING adjacent pairs.
  `np.mean(np.diff(x, axis=1), axis=1)` reads like "the average local
  difference" and is algebraically `(x[:, -1] - x[:, 0]) / (n - 1)` — one wide
  pair across the whole area, resting on two channels, cancelling far less of
  the far field than a local pair. Use `psi.bipolar_derivation`. (2026-09-17)
- Restricting two groups to a shared RANGE of a confounding variable does not
  match their DISTRIBUTIONS of it. For within- vs across-area channel pairs on
  this probe, the shared separation range still leaves within-area pairs 216 µm
  closer, and that imbalance correlates with the contrast at r = −0.63: the
  range-restricted answer was +0.073 where the exactly-matched answer is −0.008.
  Channel depths are on a 20 µm grid, so match on the exact value. (2026-09-17)
- A synthetic "null" field built by summing Gaussian-weighted sources over a
  FINITE depth range is not translation-invariant: channels near the ends draw
  on fewer sources, are smoother, and correlate more with their neighbours. It
  produced a spurious within > across of 0.08 and would have validated a false
  positive. Sample from a stationary kernel instead. (2026-09-17)
- VR position keeps increasing during the 5 s DARK inter-trial period, not only
  in the corridor, so "first sample at or past 100 a.u." as a reward-zone-entry
  rule fires in the dark on some trials. Task animal 523 trial 1: naive rule
  3185 ms, corridor-restricted rule 10478 ms, corridor starts at 5001 ms — a 7 s
  mis-alignment on a subset of trials while looking fine on the rest. Mask to
  `trial_world > 6` first (`striatum_info.trials.reward_zone_entry`). (2026-09-17)
- The per-trial cell arrays in `preprocessed_data5cm.mat` do not all have the
  same length. For 1212 and 409, `binned_spikes_trials` and `npx_times_trials`
  carry ONE MORE entry than `trialData`, `n_trials` and `zscored_lick_errors`.
  `n_trials` is authoritative; indexing spikes by their own length reads a trial
  with no behaviour attached and throws only if you are lucky. (2026-09-17)
