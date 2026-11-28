# Striatum–ACC research board

Open **http://100.71.46.21:8772/** while connected to Theo's private network (Tailscale).
The board runs on Theo's Mac, so it is reachable only while that Mac is awake and on Tailscale.

The browser and agent API share one persistent SQLite database on Theo's Mac (`~/Library/Application Support/striatum-board/board.sqlite3`). It unifies the entire StriatumACC project — across `main` and the active worktrees (`reliability-sigmoid`, `tcca-tom-sync`, `lfp-coherence`), MATLAB and Python sub-packages (`cca/`, `tcca/`, `lfp/`, `infotheory/`, `video/`, `rl_model/`, `popsim/`), and the manuscript figure plan — into one coherent, figure-first record.

## Four Research Pillars & Subject Domains (`a`–`h`, `x`, `admin`)

1. **1 · Integrative Thesis, Paper Architecture & Pipeline Coherence (`a, h`)**
   - `a` · Canonical state, branch integration & data pipeline (`5 cm` grid, trial layer, depth & cell-type fixes, unmerged branches, `spatial_binning.m` denominator, LP unification)
   - `h` · Manuscript narrative, figure architecture & meetings (reconciling the two-stage draft with the verified static-communication + local action-control evidence)
2. **2 · Behaviour, Video Kinematics & Two-Timescale RL Model (`b, c`)**
   - `b` · Corridor behaviour, top-camera video & movement controls (`IntegratedAll_v1` §4–5, `CorridorVsDark` velocity paradox, `video/` VR frame lock & Stringer face SVD encoding)
   - `c` · Two-timescale belief-state RL model & neural encoding bridge (`rl_model/` fast Kalman/TD critic + slow cost-driven actors, `encoding_v6` unique $\Delta R^2$ for Value and RPE in ACC/DLS/DMS)
3. **3 · Local Neural Coding: Units, Stability, Decoding & TCA Ensembles (`d, e`)**
   - `d` · Unit modulation, trial-to-trial reliability & position decoding (`SpatioTemporalActivityEvolution`, animal-level stability & decoding vs yoked Control 1, first-20-trials trajectory)
   - `e` · TCA population ensembles & ablation sufficiency (`tca_cv_rank.m` separate Task vs Control 1 rank-3 decomposition isolating the Task-specific ~95 cm pre-landmark component from the shared drift pair; `decode_ensemble_ablation.m`)
4. **4 · Inter-Area Communication: Spike CCA/tCCA, LFP & Extensions (`f, g, x, admin`)**
   - `f` · Spike communication subspaces (`cca/` fold-wise partial spatial CCA, `tcca/` equal-length float64 position-residualised temporal CCA, `popsim/` 10/10 ground-truth benchmark)
   - `g` · LFP band power, PAC, cross-probe coherence & information theory (`lfp/` vertical bipolar DP-clipped pipeline, `lfp-coherence` cross-probe theta MSC, `infotheory/` within-block permutation MI)
   - `x` · High-value extensions & salvageable legacy assets (disengaged-state decoding/CCA, Decreaser-only subspace, first-3-trials temporal dynamics, Coding Dimension LP-prototype similarity)

## Any agent, one interface

```sh
python3 -m research_board.cli --help
curl http://100.71.46.21:8772/api/board
curl http://100.71.46.21:8772/api/export
curl http://100.71.46.21:8772/api/items/<id>/history
python3 -m research_board.cli history <id>
```

See [the agent/API guide](static/agent-guide.txt) for the complete request contract.
Mutations require `Content-Type: application/json` and `X-Board-Client: <agent>`.

## Hosting and deployment

- Application: `~/Library/Application Support/striatum-board/app/`
- Database: `~/Library/Application Support/striatum-board/board.sqlite3`
- Backups: `~/Library/Application Support/striatum-board/backups/` (nightly at 03:10 local time)
- Logs: `~/Library/Logs/striatum-board.log` and `~/Library/Logs/striatum-board.backup.log`
- LaunchAgents: `com.theoamvr.striatum-board` and `com.theoamvr.striatum-board.backup`

Deploy or refresh evidence snapshots from the repository root with:

```sh
./research_board/deploy.sh
```
