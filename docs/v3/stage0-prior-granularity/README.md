# stage0-prior-granularity — Line A Stage-0.2: Prior Granularity Scan

> Slug: `stage0-prior-granularity` (CN「阶段 0-2 · 先验粒度」)
> Status: ✅ Closed — **hpass (texture) wins**; coarse (midlow) hurts.

## §0 Objective

`stage0-oracle-prior` showed edge prior helps but is weak (band_corr 0.105→0.120). This scan
answers **which prior granularity carries the right "structure-existence" semantics**: fine
boundary (edge) vs texture (hpass) vs coarse pixel outline (midlow).

## ① Environment

Same as `stage0-oracle-prior`. Server `westb.seetacloud.com` (RTX 3080 Ti 12GB, env `pzneuro`).

## ② Config

Freeze SSM + fine-tune FIND-Net 800 steps, `--max-z 16`, `--prior-mode {edge,midlow,hpass}`.
Note: MNetwork (SSM) predict is now gradient-checkpointed (`m_network.predict_ckpt` +
`algorithm1._predict`) to fix the Z≥12 OOM; this adds ~10% recompute overhead, does not change
the result. Edge was re-evaluated with the same protocol for a clean 3-way comparison.

## ③ Dataset

Analytic simulation (ASTRA parallel-beam), `training_data_astra`; held-out `patients_head2`,
6 sequences; near region σ=1.

## ④ Procedure

Freeze SSM → fine-tune FIND-Net with each prior → eval `v3_stage0_oracle.py` (near band_corr/
edge/HF). Anchored visual set for the winner (hpass) via `v3_stage0_visual.py` (metal window
z∈[47,76]).

## ⑤ Result (near σ=1)

| prior | band_corr | edge_mag(≈1) | edge_cos(→1) | HF_ratio(≈1) |
|---|---|---|---|---|
| V2 baseline | 0.1054 | 1.153 | 0.311 | 4.16 |
| edge (boundary) | 0.1204 | 0.877 | 0.309 | 1.92 |
| **hpass (texture)** | **0.1208** | **0.993** | **0.331** | **2.24** |
| midlow (coarse) | 0.1006 | 1.418 | 0.308 | 5.14 |

Multi-scale band_corr (near, σ=1/2/4/8/16) — `results/multiscale.json`:

| arm | σ=1 | σ=2 | σ=4 | σ=8 | σ=16 |
|---|---|---|---|---|---|
| V2 | 0.1054 | 0.1643 | 0.2178 | 0.2520 | 0.2742 |
| edge | 0.1204 | 0.1828 | 0.2490 | 0.3015 | 0.3370 |
| midlow | 0.1006 | 0.1551 | 0.2108 | 0.2623 | 0.2962 |
| hpass | 0.1208 | 0.1857 | 0.2542 | 0.3095 | 0.3458 |

## ⑥ What it proves

- **hpass wins at every scale** (correlation): σ=1 +0.0004 … σ=16 +0.0088 over edge; both >> V2.
- **Granularity rule**: the prior must be a **sparse high-frequency "structure-location" signal**
  (hpass texture / edge boundary), NOT a dense pixel-level outline (midlow blurred CT). Midlow
  hurts high-freq (σ=1 0.1006 < V2) but *helps* low-freq (σ=16 0.2962 > V2) — coarse outline.
- **Open metric gap**: the visual read says edge is better at large-scale **tissue-TYPE fidelity**
  (which tissue is where) and hpass may **under-fill** small regions — but band_corr is a
  *correlation*, blind to tissue-type fidelity and coverage. This gap is a real evaluation-system
  finding: correlation ≠ clinical tissue fidelity. Needs a segmentation/coverage metric (pending
  user's detailed analysis).
- JEPA target unchanged: learn **where structure/texture exists**, not pixel reconstruction.

## ⑦ Source

Reuses `oracle_prior.py` (3 priors), `stage2_alternating.py --prior-mode`, `v3_stage0_oracle.py`,
`v3_stage0_visual.py`. Added MNetwork checkpoint (`m_network.py`/`algorithm1.py`) — uncommitted,
pending result finalization.
