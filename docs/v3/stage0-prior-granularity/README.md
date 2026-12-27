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

## ⑥ What it proves

- **hpass wins**: band_corr 0.1208 (≈edge) + edge_mag 0.993≈1 (edge under-sharpens 0.877) +
  highest edge_cos 0.331 + artifact energy halved (HF 4.16→2.24).
- **Granularity rule**: the prior must be a **sparse high-frequency "structure-location" signal**
  (hpass texture / edge boundary), NOT a dense pixel-level outline (midlow blurred CT). Midlow
  makes FIND-Net over-rely on blurred pixel values → loses structure + injects artifacts.
- This sets the JEPA target: learn **where structure/texture exists**, not pixel reconstruction.

## ⑦ Source

Reuses `oracle_prior.py` (3 priors), `stage2_alternating.py --prior-mode`, `v3_stage0_oracle.py`,
`v3_stage0_visual.py`. Added MNetwork checkpoint (`m_network.py`/`algorithm1.py`) — uncommitted,
pending result finalization.
