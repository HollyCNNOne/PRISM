# stage0-prior-granularity · DATA Log

> Data facts. Reasoning in `README.md`.

## 1. Training (freeze-ssm, 800 steps, max-z 16)

| prior | final down | checkpoint |
|---|---|---|
| midlow | 0.396 | `ssm_stage0_oracle_midlow.pt` |
| hpass | 0.459 | `ssm_stage0_oracle_hpass.pt` |
| edge | 0.357 | `ssm_stage0_oracle_edge.pt` (from stage0-oracle-prior) |

## 2. Eval (near σ=1, 6 sequences; ref_v2 reproduces 0.1054)

| prior | band_corr | edge_mag | edge_cos | HF_out | HF_gt | HF_ratio |
|---|---|---|---|---|---|---|
| V2 (ref) | 0.1054 | 1.153 | 0.311 | 681.9 | 163.9 | 4.16 |
| edge | 0.1204 | 0.877 | 0.309 | 314.7 | 163.9 | 1.92 |
| hpass | 0.1208 | 0.993 | 0.331 | 367.5 | 163.9 | 2.24 |
| midlow | 0.1006 | 1.418 | 0.308 | 842.3 | 163.9 | 5.14 |

## 2b. Multi-scale band_corr (near, σ=1/2/4/8/16)

| arm | σ=1 (detail) | σ=2 | σ=4 | σ=8 | σ=16 (large-scale) |
|---|---|---|---|---|---|
| V2 | 0.1054 | 0.1643 | 0.2178 | 0.2520 | 0.2742 |
| edge | 0.1204 | 0.1828 | 0.2490 | 0.3015 | 0.3370 |
| midlow | 0.1006 | 0.1551 | 0.2108 | 0.2623 | 0.2962 |
| hpass | 0.1208 | 0.1857 | 0.2542 | 0.3095 | 0.3458 |

- **hpass ≥ edge at every scale** (σ=1: +0.0004, σ=16: +0.0088) — correlation metric does NOT support
  the visual read "edge wins at large scale".
- **midlow helps low-freq, hurts high-freq**: σ=1 0.1006 < V2 0.1054, but σ=8 0.2623 > V2 0.2520,
  σ=16 0.2962 > V2 0.2742 — consistent with "midlow = coarse outline prior".
- **Metric gap (open question)**: band_corr = structure *correlation*, does NOT capture tissue-TYPE
  fidelity (bone vs soft tissue vs air) or tissue COVERAGE (hpass may under-fill small regions). The
  visual read identifies a dimension the correlation metric misses → needs a segmentation/coverage
  metric to quantify. **Pending user's detailed analysis.**

## 3. Artifacts

- Multi-scale JSON: `results/multiscale.json`
- Eval JSON: `/root/autodl-tmp/PRISM/v3_stage0/{midlow,hpass}/stage0_oracle.json`
- hpass anchor visual: `../visual_set/large_hpass/` (30 PNG 4-panel GT/Baseline/V2/hpass, metal window z∈[47,76]; gt/baseline/mask/out_oracle/out_v2 .npy)
- edge anchor visual: `../visual_set/large_oracle/`

## 4. Engineering

- MNetwork checkpoint added (fixes Z≥12 OOM): `m_network.predict_ckpt` + `algorithm1._predict`
  (`checkpoint(use_reentrant=False)` when grad enabled, direct predict under no_grad).
  Memory 8.5GB→4GB @ max-z 16. A-step ~94s is inherent (full bidirectional recursion + FIND-Net
  checkpoint recompute), NOT a bug — 800 steps ≈ 10.7h/prior.
