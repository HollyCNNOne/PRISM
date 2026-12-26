# stage0-oracle-prior · DATA Log

> Data facts (values / indices / protocol / deprecation). Reasoning & conclusion in `README.md`.

## 1. Training

- checkpoint: `/root/autodl-tmp/PRISM/training_data_astra/ssm_stage0_oracle_edge.pt`
- resume: `ssm_stage2_v22.pt` (d_ref 5509781.75, step 800)
- d_ref = 5509781.75; A 12 sequences ([90×4, 183×4, 185×4], `--max-z 16` truncated) + B 21 slices
- Loss trajectory (A-step down/mu, B-step down):

| step | down | mu | B down |
|---|---|---|---|
| 200 | 1.0958 | 0.5580 | 1.0517 |
| 400 | 0.4730 | 0.2727 | 0.3963 |
| 600 | 0.3963 | 0.2293 | 0.2947 |
| 800 | 0.3569 | 0.2113 | 0.2610 |

## 2. Eval (near region, σ=1, 6 sequences; script reproduces V2 = 0.1054 ≈ known 0.105)

| metric | V2 baseline | oracle(edge) | Δ |
|---|---|---|---|
| band_corr (primary) | 0.1054 | **0.1204** | +14% |
| edge_mag (≈1) | 1.153 | 0.877 | ↓ |
| edge_cos (→1) | 0.311 | 0.309 | ≈ |
| HF_out | 681.9 | 314.7 | ↓ |
| HF_gt | 163.9 | 163.9 | — |
| HF_ratio (≈1) | 4.16 | **1.92** | artifact energy halved |

## 3. Artifacts

- Eval JSON: `results/stage0_oracle.json`
- Anchor comparison (this experiment's visual output): `../visual_set/large_oracle/` (30 PNG 4-panel GT/Baseline/V2/Oracle + `out_oracle.npy`; trimmed to metal window z∈[47,76], full 217 on server)
- Anchor baseline: `../visual_set/large/` (gt / baseline / mask / out .npy, also trimmed to 30 slices)

## 4. Engineering facts

- **stride-0 bug**: `find_net.py` `etaX_S/etaM_S/K_q/tau` had stride-0 first dim (`.expand()` non-contiguous views);
  per-stage step sizes shared memory, `load_state_dict` raised "single memory location". Added `.contiguous()`; strict load passes.
  (checkpoint values were already independent → the training-time code was contiguous; current was a regression.)
- **OOM root cause**: MNetwork graph not checkpointed (~170MB×2Z), gradient flows through state `S.mu` even with freeze-ssm.
  Measured: Z=8/16 OK, Z=32/90/185 OOM (11.1~11.6 GiB) → workaround `--max-z 16`.
