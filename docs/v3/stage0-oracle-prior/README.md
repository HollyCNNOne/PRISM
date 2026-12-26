# stage0-oracle-prior — Line A Stage-0 Falsification: Oracle Structure Prior

> Slug: `stage0-oracle-prior` (CN「阶段 0 可证伪性预实验 · oracle 结构先验」)
> Status: ✅ Closed (**intermediate**) — prior helps but insufficient; proceed to 0-2.

## §0 Objective

Test whether "missing structure prior" is the true root cause of near-ring structure loss:
inject a GT-derived oracle **edge** prior into the MAR backbone. If near band_corr rises
significantly → Line A (JEPA) is viable. Answers `V3_TODO.md` §1 Experiment 0-1 (go/no-go gate).

## ① Environment

- Runtime: `westb.seetacloud.com` (AutoDL), SSH tool `../tools/_ssh.py`
- GPU: RTX 3080 Ti 12GB; conda env `pzneuro` (torch 2.14.1+cu130)
- Code: `prism_repo/prism/` (local) ↔ `/root/autodl-tmp/prism_framework/PRISM/` (server, sync `../tools/_sync.py`)
- Reproduce:
  ```bash
  cd /root/autodl-tmp/prism_framework && \
  /root/miniconda3/envs/pzneuro/bin/python -u PRISM/scripts/stage2_alternating.py \
    --data-dir /root/autodl-tmp/PRISM/training_data_astra \
    --resume /root/autodl-tmp/PRISM/training_data_astra/ssm_stage2_v22.pt \
    --freeze-ssm --prior-mode edge --steps 800 --max-z 16 \
    --cold-start-init obs --holdout-patient patients_head2 --lambda-mu 1.0 \
    --num-workers 0 --out .../ssm_stage0_oracle_edge.pt
  ```

## ② Config

- Fine-tune: **freeze SSM** (`m_net.requires_grad_(False)`); train FIND-Net only (incl. new `prior_fuse` 1×1 conv, random init).
- Prior: oracle **edge** (GT central-difference Sobel magnitude, per-slice 99.9-percentile normalized to [0,255], same domain as LIct).
- Loss: V2's `L_down` (MSE + λ_ssim 0.1·SSIM + λ_grad 0.1·Sobel) + `L_mu` 1.0 + `L_Q` + `L_pc`; with SSM frozen, gradient flows only to FIND-Net.
- Hyper-params: FIND-Net lr 2e-4; batch A=1/B=2; steps 800; `--max-z 16`; d_ref 5509781.75; cold_start obs.

## ③ Dataset

- **Data-layer tag: analytic simulation (ASTRA parallel-beam, `regen_skimage` + `regen_phys`)**
- Source: `/root/autodl-tmp/PRISM/training_data_astra/`; 3857 samples total; 1853 train (held-out patients_head2 excluded).
- A sequences 12 (lengths [90×4, 183×4, 185×4], truncated to max-z 16) + B single slices 21; held-out = patients_head2 (12 sequences, anchor large seq14 = 217 slices).

## ④ Procedure

1. Fix V2 latent bug: `find_net.py` `etaX_S/etaM_S/K_q/tau` built via `.expand()` → stride-0 params (shared memory; `load_state_dict` failed); add `.contiguous()`.
2. Locate OOM root cause: MNetwork graph not checkpointed (~170MB×2Z) → `--max-z 16` (same as V2's successful config).
3. Implement oracle-prior path: `oracle_prior.py` + `FINDNet.prior_fuse` + trainer threading + `stage2_alternating.py` CLI flags.
4. Freeze SSM, fine-tune FIND-Net 800 steps; eval `v3_stage0_oracle.py` (near band_corr/edge/HF, 6 sequences) + `v3_stage0_visual.py` (anchor set 217 slices).

## ⑤ Result

See `DATA_LOG.md` §2. Near band_corr σ=1: V2 0.1054 → oracle **0.1204 (+14%)**; HF_ratio 4.16 → **1.92 (artifact energy halved)**.

## ⑥ What it proves

- **Intermediate**: missing structure prior is one true root cause (prior works: band_corr↑14% + artifact energy halved),
  but the edge (Sobel magnitude) granularity is too local / semantically weak — **below the 0.15 threshold**.
- Maps to Line A stage-0 gate「⚠️ intermediate → proceed to 0-2 (prior granularity / injection)」.
- Side findings: V2 has a stride-0 param bug (per-stage step sizes share memory); training memory bottleneck is MNetwork, not FIND-Net.

## ⑦ Source (7 files changed)

| File | Change |
|---|---|
| `prism/models/oracle_prior.py` | new: edge/hpass/midlow priors |
| `prism/models/find_net.py` | stride-0 fix + `use_prior`/`prior_fuse`/`prior` arg |
| `prism/training/trainer.py` | prior threading + `_oracle_priors` |
| `prism/utils/config.py` | `prior_mode` field |
| `prism/scripts/stage2_alternating.py` | `--prior-mode/--freeze-ssm/--resume` |
| `prism/scripts/v3_stage0_oracle.py` | new: eval script |
| `prism/scripts/v3_stage0_visual.py` | new: anchor-set visualization |
