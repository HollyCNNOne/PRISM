# 五层条件总账（Condition Ledger）

> 用途：让任何一个数字，都能在 30 秒内回答「哪个模型 × 哪批数据 × 哪个评分域 × 哪个协议 × 哪个环境」。
> 生成时间：2026-12-03（服务器重启后 P0 任务）。

---

## 一、全局共用条件（8 个 baseline 实验共享）

### ① 数据层（谁的数据）

| 项 | 值 |
|---|---|
| 生成管线 | skimage 平行束（radon/iradon），720 视角 |
| PSF | σ = 6.0（全尺寸统一，2026-11-21 定案） |
| 数据规模 | 3857 片 / 45 序列 / 7 case |
| 含金属片 | 167 片（4.3%）：head1 97 / head2 70 |
| held-out | `patients_head2`（12 序列，每 size 3） |
| 三关验证 | d_j 中位 5.79e6 ✅；分区 21.6/75.7/2.7% ✅；关2 ratio 269.0→78.7 HU（0.29）⏳ 含回填口径待复核 |

### ② 评测层（怎么算分）

| 项 | 值 |
|---|---|
| 评分域 | `tissue_mask(mk, gt, r=8)` = 非金属 ∩ 非回填(r=8) ∩ 非空气(gt>-500) |
| 评分域真源 | `prism/eval/domain.py::tissue_mask` |
| 区域 near | dilate(mask>1e-3, 8px) → dilate(..., 30px) 环带 ∩ 评分域 |
| 区域 streak | \|LI\| > p90（评分域内）且非 near（⚠ 已知失效，抓到骨缘） |
| 区域 far | 评分域 − near − streak |
| 正交指标 | 带限相关 ρ_σ / SSIM 三分解 / 方向余弦 / p99·>400HU / 误差自相关 |

### ③ 环境层（在什么机器上）

| 项 | 值 |
|---|---|
| GPU | RTX 3080 Ti（12 GB） |
| env pzneuro | torch（训练/推理），**无 skimage** |
| env agir | 有 skimage（数据生成、纯 numpy 分析） |
| 服务器 | connect.westb.seetacloud.com:13686 |
| 代码 | `_scratch/prism_repo`，分支 `feature/v2_incremental` |

---

## 二、各实验差异条件（模型层 + 协议层）

### 模型层：checkpoint 身份（P0-1 快照核实）

| checkpoint | 身份 | 完整 config 快照 |
|---|---|---|
| `findnet_stage1_v2.1.pt` | No-GF，epoch 58，val=0.3034 | md5 fe9ecf6f…（config 仅存 epoch=58，其余超参见 pipeline_v21_stage1.log） |
| `ssm_stage2_v22.pt` | baseline：nb=1/channels=32/kalman/bidirectional/max-z 8，d_ref=5509781.75 | md5 d1f83ff4…（step=800 是预算，实际早停 500，最佳 37.6@200） |
| `ssm_exp007_zcurv.pt` | use_z_curvature=True（其余同 baseline） | md5 424e1615… |
| `ssm_exp008_zfreq.pt` | zfreq_gain=1.0（其余同 baseline） | md5 cc121e75… |
| `findnet_stage1_v2.2_gf.pt` | GF 版，epoch 16 | md5 2439124e… |

> ⚠ 关键澄清：
> - `findnet_stage1_v2.1.pt` 的 config 只存了 epoch=58，lr/batch 等超参**不在 checkpoint 里**，需从训练日志补（lr=5e-5, cosine T_max=200→1e-6, batch=2, 927 片, 69 步时被切）。
> - `ssm_stage2_v22.pt` 的 config step=800 是**预算**，非实际停步（实际早停于 500）。

### 协议层：各实验的序列/代表片/指标

| 实验 | 序列数 | 代表片取法 | 主指标 |
|---|---|---|---|
| FIND-NET-1 (P1 无金属) | 40 张（mask.max≤1e-3，升序取） | — | MAE |
| FIND-NET-1 (P2 含金属) | 155 片 | — | FN/地板 |
| FIND-NET-2 | 12 序列（每 size 3） | 金属量最大的片 | p50/p90/p99/>400 |
| FIND-NET-3 | 6 条长序列 | — | 带限相关/边缘/SSIM |
| FIND-NET-4 | 6 条长序列 | — | corr(HP(Baseline),HP(GT)) |
| FIND-NET-5 | 6 条长序列 | — | 六参照 MAE/HF/相关 |
| SSM-1 | 6 条长序列 | — | μ/out/obs/zprior 带限相关 |
| SSM-2 | 6 条长序列 | — | 两臂多轴 + 靶心 |
| SSM-3 | 6 条长序列 | — | 逐片按距离 d 分箱 |

---

## 三、near 解剖类型（P0-2 最大空白，待人工标注）

数据集组成表已生成（`_scratch/dataset_composition/dataset_composition.csv`），
但 **near 区域是什么解剖（动脉瘤/血管/分叉/其他）尚未标注**。

- 这是解释「ρ_z(near)=0.28 vs ρ_z(far)=0.668」的关键
- 需人工/规则看图标注，标注后回填到组成表的 `near_anatomy` 字段

---

## 四、历史坑（条件不清晰导致的返工，已修复）

| 坑 | 本质 | 状态 |
|---|---|---|
| 评分域不一致（tissue_mask vs mask≤1e-3） | 评测层 | ✅ 已统一为 tissue_mask |
| 155 片混入 91 片训练病人 | 数据层 | ⏳ 待 P4-1 限定 held-out |
| 早停丢更优权重（36.6 未存） | 协议层 | ✅ 已记录，待改判据 |
| 单例（每尺寸 1 张） | 协议层 | ✅ 已改每序列代表片 |
| 域不一致（before/after 含回填，fn 排回填） | 评测层 | ✅ 已统一 |

---

## 五、产物索引

| 文件 | 路径 |
|---|---|
| checkpoint 快照 | `_scratch/checkpoint_snapshots/checkpoint_snapshots.json` |
| 数据集组成表 | `_scratch/dataset_composition/dataset_composition.csv` |
| 本条件总账 | `docs/CONDITION_LEDGER.md` |
