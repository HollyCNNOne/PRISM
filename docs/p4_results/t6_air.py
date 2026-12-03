"""t6_air.py — P4-T6：空气区（gt<-500）的"填塞"评估。

评分域 tissue_mask 排除了空气（gt>-500），所以"模型把空气抬成组织"这类误差从未被统计。
本脚本补上：对 held-out 代表片，算空气区的 MAE + 被"填"（fn 抬到 >-500）的比例 + 平均抬升。
"""
import glob, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/autodl-tmp/prism_framework")
from prism.models.find_net import FINDNet, FINDNetArgs

D = "/root/autodl-tmp/PRISM/training_data_astra"
MASK_EPS = 1e-3
AIR = -500.0


def rd(p):
    return np.fromfile(p, np.float32).reshape(512, 512)


def find(sid, sub):
    for sp in ("train", "val"):
        p = os.path.join(D, sp, sub, sid + ".raw")
        if os.path.exists(p):
            return p
    return None


def backfill(pred, baseline, mask, r=8):
    b = torch.from_numpy((mask > 0.5).astype(np.float32))[None, None]
    dil = F.max_pool2d(b, kernel_size=2 * r + 1, stride=1, padding=r)[0, 0].numpy()
    return (1.0 - dil) * pred + dil * baseline


rep_slices = ["sample_002259", "sample_002457", "sample_002679", "sample_002906",
              "sample_003501", "sample_003593", "sample_003671", "sample_003808",
              "sample_000809", "sample_001056", "sample_001127", "sample_001308"]

net = FINDNet(FINDNetArgs()).to("cuda")
net.load_state_dict(torch.load(os.path.join(D, "findnet_stage1_v2.1.pt"),
                               map_location="cuda", weights_only=False)["find_net"], assign=True)
net.eval()
t = lambda a: torch.from_numpy(a[None, None].astype(np.float32)).to("cuda")

print("=== air region (gt<-500) fill-in assessment ===")
print("%-18s %10s %10s %9s %9s %10s" % ("slice", "tissue_MAE", "air_MAE", "air_frac", "filled", "mean_lift"))
rows = []
for sid in rep_slices:
    gt = rd(find(sid, "Target"))
    bl = rd(find(sid, "Baseline"))
    li = rd(find(sid, "LI"))
    mk = rd(find(sid, "Mask"))
    with torch.no_grad():
        raw = net.reconstruct(t(bl), t(li), t(mk))[0, 0].cpu().numpy()
    fn = backfill(raw, bl, mk)
    air = gt < AIR
    tissue = (gt > AIR) & (mk <= MASK_EPS)
    if air.sum() < 500 or tissue.sum() < 500:
        continue
    e_tissue = float(np.abs(fn - gt)[tissue].mean())
    e_air = float(np.abs(fn - gt)[air].mean())
    filled = float(((fn > AIR) & air).mean())
    lift = float((fn[air] - gt[air]).mean())
    print("%-18s %10.1f %10.1f %8.1f%% %8.1f%% %10.1f" %
          (sid, e_tissue, e_air, air.mean() * 100, filled * 100, lift))
    rows.append((sid, e_tissue, e_air, float(air.mean()), filled, lift))

import csv, statistics
out = "/root/autodl-tmp/PRISM/v2.2/air_t6.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["slice", "tissue_mae", "air_mae", "air_frac", "filled_frac", "mean_lift"])
    w.writerows(rows)
print("[save]", out)
if rows:
    print("summary: tissue_MAE median %.1f | air_MAE median %.1f | filled median %.1f%% | lift median %.1f HU" %
          (statistics.median(r[1] for r in rows), statistics.median(r[2] for r in rows),
           statistics.median(r[4] for r in rows) * 100, statistics.median(r[5] for r in rows)))
