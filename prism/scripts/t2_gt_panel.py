"""t2_gt_panel.py — P4-T2：GT 图像面板，补"大错长什么样"。

FIND-NET-2 证明误差是"尖峰重尾"（p99 在 large/giant 反超），但没说那些大错在图上长什么样。
本脚本对 large/giant 代表片画 GT / Baseline / FIND-Net / |差|，并高亮 >400HU 的误差体素。
"""
import glob, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/autodl-tmp/prism_framework")
from prism.models.find_net import FINDNet, FINDNetArgs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


# 尾部反超的代表片（large + giant）
slices = ["sample_002679", "sample_002906", "sample_001308"]

net = FINDNet(FINDNetArgs()).to("cuda")
net.load_state_dict(torch.load(os.path.join(D, "findnet_stage1_v2.1.pt"),
                               map_location="cuda", weights_only=False)["find_net"], assign=True)
net.eval()
t = lambda a: torch.from_numpy(a[None, None].astype(np.float32)).to("cuda")

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "font.size": 9})

for sid in slices:
    gt = rd(find(sid, "Target"))
    bl = rd(find(sid, "Baseline"))
    li = rd(find(sid, "LI"))
    mk = rd(find(sid, "Mask"))
    with torch.no_grad():
        raw = net.reconstruct(t(bl), t(li), t(mk))[0, 0].cpu().numpy()
    fn = backfill(raw, bl, mk)
    err = np.abs(fn - gt)
    tissue = (gt > AIR) & (mk <= MASK_EPS)
    big = tissue & (err > 400)

    fig, axes = plt.subplots(1, 5, figsize=(19, 4.1))
    panels = [(gt, "GT", "gray", -200, 400),
              (bl, "Baseline", "gray", -200, 400),
              (fn, "FIND-Net", "gray", -200, 400),
              (np.where(tissue, err, np.nan), "|FN - GT|", "inferno", 0, 400),
              (np.where(big, err, np.nan), ">400 HU (tail)", "autumn", 0, 1200)]
    for ax, (img, tt, cm, lo, hi) in zip(axes, panels):
        im = ax.imshow(img, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(tt, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle("%s  n_big(>400HU)=%d" % (sid, int(big.sum())), fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig("/root/autodl-tmp/PRISM/v2.2/gt_panel_%s.png" % sid, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("[save] gt_panel_%s.png  n_big=%d" % (sid, int(big.sum())))

print("done")
