"""viz_effect_panorama.py — 处理效果全景图（组会用）。

2 张伪影最重的代表片（large sample_002679 / giant sample_002906），
每片：上排 GT / Baseline / FIND-Net / FIND-Net+SSM，下排对应误差图，误差图下方标 MAE。
让"输入多脏 → 处理完多干净 → 金属附近那圈怎么都消不掉"一眼可见。
"""
import argparse, glob, json, os, sys
import numpy as np
import torch

_FR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _FR)
from prism.data.dataset import make_theta_sequence_loader
from prism.models.m_network import MNetwork
from prism.models.find_net import FINDNet, FINDNetArgs
from prism.recursion.algorithm1 import forward_backward
from prism.training.trainer import SSMTrainer
from prism.utils.config import SSMConfig
from prism.eval.domain import tissue_mask

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MASK_EPS = 1e-3


def read_raw(p):
    return np.fromfile(p, np.float32).reshape(512, 512)


def find_split(d, sid, sub):
    for sp in ("train", "val"):
        p = os.path.join(d, sp, sub, sid + ".raw")
        if os.path.exists(p):
            return p
    return None


def run_sequence(m, fn, conf, tr, data_dir, sids, dev):
    loader = make_theta_sequence_loader(
        os.path.join(data_dir, "train", "Target"),
        os.path.join(data_dir, "train", "Baseline"),
        os.path.join(data_dir, "train", "LI"),
        os.path.join(data_dir, "train", "Mask"),
        os.path.join(data_dir, "train", "Phys"))
    sm = loader(sids)
    Z = len(sids)
    th = [{k: v.unsqueeze(0).to(dev) for k, v in t.items()} for t in sm["thetas"]]
    mm = sm["metal_mask"].unsqueeze(0).permute(0, 2, 1, 3, 4).to(dev)
    xh = sm["x_hat"].unsqueeze(0).to(dev)
    li = sm["li"].unsqueeze(0).to(dev)
    dv = xh.permute(0, 2, 1, 3, 4)
    lv = li.permute(0, 2, 1, 3, 4)
    dirty = [dv[:, :, z] for z in range(Z)]
    li_l = [lv[:, :, z] for z in range(Z)]
    masks = [mm[:, :, z] for z in range(Z)]
    obs = tr._observer(dirty, masks, li_l)
    m.eval(); fn.eval()
    with torch.no_grad():
        res = forward_backward(m, th, conf.d_ref, recursion=conf.recursion,
                               observer=obs, gain_mode=conf.gain_mode)
        ssm = tr._final_output(res, dirty, masks, li_l)
        # FIND-Net 列：用 LI（线性插值 MAR）当 LIct，与实验数据（FIND-NET-1/2）一致；金属区回填 Baseline
        fn2d = torch.stack([tr._backfill(fn.reconstruct(dirty[z], li_l[z], masks[z]), dirty[z], masks[z]) for z in range(Z)], dim=2)
    m.train(); fn.train()
    return ssm[0, 0].cpu().numpy(), fn2d[0, 0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/PRISM/training_data_astra")
    ap.add_argument("--ckpt", default="/root/autodl-tmp/PRISM/training_data_astra/ssm_stage2_v22.pt")
    ap.add_argument("--slices", default="sample_002679,sample_002906",
                    help="代表片（逗号分隔，各取所在序列）")
    ap.add_argument("--out", default="/root/autodl-tmp/PRISM/v2.2/effect_panorama.png")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device

    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    cfg = ck.get("config", {})
    m = MNetwork(nb=cfg.get("nb", 1), channels=cfg.get("channels", 32),
                 use_velocity=cfg.get("use_velocity", True),
                 shadow_r0=cfg.get("shadow_r0", 1.0 / 9.0),
                 use_z_curvature=cfg.get("use_z_curvature", False)).to(dev)
    fn = FINDNet(FINDNetArgs()).to(dev)
    m.load_state_dict(ck["model"])
    fn.load_state_dict(ck["find_net"])
    conf = SSMConfig(nb=cfg.get("nb", 1), channels=cfg.get("channels", 32),
                     d_ref=cfg["d_ref"], gain_mode=cfg.get("gain_mode", "kalman"),
                     findnet_lict_source=cfg.get("findnet_lict_source", "mu"),
                     backfill_r=cfg.get("backfill_r", 8),
                     recursion=cfg.get("recursion", "bidirectional"),
                     shadow_r0=cfg.get("shadow_r0", 1.0 / 9.0),
                     zfreq_gain=cfg.get("zfreq_gain", 0.0))
    tr = SSMTrainer(m, conf, device=dev, find_net=fn)

    # 找代表片所在序列
    meta = {}
    for f in glob.glob(os.path.join(args.data_dir, "meta", "*.json")):
        mm = json.load(open(f)); meta[mm["sample_id"]] = mm
    by_seq = {}
    for sid, mm in meta.items():
        by_seq.setdefault(mm["sequence_id"], []).append(sid)

    picks = [s.strip() for s in args.slices.split(",") if s.strip()]
    panels = []
    for pick in picks:
        seq = meta[pick]["sequence_id"]
        sids = sorted(by_seq[seq], key=lambda x: int(x.rsplit("_", 1)[1]))
        ids = sids
        zi = ids.index(pick)
        ssm, fn2d = run_sequence(m, fn, conf, tr, args.data_dir, ids, dev)
        gt = read_raw(find_split(args.data_dir, pick, "Target"))
        bl = read_raw(find_split(args.data_dir, pick, "Baseline"))
        mk = read_raw(find_split(args.data_dir, pick, "Mask"))
        panels.append((pick, gt, bl, fn2d[zi], ssm[zi], mk))
        print("done", pick, flush=True)

    # 画图
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "font.size": 10})
    N = len(panels)
    fig, axes = plt.subplots(2 * N, 4, figsize=(15, 4.2 * N))
    if N == 1:
        axes = axes[np.newaxis, :]
    vmin, vmax = -200, 600
    for r, (pick, gt, bl, fn2d, ssm, mk) in enumerate(panels):
        tm = tissue_mask(mk[np.newaxis], gt[np.newaxis], r=8)[0]
        imgs = [("GT", gt, None), ("Baseline", bl, None),
                ("FIND-Net", fn2d, None), ("+SSM", ssm, None)]
        for c, (name, img, _) in enumerate(imgs):
            ax = axes[2 * r, c]
            ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
            if c == 0:
                ax.set_ylabel(pick, fontsize=11)
            ax.set_title(name, fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
            ax2 = axes[2 * r + 1, c]
            if c == 0:
                ax2.axis("off")
                ax2.text(0.5, 0.5, "|· − GT|", ha="center", va="center",
                         transform=ax2.transAxes, fontsize=12)
            else:
                e = np.abs(img - gt)
                im = ax2.imshow(np.where(tm, e, np.nan), cmap="inferno", vmin=0, vmax=400)
                mae = float(e[tm].mean())
                ax2.set_title("MAE %.0f HU" % mae, fontsize=10)
                ax2.set_xticks([]); ax2.set_yticks([])
    fig.suptitle("Metal artifact reduction: from Baseline to FIND-Net to +SSM",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[save]", args.out)


if __name__ == "__main__":
    main()
