"""viz_visual_set.py — 视觉效果集锚定：跑 baseline，逐片输出 GT / Baseline / 输出 / 误差。

用途（管理范式 §7）：开工后先跑当下 baseline，逐片出图（不拼大图），由人选定锚定病人。
输出：<outdir>/<sample_id>.png，每张 4 面板（GT / Baseline / Output / |Output-GT|）。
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
        os.path.join(data_dir, "train", "Target"), os.path.join(data_dir, "train", "Baseline"),
        os.path.join(data_dir, "train", "LI"), os.path.join(data_dir, "train", "Mask"),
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
        out = tr._final_output(res, dirty, masks, li_l)
    m.train(); fn.train()
    return out[0, 0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/PRISM/training_data_astra")
    ap.add_argument("--ckpt", default="/root/autodl-tmp/PRISM/training_data_astra/ssm_stage2_v22.pt")
    ap.add_argument("--sids", default=None, help="逗号分隔样本 ID（整条序列）")
    ap.add_argument("--start", type=int, default=None, help="样本序号起点（含）")
    ap.add_argument("--end", type=int, default=None, help="样本序号终点（含）")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n", type=int, default=16, help="输出切片数")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device
    os.makedirs(args.outdir, exist_ok=True)

    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    cfg = ck["config"]
    m = MNetwork(nb=cfg.get("nb", 1), channels=cfg.get("channels", 32),
                 use_velocity=cfg.get("use_velocity", True),
                 shadow_r0=cfg.get("shadow_r0", 1.0 / 9.0),
                 use_z_curvature=cfg.get("use_z_curvature", False)).to(dev)
    fn = FINDNet(FINDNetArgs()).to(dev)
    m.load_state_dict(ck["model"]); fn.load_state_dict(ck["find_net"])
    conf = SSMConfig(nb=cfg.get("nb", 1), channels=cfg.get("channels", 32),
                     d_ref=cfg["d_ref"], gain_mode=cfg.get("gain_mode", "kalman"),
                     findnet_lict_source=cfg.get("findnet_lict_source", "mu"),
                     backfill_r=cfg.get("backfill_r", 8),
                     recursion=cfg.get("recursion", "bidirectional"),
                     shadow_r0=cfg.get("shadow_r0", 1.0 / 9.0),
                     zfreq_gain=cfg.get("zfreq_gain", 0.0))
    tr = SSMTrainer(m, conf, device=dev, find_net=fn)

    if args.sids:
        sids = [s.strip() for s in args.sids.split(",") if s.strip()]
    else:
        sids = [f"sample_{i:06d}" for i in range(args.start, args.end + 1)]
    Z = len(sids)
    gt_all = np.stack([read_raw(find_split(args.data_dir, s, "Target")) for s in sids])
    bl_all = np.stack([read_raw(find_split(args.data_dir, s, "Baseline")) for s in sids])
    mk_all = np.stack([read_raw(find_split(args.data_dir, s, "Mask")) for s in sids])

    out = run_sequence(m, fn, conf, tr, args.data_dir, sids, dev)
    out = out[:Z]

    # 落盘数组（便于以后换切片重选，不重跑模型）
    np.save(os.path.join(args.outdir, "gt.npy"), gt_all)
    np.save(os.path.join(args.outdir, "baseline.npy"), bl_all)
    np.save(os.path.join(args.outdir, "mask.npy"), mk_all)
    np.save(os.path.join(args.outdir, "out.npy"), out)

    # 完整病人切片集合：输出全部切片（含植入与非植入，模拟术后完整扫描报告）
    sel = np.arange(Z)

    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "font.size": 10})
    vmin, vmax = -200, 600
    for zi in sel:
        gt, bl, mk = gt_all[zi], bl_all[zi], mk_all[zi]
        o = out[zi]
        err = np.abs(o - gt)
        panels = [("GT", gt, "gray", vmin, vmax),
                  ("Baseline", bl, "gray", vmin, vmax),
                  ("Output", o, "gray", vmin, vmax),
                  ("|Output-GT|", err, "inferno", 0, 400)]
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        for ax, (t, img, cm, lo, hi) in zip(axes, panels):
            im = ax.imshow(img, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_title(t, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        fig.suptitle(f"{sids[zi]}  (z={zi}/{Z})", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(os.path.join(args.outdir, f"{sids[zi]}.png"), dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"[save] {sids[zi]}", flush=True)
    print(f"[done] {len(sel)} 张 -> {args.outdir}")


if __name__ == "__main__":
    main()
