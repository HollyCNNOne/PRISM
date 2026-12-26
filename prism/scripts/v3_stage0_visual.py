"""v3_stage0_visual.py —— 阶段 0 锚定集效果对比（V2 基线 vs oracle 先验）。

在锚定病人（large seq14，sample_002618–002834，完整 217 片）上跑两个模型，逐片出
4 面板（GT / Baseline / V2 输出 / oracle 先验输出），并落盘 out_v2.npy / out_oracle.npy，
供人判定「oracle 结构先验是否在近环恢复了缺失结构」。

用法：
    python v3_stage0_visual.py --ckpt <oracle.pt> --ref-ckpt ssm_stage2_v22.pt \
        --start 2618 --end 2834 --outdir <dir>
"""
import argparse, json, os, sys
import numpy as np
import torch

_FR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _FR)

from prism.data.dataset import make_theta_sequence_loader
from prism.models.m_network import MNetwork
from prism.models.find_net import FINDNet, FINDNetArgs
from prism.models.oracle_prior import oracle_prior_np
from prism.recursion.algorithm1 import forward_backward
from prism.training.trainer import SSMTrainer
from prism.utils.config import SSMConfig

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_raw(p):
    return np.fromfile(p, np.float32).reshape(512, 512)


def find_split(d, sid, sub):
    for sp in ("train", "val"):
        p = os.path.join(d, sp, sub, sid + ".raw")
        if os.path.exists(p):
            return p
    return None


def build(ckpt, prior_mode, dev):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    cfg = ck["config"]
    m = MNetwork(nb=cfg.get("nb", 1), channels=cfg.get("channels", 32),
                 use_velocity=cfg.get("use_velocity", True),
                 shadow_r0=cfg.get("shadow_r0", 1.0 / 9.0),
                 use_z_curvature=cfg.get("use_z_curvature", False)).to(dev)
    fn = FINDNet(FINDNetArgs(use_prior=(prior_mode != "none"))).to(dev)
    m.load_state_dict(ck["model"])
    fn.load_state_dict(ck["find_net"], strict=False)
    c = SSMConfig(nb=cfg.get("nb", 1), channels=cfg.get("channels", 32),
                  d_ref=cfg["d_ref"], gain_mode=cfg.get("gain_mode", "kalman"),
                  findnet_lict_source=cfg.get("findnet_lict_source", "mu"),
                  backfill_r=cfg.get("backfill_r", 8),
                  recursion=cfg.get("recursion", "bidirectional"),
                  shadow_r0=cfg.get("shadow_r0", 1.0 / 9.0),
                  zfreq_gain=cfg.get("zfreq_gain", 0.0),
                  prior_mode=prior_mode)
    return m, fn, c, SSMTrainer(m, c, device=dev, find_net=fn)


def run_sequence(m, fn, conf, tr, data_dir, sids, dev, gt=None):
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
    dv = xh.permute(0, 2, 1, 3, 4); lv = li.permute(0, 2, 1, 3, 4)
    dirty = [dv[:, :, z] for z in range(Z)]
    li_l = [lv[:, :, z] for z in range(Z)]
    masks = [mm[:, :, z] for z in range(Z)]
    priors = None
    if conf.prior_mode != "none" and gt is not None:
        p = oracle_prior_np(gt, conf.prior_mode)
        pt = torch.from_numpy(p).to(dev)
        priors = [pt[z].unsqueeze(0).unsqueeze(0) for z in range(Z)]
    obs = tr._observer(dirty, masks, li_l, priors)
    m.eval(); fn.eval()
    with torch.no_grad():
        res = forward_backward(m, th, conf.d_ref, recursion=conf.recursion,
                               observer=obs, gain_mode=conf.gain_mode)
        out = tr._final_output(res, dirty, masks, li_l, priors)
    m.train(); fn.train()
    return out[0, 0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/PRISM/training_data_astra")
    ap.add_argument("--ckpt", required=True, help="oracle 先验微调模型")
    ap.add_argument("--ref-ckpt", default=None, help="V2 基线（对照）")
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device
    os.makedirs(args.outdir, exist_ok=True)

    sids = [f"sample_{i:06d}" for i in range(args.start, args.end + 1)]
    Z = len(sids)
    gt_all = np.stack([read_raw(find_split(args.data_dir, s, "Target")) for s in sids])
    bl_all = np.stack([read_raw(find_split(args.data_dir, s, "Baseline")) for s in sids])
    mk_all = np.stack([read_raw(find_split(args.data_dir, s, "Mask")) for s in sids])

    ck0 = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    pm = ck0["config"].get("prior_mode", "edge")
    print(f"[model] oracle prior_mode={pm}", flush=True)
    m_o, fn_o, c_o, tr_o = build(args.ckpt, pm, dev)
    out_oracle = run_sequence(m_o, fn_o, c_o, tr_o, args.data_dir, sids, dev, gt=gt_all)

    out_v2 = None
    if args.ref_ckpt:
        m_v, fn_v, c_v, tr_v = build(args.ref_ckpt, "none", dev)
        out_v2 = run_sequence(m_v, fn_v, c_v, tr_v, args.data_dir, sids, dev)

    np.save(os.path.join(args.outdir, "gt.npy"), gt_all)
    np.save(os.path.join(args.outdir, "baseline.npy"), bl_all)
    np.save(os.path.join(args.outdir, "mask.npy"), mk_all)
    np.save(os.path.join(args.outdir, "out_oracle.npy"), out_oracle)
    if out_v2 is not None:
        np.save(os.path.join(args.outdir, "out_v2.npy"), out_v2)

    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "font.size": 10})
    vmin, vmax = -200, 600
    for zi in range(Z):
        gt, bl = gt_all[zi], bl_all[zi]
        o = out_oracle[zi]
        panels = [("GT", gt, "gray"), ("Baseline", bl, "gray")]
        if out_v2 is not None:
            panels.append(("V2", out_v2[zi], "gray"))
        panels.append(("Oracle", o, "gray"))
        fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
        for ax, (t, img, cm) in zip(axes, panels):
            im = ax.imshow(img, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_title(t, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        fig.suptitle(f"{sids[zi]}  (z={zi}/{Z})", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(os.path.join(args.outdir, f"{sids[zi]}.png"), dpi=110, bbox_inches="tight")
        plt.close(fig)
        if zi % 20 == 0:
            print(f"[save] {sids[zi]} ({zi+1}/{Z})", flush=True)
    print(f"[done] {Z} 张 -> {args.outdir}")


if __name__ == "__main__":
    main()
