"""v22_internals.py — P3-1：读内部量 K / Δ / p / μ 的分布（近环 vs 外部）。

目的：回答"递归在近环是没信先验，还是信了但先验没用"。

  K（增益）：K→1 信先验，K→0 信观测。若 near 的 K≈0，说明递归根本没信先验（还在信被毁的观测）。
  Δ（极点）：μ_z=(1-Δ)μ_{z-1}+Δμ_cand。Δ 小→携带项主导（衰减快）。
  p（精度）：后验精度，p 大→确定。
  μ（先验）：融合后验均值。

读 forward_backward 的 RecursionResult：res.fused[i].mu / .p_post，res.fwd_gains[i]（K），res.fwd_delta[i]（Δ）。
"""
import argparse, glob, json, os, sys
import numpy as np
import torch
from scipy.ndimage import maximum_filter

_FR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _FR)
from prism.data.dataset import make_theta_sequence_loader
from prism.models.m_network import MNetwork
from prism.models.find_net import FINDNet, FINDNetArgs
from prism.recursion.algorithm1 import forward_backward
from prism.training.trainer import SSMTrainer
from prism.utils.config import SSMConfig
from prism.eval.domain import tissue_mask

MASK_EPS = 1e-3
NEAR_IN, NEAR_OUT = 8, 30
STREAK_PCT = 90.0


def read_raw(p):
    return np.fromfile(p, np.float32).reshape(512, 512)


def find_split(d, sid, sub):
    for sp in ("train", "val"):
        p = os.path.join(d, sp, sub, sid + ".raw")
        if os.path.exists(p):
            return p
    return None


def _dil(b, r):
    return maximum_filter(b, size=(2 * r + 1, 2 * r + 1), mode="constant", cval=False)


def build_regions(mk, li, tm):
    near = np.zeros_like(tm)
    for z in range(mk.shape[0]):
        core = mk[z] > MASK_EPS
        near[z] = (_dil(core, NEAR_OUT) & (~_dil(core, NEAR_IN))) & tm[z]
    a = np.abs(li)
    thr = np.percentile(a[tm], STREAK_PCT) if tm.any() else np.inf
    streak = (a > thr) & tm & (~near)
    far = tm & (~near) & (~streak)
    return {"near": near, "streak": streak, "far": far}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/PRISM/training_data_astra")
    ap.add_argument("--ckpt", default="/root/autodl-tmp/PRISM/training_data_astra/ssm_stage2_v22.pt")
    ap.add_argument("--patient", default="patients_head2")
    ap.add_argument("--max-seq", type=int, default=6)
    ap.add_argument("--outdir", default="/root/autodl-tmp/PRISM/v2.2/internals")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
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

    meta = {}
    for f in glob.glob(os.path.join(args.data_dir, "meta", "*.json")):
        mm = json.load(open(f))
        meta[mm["sample_id"]] = mm
    by = {}
    for sid, mm in meta.items():
        if mm.get("patient_id") == args.patient:
            by.setdefault(mm["sequence_id"], []).append(sid)
    specs = [sorted(v, key=lambda x: int(x.rsplit("_", 1)[1])) for v in by.values()]
    specs = [s for s in specs if len(s) >= 20]
    specs.sort(key=lambda s: -len(s))
    specs = specs[:args.max_seq]
    print("[data] %d 条 held-out 长序列" % len(specs), flush=True)

    REG = ("near", "streak", "far")
    # 每区每量收集所有体素值
    ACC = {r: {"K": [], "delta": [], "p": [], "mu": []} for r in REG}

    for spec in specs:
        Z = len(spec)
        gt = np.stack([read_raw(find_split(args.data_dir, s, "Target")) for s in spec])
        mk = np.stack([read_raw(find_split(args.data_dir, s, "Mask")) for s in spec])
        li = np.stack([read_raw(find_split(args.data_dir, s, "LI")) for s in spec])

        loader = make_theta_sequence_loader(
            os.path.join(args.data_dir, "train", "Target"),
            os.path.join(args.data_dir, "train", "Baseline"),
            os.path.join(args.data_dir, "train", "LI"),
            os.path.join(args.data_dir, "train", "Mask"),
            os.path.join(args.data_dir, "train", "Phys"))
        sm = loader(spec)
        th = [{k: v.unsqueeze(0).to(dev) for k, v in t.items()} for t in sm["thetas"]]
        mm_ = sm["metal_mask"].unsqueeze(0).permute(0, 2, 1, 3, 4).to(dev)
        xh = sm["x_hat"].unsqueeze(0).to(dev)
        liv = sm["li"].unsqueeze(0).to(dev)
        dv = xh.permute(0, 2, 1, 3, 4)
        lv = liv.permute(0, 2, 1, 3, 4)
        dirty = [dv[:, :, z] for z in range(Z)]
        li_l = [lv[:, :, z] for z in range(Z)]
        masks = [mm_[:, :, z] for z in range(Z)]
        obs = tr._observer(dirty, masks, li_l)
        m.eval()
        fn.eval()
        with torch.no_grad():
            res = forward_backward(m, th, conf.d_ref, recursion=conf.recursion,
                                   observer=obs, gain_mode=conf.gain_mode)
        m.train()
        fn.train()

        tm = tissue_mask(mk, gt, r=8)
        regions = build_regions(mk, li, tm)

        # 提取内部量（融合后验 + 前向趟）
        mu_all = tr._stack([st.mu for st in res.fused])[0, 0].cpu().numpy()
        p_all = tr._stack([st.p_post for st in res.fused])[0, 0].cpu().numpy()
        K_all = tr._stack(res.fwd_gains)[0, 0].cpu().numpy()
        delta_all = tr._stack(res.fwd_delta)[0, 0].cpu().numpy()

        for rn, sel in regions.items():
            if sel.sum() < 2000:
                continue
            ACC[rn]["K"].append(K_all[sel])
            ACC[rn]["delta"].append(delta_all[sel])
            ACC[rn]["p"].append(p_all[sel])
            ACC[rn]["mu"].append(mu_all[sel])
        print("  seq %s Z=%d done" % (spec[0], Z), flush=True)

    print("\n=== 内部量分布（近环 vs 外部，均值 / 中位 / p10 / p90）===")
    print("%-8s %-7s %10s %10s %10s %10s" % ("region", "量", "mean", "p50", "p10", "p90"))
    for r in REG:
        for q in ("K", "delta", "p", "mu"):
            v = np.concatenate(ACC[r][q]) if ACC[r][q] else np.array([])
            if len(v) == 0:
                continue
            print("%-8s %-7s %10.4f %10.4f %10.4f %10.4f" %
                  (r, q, v.mean(), np.median(v), np.percentile(v, 10), np.percentile(v, 90)))
        print()

    import csv
    outp = os.path.join(args.outdir, "internals.csv")
    with open(outp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["region", "quantity", "mean", "p50", "p10", "p90"])
        for r in REG:
            for q in ("K", "delta", "p", "mu"):
                v = np.concatenate(ACC[r][q]) if ACC[r][q] else np.array([])
                if len(v) == 0:
                    continue
                w.writerow([r, q, "%.4f" % v.mean(), "%.4f" % np.median(v),
                            "%.4f" % np.percentile(v, 10), "%.4f" % np.percentile(v, 90)])
    print("[save]", outp)


if __name__ == "__main__":
    main()
