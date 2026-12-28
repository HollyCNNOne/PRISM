"""v3_stage0_multiscale.py — 阶段 0-2 多尺度带限相关（σ=1/2/4/8/16）四臂对比。

量化 edge vs hpass 的「大范围组织保真（低频 σ=8/16）vs 细节分布（高频 σ=1）」区分，
把视觉判断变成硬数字。四臂：edge / midlow / hpass / V2 基线，near 区域。

用法：
    python v3_stage0_multiscale.py --data-dir <training_data_astra> --patient patients_head2 \
        --outdir <dir>
"""
import argparse, glob, json, os, sys
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, maximum_filter

_FR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _FR)

from prism.data.dataset import make_theta_sequence_loader
from prism.models.m_network import MNetwork
from prism.models.find_net import FINDNet, FINDNetArgs
from prism.models.oracle_prior import oracle_prior_np
from prism.recursion.algorithm1 import forward_backward
from prism.training.trainer import SSMTrainer
from prism.utils.config import SSMConfig
from prism.eval.domain import tissue_mask

MASK_EPS = 1e-3
NEAR_IN, NEAR_OUT = 8, 30
STREAK_PCT = 90.0
SIGMAS = (1.0, 2.0, 4.0, 8.0, 16.0)


def read_raw(p):
    return np.fromfile(p, np.float32).reshape(512, 512)


def find_split(d, sid, sub):
    for sp in ("train", "val"):
        p = os.path.join(d, sp, sub, sid + ".raw")
        if os.path.exists(p):
            return p
    return None


def dilate2d(binm, r):
    return binm if r <= 0 else maximum_filter(binm, size=(2 * r + 1, 2 * r + 1), mode="constant", cval=False)


def build_regions(mk, li, tm):
    near = np.zeros_like(tm)
    for z in range(mk.shape[0]):
        core = mk[z] > MASK_EPS
        ring = dilate2d(core, NEAR_OUT) & (~dilate2d(core, NEAR_IN))
        near[z] = ring & tm[z]
    a = np.abs(li)
    thr = np.percentile(a[tm], STREAK_PCT) if tm.any() else np.inf
    streak = (a > thr) & tm & (~near)
    far = tm & (~near) & (~streak)
    return {"near": near, "streak": streak, "far": far}


def corr_sel(a, b, sel):
    x = a[sel].astype(np.float64); y = b[sel].astype(np.float64)
    if x.size < 50:
        return np.nan
    x -= x.mean(); y -= y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else np.nan


def band_corr(out, gt, sel, sigma):
    vals = []
    for z in range(out.shape[0]):
        if sel[z].sum() < 50:
            continue
        ho = out[z] - gaussian_filter(out[z], sigma)
        hg = gt[z] - gaussian_filter(gt[z], sigma)
        c = corr_sel(ho, hg, sel[z])
        if not np.isnan(c):
            vals.append(c)
    return float(np.mean(vals)) if vals else np.nan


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


def run_pipeline(m_net, find_net, config, trainer, data_dir, sids, dev, gt=None):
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
    if config.prior_mode != "none" and gt is not None:
        p = oracle_prior_np(gt, config.prior_mode)
        pt = torch.from_numpy(p).to(dev)
        priors = [pt[z].unsqueeze(0).unsqueeze(0) for z in range(Z)]
    obs = trainer._observer(dirty, masks, li_l, priors)
    m_net.eval(); find_net.eval()
    with torch.no_grad():
        res = forward_backward(m_net, th, config.d_ref, recursion=config.recursion,
                               observer=obs, gain_mode=config.gain_mode)
        out = trainer._final_output(res, dirty, masks, li_l, priors)
    m_net.train(); find_net.train()
    return out[0, 0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/PRISM/training_data_astra")
    ap.add_argument("--patient", default="patients_head2")
    ap.add_argument("--max-seq", type=int, default=6)
    ap.add_argument("--outdir", default="/root/autodl-tmp/PRISM/v3_stage0/multiscale")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    dev = args.device

    D = args.data_dir
    ARMS = [
        ("V2", f"{D}/ssm_stage2_v22.pt", "none"),
        ("edge", f"{D}/ssm_stage0_oracle_edge.pt", "edge"),
        ("midlow", f"{D}/ssm_stage0_oracle_midlow.pt", "midlow"),
        ("hpass", f"{D}/ssm_stage0_oracle_hpass.pt", "hpass"),
    ]
    built = [(nm, pm_, *build(ck, pm_, dev)) for nm, ck, pm_ in ARMS]
    NAMES = [nm for nm, *_ in built]

    meta = {json.load(open(f))["sample_id"]: json.load(open(f))
            for f in glob.glob(os.path.join(args.data_dir, "meta", "*.json"))}
    by_seq = {}
    for sid, m in meta.items():
        if m.get("patient_id") == args.patient:
            by_seq.setdefault(m["sequence_id"], []).append(sid)
    specs = [sorted(v, key=lambda x: int(x.rsplit("_", 1)[1])) for v in by_seq.values()]
    specs = [s for s in specs if len(s) >= 20]
    specs.sort(key=lambda s: -len(s))
    specs = specs[:args.max_seq]
    print(f"[data] {len(specs)} held-out long sequences (patient={args.patient})", flush=True)

    BAND = {nm: {s: [] for s in SIGMAS} for nm in NAMES}
    for spec in specs:
        Z = len(spec)
        gt = np.stack([read_raw(find_split(args.data_dir, s, "Target")) for s in spec])
        mk = np.stack([read_raw(find_split(args.data_dir, s, "Mask")) for s in spec])
        li = np.stack([read_raw(find_split(args.data_dir, s, "LI")) for s in spec])
        tm = tissue_mask(mk, gt, r=8)
        near = build_regions(mk, li, tm)["near"]
        if near.sum() < 2000:
            continue
        for nm, pm_, m_, fn_, c_, t_ in built:
            vol = run_pipeline(m_, fn_, c_, t_, args.data_dir, spec, dev, gt=gt)
            for s in SIGMAS:
                BAND[nm][s].append(band_corr(vol, gt, near, s))
        print(f"  seq {spec[0]} Z={Z} done", flush=True)

    nm_ = lambda x: float(np.nanmean(x)) if len(x) else float("nan")
    print("\n=== near band_corr, multi-scale (σ=1,2,4,8,16) ===")
    print(f"{'arm':8s} " + " ".join(f"{'σ='+str(int(s)):>8s}" for s in SIGMAS))
    rows = []
    for nm in NAMES:
        vals = [nm_(BAND[nm][s]) for s in SIGMAS]
        print(f"{nm:8s} " + " ".join(f"{v:8.4f}" for v in vals))
        rows.append(dict(arm=nm, **{f"sigma{int(s)}": v for s, v in zip(SIGMAS, vals)}))
    json.dump(rows, open(os.path.join(args.outdir, "multiscale.json"), "w"), indent=2)
    print(f"\n[save] {os.path.join(args.outdir, 'multiscale.json')}")


if __name__ == "__main__":
    main()
