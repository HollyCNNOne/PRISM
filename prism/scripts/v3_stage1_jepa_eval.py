"""v3_stage1_jepa_eval.py — JEPA 阶段 1 评估：学到的先验 vs oracle edge vs V2。

JEPA 的 ŝ 从 μ_pred 现算（EdgePredictor），不需要 GT；oracle edge 从 GT 派生（天花板）。
对比三者在 near 区的多尺度 band_corr（σ=1/2/4/8/16）+ edge/HF。

用法：
    python v3_stage1_jepa_eval.py --data-dir <training_data_astra> \
        --ckpt <ssm_stage1_jepa.pt> --jepa-ckpt <edge_predictor.pt> \
        --edge-ckpt <ssm_stage0_oracle_edge.pt> --ref-ckpt <ssm_stage2_v22.pt> --outdir <dir>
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
EDGE_PCT = 90.0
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


def edge_metrics(out, gt, sel):
    mag_r, cos_v = [], []
    for z in range(out.shape[0]):
        s = sel[z]
        if s.sum() < 50:
            continue
        gy_g, gx_g = np.gradient(gt[z]); gy_o, gx_o = np.gradient(out[z])
        mg = np.hypot(gx_g, gy_g); mo = np.hypot(gx_o, gy_o)
        thr = np.percentile(mg[s], EDGE_PCT)
        e = s & (mg > thr)
        if e.sum() < 50:
            continue
        mag_r.append(float(mo[e].mean() / max(mg[e].mean(), 1e-9)))
        num = (gx_o[e] * gx_g[e] + gy_o[e] * gy_g[e]).sum()
        den = np.sqrt((gx_o[e] ** 2 + gy_o[e] ** 2).sum() * (gx_g[e] ** 2 + gy_g[e] ** 2).sum())
        cos_v.append(float(num / den) if den > 0 else np.nan)
    return (float(np.nanmean(mag_r)) if mag_r else np.nan,
            float(np.nanmean(cos_v)) if cos_v else np.nan)


def hf_energy(out, gt, sel, sigma=1.0):
    vo, vg = [], []
    for z in range(out.shape[0]):
        s = sel[z]
        if s.sum() < 50:
            continue
        ho = out[z] - gaussian_filter(out[z], sigma)
        hg = gt[z] - gaussian_filter(gt[z], sigma)
        vo.append(float((ho[s] ** 2).mean())); vg.append(float((hg[s] ** 2).mean()))
    o = float(np.mean(vo)) if vo else np.nan
    g = float(np.mean(vg)) if vg else np.nan
    return o, g, (o / g if g > 0 else np.nan)


def build(ckpt, prior_mode, dev, jepa_ckpt=None):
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
    tr = SSMTrainer(m, c, device=dev, find_net=fn)
    if prior_mode == "jepa" and jepa_ckpt is not None:
        jk = torch.load(jepa_ckpt, map_location=dev, weights_only=False)
        tr.jepa.load_state_dict(jk["jepa"])
        tr.jepa.eval()
    return m, fn, c, tr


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
    # jepa 的 ŝ 在 observer 里从 μ_pred 现算；oracle 先验从 GT 预计算
    if config.prior_mode not in ("none", "jepa") and gt is not None:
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
    ap.add_argument("--ckpt", required=True, help="JEPA 联合训练 checkpoint")
    ap.add_argument("--jepa-ckpt", required=True, help="预训练 EdgePredictor 权重")
    ap.add_argument("--edge-ckpt", default=None, help="oracle edge 模型（天花板，可选）")
    ap.add_argument("--ref-ckpt", default=None, help="V2 基线")
    ap.add_argument("--patient", default="patients_head2")
    ap.add_argument("--max-seq", type=int, default=6)
    ap.add_argument("--outdir", default="/root/autodl-tmp/PRISM/v3_stage1")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    dev = args.device

    arms = [("jepa", args.ckpt, "jepa", args.jepa_ckpt)]
    if args.edge_ckpt:
        arms.append(("edge", args.edge_ckpt, "edge", None))
    if args.ref_ckpt:
        arms.append(("V2", args.ref_ckpt, "none", None))
    built = [(nm, pm_, *build(ck, pm_, dev, jc)) for nm, ck, pm_, jc in arms]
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
    print(f"[data] {len(specs)} held-out sequences", flush=True)

    BAND = {nm: {s: [] for s in SIGMAS} for nm in NAMES}
    EDGE = {nm: {"mag": [], "cos": []} for nm in NAMES}
    HF = {nm: {"out": [], "gt": []} for nm in NAMES}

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
            mg, cs = edge_metrics(vol, gt, near)
            EDGE[nm]["mag"].append(mg); EDGE[nm]["cos"].append(cs)
            o, g, _ = hf_energy(vol, gt, near, 1.0)
            HF[nm]["out"].append(o); HF[nm]["gt"].append(g)
        print(f"  seq {spec[0]} Z={Z} done", flush=True)

    nm_ = lambda x: float(np.nanmean(x)) if len(x) else float("nan")
    print("\n=== near band_corr multi-scale (σ=1,2,4,8,16) ===")
    print(f"{'arm':6s} " + " ".join(f"{'σ='+str(int(s)):>7s}" for s in SIGMAS) +
          f" {'edge_mag':>9s} {'edge_cos':>9s} {'HF_ratio':>9s}")
    rows = []
    for nm in NAMES:
        vals = [nm_(BAND[nm][s]) for s in SIGMAS]
        em = nm_(EDGE[nm]["mag"]); ec = nm_(EDGE[nm]["cos"])
        ho = nm_(HF[nm]["out"]); hg = nm_(HF[nm]["gt"])
        hr = ho / hg if hg > 0 else float("nan")
        print(f"{nm:6s} " + " ".join(f"{v:7.4f}" for v in vals) +
              f" {em:9.4f} {ec:9.4f} {hr:9.4f}")
        rows.append(dict(arm=nm, **{f"sigma{int(s)}": v for s, v in zip(SIGMAS, vals)},
                         edge_mag=em, edge_cos=ec, hf_ratio=hr))
    json.dump(rows, open(os.path.join(args.outdir, "jepa_eval.json"), "w"), indent=2)
    print(f"\n[save] {os.path.join(args.outdir, 'jepa_eval.json')}")


if __name__ == "__main__":
    main()
