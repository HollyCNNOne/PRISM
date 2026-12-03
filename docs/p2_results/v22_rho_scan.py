"""v22_rho_scan.py — P2 函数关系探测：ρ_z(Δz) 间距扫描 + ρ_z(σ) 尺度细扫。

目的（对应 Mech 三点上限之②"函数上限"）：
  ρ_z(Δz)：固定 σ，扫切片间距 Δz = 1..8 —— 回答"扫薄层能否移动上限"（采集侧的解）
  ρ_z(σ)：固定 Δz=1，扫 σ = 1..16 —— 回答"粗结构可解、细结构不可解"的分界

纯 GT 数据（不跑管线，CPU）。口径 = 逐片相关平均（与 band_corr 一致）。
"""
import argparse, glob, json, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

_FR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _FR)
from prism.eval.domain import tissue_mask

MASK_EPS = 1e-3
NEAR_IN, NEAR_OUT = 8, 30
STREAK_PCT = 90.0
DZ_LIST = (1, 2, 3, 4, 5, 6, 8)
SIGMA_LIST = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)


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


def band_corr_offset_hp(hp, sel, dz):
    """corr(HP_σ(GT_z), HP_σ(GT_{z−dz}))，输入已算好的高通体 hp[σ][z]，逐片相关平均。"""
    vals = []
    Z = hp.shape[0]
    for z in range(dz, Z):
        s = sel[z]
        if s.sum() < 50:
            continue
        a = hp[z][s].astype(np.float64)
        b = hp[z - dz][s].astype(np.float64)
        a -= a.mean()
        b -= b.mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        if den > 0:
            vals.append(float((a * b).sum() / den))
    return float(np.mean(vals)) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/PRISM/training_data_astra")
    ap.add_argument("--patient", default="patients_head2")
    ap.add_argument("--max-seq", type=int, default=6)
    ap.add_argument("--outdir", default="/root/autodl-tmp/PRISM/v2.2/rho_scan")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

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
    # AGG[region][sigma][dz] = list of per-seq values
    AGG = {r: {s: {dz: [] for dz in DZ_LIST} for s in SIGMA_LIST} for r in REG}

    for spec in specs:
        Z = len(spec)
        gt = np.stack([read_raw(find_split(args.data_dir, s, "Target")) for s in spec])
        mk = np.stack([read_raw(find_split(args.data_dir, s, "Mask")) for s in spec])
        li = np.stack([read_raw(find_split(args.data_dir, s, "LI")) for s in spec])
        tm = tissue_mask(mk, gt, r=8)
        regions = build_regions(mk, li, tm)
        # 预计算每个 σ 的高通体（gaussian_filter 只做 SIGMA_LIST 次，不随 dz 重复）
        hp_cache = {}
        for s in SIGMA_LIST:
            hp_cache[s] = np.stack([gt[z] - gaussian_filter(gt[z], s) for z in range(Z)])
        for rn, sel in regions.items():
            if sel.sum() < 2000:
                continue
            for s in SIGMA_LIST:
                hp = hp_cache[s]
                for dz in DZ_LIST:
                    AGG[rn][s][dz].append(band_corr_offset_hp(hp, sel, dz))
        print("  seq %s Z=%d done" % (spec[0], Z), flush=True)

    nm = lambda v: float(np.nanmean(v)) if len(v) else float("nan")

    # ---- ρ_z(σ)，Δz=1 ----
    print("\n=== ρ_z(σ) 曲线（Δz=1）===")
    print("%-8s %s" % ("region", " ".join("%7s" % ("s=%d" % int(s)) for s in SIGMA_LIST)))
    for r in REG:
        vals = [nm(AGG[r][s][1]) for s in SIGMA_LIST]
        print("%-8s %s" % (r, " ".join("%7.3f" % v for v in vals)))

    # ---- ρ_z(Δz)，σ=1 ----
    print("\n=== ρ_z(Δz) 曲线（σ=1）===")
    print("%-8s %s" % ("region", " ".join("%7s" % ("dz=%d" % dz) for dz in DZ_LIST)))
    for r in REG:
        vals = [nm(AGG[r][1.0][dz]) for dz in DZ_LIST]
        print("%-8s %s" % (r, " ".join("%7.3f" % v for v in vals)))

    import csv
    outp = os.path.join(args.outdir, "rho_scan.csv")
    with open(outp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["region", "axis", "value", "rho"])
        for r in REG:
            for s in SIGMA_LIST:
                w.writerow([r, "sigma", int(s), "%.4f" % nm(AGG[r][s][1])])
            for dz in DZ_LIST:
                w.writerow([r, "dz", dz, "%.4f" % nm(AGG[r][1.0][dz])])
    print("[save]", outp)


if __name__ == "__main__":
    main()
