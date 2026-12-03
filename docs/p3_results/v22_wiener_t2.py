"""v22_wiener_t2.py — P3-3：多片线性回归（Wiener 的离散近似）钉「可实现上限」。

目的：区分「线性方法在 z 通道的上限」与「我们的递归实际到达」。

三组输入（都作用在 GT_z 的高通上）：
  lin1  : 只用 Baseline_{z-1}（= 直接抄邻居观测，即 T2 的线性实现）
  lin3  : Baseline_{z-1}, Baseline_{z-2}, Baseline_{z-3}（多片观测）
  lin3g : GT_{z-1}, GT_{z-2}, GT_{z-3}（多片真值，T1 的线性实现 = 线性方法的天花板）

做法：对每个体素位置，用最小二乘把 GT_z 回归到输入片上；评估预测 vs GT_z 的带限相关。
纯 numpy，CPU。逐片减均值口径。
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
SIGMAS = (1.0, 4.0, 16.0)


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


def linear_predict_corr(gt, bl, sel, sigma, offsets, use_gt):
    """用 offsets 片的（GT 或 Baseline）高通，线性回归预测 GT_z 的高通，算相关。"""
    Z = gt.shape[0]
    # 高通体
    hp_gt = np.stack([gt[z] - gaussian_filter(gt[z], sigma) for z in range(Z)])
    src = gt if use_gt else bl
    hp_src = np.stack([src[z] - gaussian_filter(src[z], sigma) for z in range(Z)])

    corrs = []
    for z in range(max(offsets), Z - max(offsets)):
        s = sel[z]
        if s.sum() < 100:
            continue
        y = hp_gt[z][s].astype(np.float64)
        X = np.column_stack([hp_src[z - o][s].astype(np.float64) for o in offsets])
        # 减均值
        y = y - y.mean()
        X = X - X.mean(axis=0)
        # 最小二乘
        try:
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            pred = X @ coef
        except np.linalg.LinAlgError:
            continue
        den = np.sqrt((pred * pred).sum() * (y * y).sum())
        if den > 0:
            corrs.append(float((pred * y).sum() / den))
    return float(np.mean(corrs)) if corrs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/PRISM/training_data_astra")
    ap.add_argument("--patient", default="patients_head2")
    ap.add_argument("--max-seq", type=int, default=6)
    ap.add_argument("--outdir", default="/root/autodl-tmp/PRISM/v2.2/wiener_t2")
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

    CONFIGS = [("lin1_obs", (1,), False), ("lin3_obs", (1, 2, 3), False),
               ("lin3_gt", (1, 2, 3), True)]
    REG = ("near", "streak", "far")
    AGG = {r: {c: {s: [] for s in SIGMAS} for c, _, _ in CONFIGS} for r in REG}

    for spec in specs:
        Z = len(spec)
        gt = np.stack([read_raw(find_split(args.data_dir, s, "Target")) for s in spec])
        mk = np.stack([read_raw(find_split(args.data_dir, s, "Mask")) for s in spec])
        li = np.stack([read_raw(find_split(args.data_dir, s, "LI")) for s in spec])
        bl = np.stack([read_raw(find_split(args.data_dir, s, "Baseline")) for s in spec])
        tm = tissue_mask(mk, gt, r=8)
        regions = build_regions(mk, li, tm)
        for rn, sel in regions.items():
            if sel.sum() < 2000:
                continue
            for cname, offsets, use_gt in CONFIGS:
                for s in SIGMAS:
                    AGG[rn][cname][s].append(linear_predict_corr(gt, bl, sel, s, offsets, use_gt))
        print("  seq %s Z=%d done" % (spec[0], Z), flush=True)

    nm = lambda v: float(np.nanmean(v)) if len(v) else float("nan")
    print("\n=== 线性方法在 z 通道的预测相关（vs GT_z 高通）===")
    print("%-8s %-10s %s" % ("region", "方法", " ".join("%7s" % ("s=%d" % int(s)) for s in SIGMAS)))
    rows = []
    for r in REG:
        for cname, _, _ in CONFIGS:
            vals = [nm(AGG[r][cname][s]) for s in SIGMAS]
            print("%-8s %-10s %s" % (r, cname, " ".join("%7.3f" % v for v in vals)))
            rows.append((r, cname, vals))
        print()

    import csv
    outp = os.path.join(args.outdir, "wiener_t2.csv")
    with open(outp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["region", "method"] + ["sigma%d" % int(s) for s in SIGMAS])
        for r, cname, vals in rows:
            w.writerow([r, cname] + ["%.4f" % v for v in vals])
    print("[save]", outp)


if __name__ == "__main__":
    main()
