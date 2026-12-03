"""v22_mutual_info.py — P1-2：把 ρ_z 从 Pearson 相关升级到互信息。

目的：区分「线性上限」和「绝对上限」。
  Pearson 相关 ρ 只度量线性关系；互信息 I 度量全部（含非线性）依赖。
  高斯下：I = −0.5·ln(1−ρ²)。
  若实测 I 远大于该高斯基准，说明有非线性结构可挖（绝对上限 > 线性上限）。

做法（纯 GT，不跑管线，CPU）：
  对 near/streak/far 三区、σ=1/4/16 三个尺度：
    取 HP_σ(GT_z) 与 HP_σ(GT_{z-1}) 的成对样本
    用 KSG(k) kNN 互信息估计器估计 I
    与高斯基准 −0.5·ln(1−ρ²) 对比

依赖：scipy（digamma + KDTree）。
"""
import argparse, glob, json, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.special import digamma
from scipy.spatial import cKDTree

_FR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _FR)
from prism.eval.domain import tissue_mask

MASK_EPS = 1e-3
NEAR_IN, NEAR_OUT = 8, 30
STREAK_PCT = 90.0
SIGMAS = (1.0, 4.0, 16.0)
KSG_K = 3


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


def pearson(x, y):
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else 0.0


def ksg_mi(x, y, k=KSG_K):
    """KSG kNN 互信息估计（Kraskov-Stögbauer-Grassberger）。

    x, y: 一维数组（同长度 N）。
    """
    N = x.shape[0]
    if N < 50:
        return float("nan")
    pts = np.column_stack([x, y])
    tree = cKDTree(pts)
    # 每个点到第 k 近邻的距离
    dist, _ = tree.query(pts, k=k + 1)
    eps = dist[:, -1]  # 第 k 近邻距离（含自身，故 k+1）
    # 数 x 方向上距离 < eps 的邻居数（不含自身）
    nx = np.array([(np.abs(x - x[i]) < eps[i]).sum() - 1 for i in range(N)])
    ny = np.array([(np.abs(y - y[i]) < eps[i]).sum() - 1 for i in range(N)])
    mi = digamma(k) - np.mean(digamma(nx + 1) + digamma(ny + 1)) + digamma(N)
    return float(max(mi, 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/PRISM/training_data_astra")
    ap.add_argument("--patient", default="patients_head2")
    ap.add_argument("--max-seq", type=int, default=6)
    ap.add_argument("--subsample", type=int, default=20000,
                    help="每区每序列抽样体素数（KSG 是 O(N^2)，需限制 N）")
    ap.add_argument("--outdir", default="/root/autodl-tmp/PRISM/v2.2/mutual_info")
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
    # 每个 (region, sigma) 累积所有序列的样本对
    accum = {r: {s: ([], []) for s in SIGMAS} for r in REG}

    for spec in specs:
        Z = len(spec)
        gt = np.stack([read_raw(find_split(args.data_dir, s, "Target")) for s in spec])
        mk = np.stack([read_raw(find_split(args.data_dir, s, "Mask")) for s in spec])
        li = np.stack([read_raw(find_split(args.data_dir, s, "LI")) for s in spec])
        tm = tissue_mask(mk, gt, r=8)
        regions = build_regions(mk, li, tm)
        gt_prev = np.concatenate([gt[:1], gt[:-1]], axis=0)
        for rn, sel in regions.items():
            if sel.sum() < 2000:
                continue
            for s in SIGMAS:
                xs_all, ys_all = [], []
                for z in range(Z):
                    s_z = sel[z]
                    if s_z.sum() < 50:
                        continue
                    hx = gt[z] - gaussian_filter(gt[z], s)
                    hy = gt_prev[z] - gaussian_filter(gt_prev[z], s)
                    xz = hx[s_z]
                    yz = hy[s_z]
                    xz = (xz - xz.mean()) / (xz.std() + 1e-9)   # 逐片 z-score（去 DC + 去方差加权，对齐 band_corr 口径）
                    yz = (yz - yz.mean()) / (yz.std() + 1e-9)
                    xs_all.append(xz)
                    ys_all.append(yz)
                if not xs_all:
                    continue
                x = np.concatenate(xs_all)
                y = np.concatenate(ys_all)
                if len(x) > args.subsample:
                    rng = np.random.RandomState(0)
                    idx = rng.choice(len(x), args.subsample, replace=False)
                    x, y = x[idx], y[idx]
                accum[rn][s][0].append(x)
                accum[rn][s][1].append(y)
        print("  seq %s Z=%d done" % (spec[0], Z), flush=True)

    print("\n=== 互信息 vs 高斯基准（−0.5·ln(1−ρ²)）===")
    print("%-8s %-5s %10s %10s %10s %8s" % ("region", "σ", "ρ", "I_KSG", "I_gauss", "比值"))
    rows = []
    for r in REG:
        for s in SIGMAS:
            xs = np.concatenate(accum[r][s][0]) if accum[r][s][0] else np.array([])
            ys = np.concatenate(accum[r][s][1]) if accum[r][s][1] else np.array([])
            if len(xs) < 100:
                continue
            rho = pearson(xs, ys)
            mi = ksg_mi(xs, ys, k=KSG_K)
            ig = -0.5 * np.log(max(1.0 - rho ** 2, 1e-9))
            ratio = (mi / ig) if ig > 1e-6 else float("nan")
            print("%-8s %-5d %10.3f %10.4f %10.4f %8.2f" % (r, int(s), rho, mi, ig, ratio))
            rows.append((r, int(s), rho, mi, ig, ratio))
        print()

    import csv
    outp = os.path.join(args.outdir, "mutual_info.csv")
    with open(outp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["region", "sigma", "pearson", "I_KSG", "I_gauss", "ratio"])
        w.writerows(rows)
    print("[save]", outp)


if __name__ == "__main__":
    main()
