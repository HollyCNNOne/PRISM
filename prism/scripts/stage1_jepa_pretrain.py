"""stage1_jepa_pretrain.py —— 主线 A 阶段 1：EdgePredictor 自监督预训练。

目标：用冻结 SSM 的开环 μ_pred（平滑先验）训练 EdgePredictor 预测 edge(GT)（结构存在性），
即学习「从平滑先验补回高频结构」。`L = ‖ŝ(μ_pred) − edge(GT)‖²`。

预训练完的 EdgePredictor 再进 stage2_alternating.py（--prior-mode jepa）联合微调。

用法：
    python stage1_jepa_pretrain.py --data-dir <training_data_astra> \
        --ckpt <ssm_stage2_v22.pt> --steps 1000 --out <edge_predictor.pt>
"""
from __future__ import annotations

import argparse, glob, json, os, random, sys
from collections import defaultdict

import numpy as np
import torch

_FR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _FR)

from prism.data.dataset import make_theta_sequence_loader
from prism.models.m_network import MNetwork
from prism.models.jepa import EdgePredictor, edge_target_np
from prism.recursion.algorithm1 import forward_backward
from prism.utils.config import SSMConfig


def _sample_idx(sid):
    return int(sid.rsplit("_", 1)[1])


def load_specs(meta_dir, holdout_patient, min_z=3):
    by = defaultdict(list)
    for f in glob.glob(os.path.join(meta_dir, "*.json")):
        m = json.load(open(f))
        if m.get("split", "train") != "train":
            continue
        if holdout_patient and m.get("patient_id") == holdout_patient:
            continue
        if m.get("case_category") not in ("complete", "large_residue", "medium_residue"):
            continue
        by[m["sequence_id"]].append(m["sample_id"])
    specs = [sorted(v, key=_sample_idx) for v in by.values() if len(v) >= min_z]
    specs.sort(key=lambda s: (_sample_idx(s[0]), len(s)))
    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/PRISM/training_data_astra")
    ap.add_argument("--ckpt", default="/root/autodl-tmp/PRISM/training_data_astra/ssm_stage2_v22.pt")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--max-z", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--holdout-patient", default="patients_head2")
    ap.add_argument("--out", default="/root/autodl-tmp/PRISM/training_data_astra/edge_predictor.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device

    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    cfg = ck["config"]
    d_ref = cfg["d_ref"]
    m_net = MNetwork(nb=cfg.get("nb", 1), channels=cfg.get("channels", 32),
                     use_velocity=cfg.get("use_velocity", True),
                     shadow_r0=cfg.get("shadow_r0", 1.0 / 9.0),
                     use_z_curvature=cfg.get("use_z_curvature", False)).to(dev)
    m_net.load_state_dict(ck["model"])
    m_net.requires_grad_(False)   # 冻结 SSM
    m_net.eval()

    jepa = EdgePredictor().to(dev)
    opt = torch.optim.Adam(jepa.parameters(), lr=args.lr)

    loader = make_theta_sequence_loader(
        os.path.join(args.data_dir, "train", "Target"),
        os.path.join(args.data_dir, "train", "Baseline"),
        os.path.join(args.data_dir, "train", "LI"),
        os.path.join(args.data_dir, "train", "Mask"),
        os.path.join(args.data_dir, "train", "Phys"))
    specs = load_specs(os.path.join(args.data_dir, "meta"), args.holdout_patient)
    specs = [s[:args.max_z] for s in specs]
    print(f"[data] {len(specs)} 训练序列 (max-z={args.max_z})", flush=True)

    # 预取：每序列的开环 μ_pred + edge(GT) 目标，避免每步重复跑 SSM。
    # μ_pred 是冻结 SSM 的确定性输出，可缓存。
    cache = []
    print("[prep] 跑开环 SSM 取 μ_pred + edge 目标...", flush=True)
    with torch.no_grad():
        for si, spec in enumerate(specs):
            sm = loader(spec)
            Z = len(spec)
            th = [{k: v.unsqueeze(0).to(dev) for k, v in t.items()} for t in sm["thetas"]]
            Xc = sm["X_clean"]                                    # [Z,1,H,W] HU
            res = forward_backward(m_net, th, d_ref, recursion="bidirectional",
                                   observer=None, gain_mode=cfg.get("gain_mode", "kalman"))
            mu_pred = [res.fwd[z].mu for z in range(Z)]           # 开环 μ_pred = SSM 先验
            edge = edge_target_np(Xc.numpy())                     # [Z,1,H,W] ∈ [0,1]
            for z in range(Z):
                cache.append((mu_pred[z].detach(), edge[z]))
            if (si + 1) % 10 == 0:
                print(f"  prep {si+1}/{len(specs)}", flush=True)
    print(f"[prep] {len(cache)} 片缓存完毕", flush=True)

    jepa.train()
    n = len(cache)
    for step in range(args.steps):
        i = random.randrange(n)
        mu, e = cache[i]
        e = torch.from_numpy(e).to(dev)                           # [1,H,W]
        s_hat = jepa(mu)                                          # [B=1,1,H,W] -> [1,H,W]
        loss = ((s_hat - e) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 100 == 0:
            print(f"[step {step+1}/{args.steps}] loss={loss.item():.5f}", flush=True)

    torch.save({"jepa": jepa.state_dict()}, args.out)
    print(f"[save] {args.out}", flush=True)


if __name__ == "__main__":
    main()
