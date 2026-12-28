"""jepa.py —— 主线 A（JEPA）阶段 1：EdgePredictor（学到的结构先验，替代 oracle edge）。

设计动机（承接 FIM 诊断）：SSM 预测步只捕获 ~40% 的 z 信息（Δ≈0、μ_pred 平滑、只"搬运"
不"传递"高频结构）。本模块从平滑的 μ_pred 预测「哪里有边缘结构」的 edge 图 ŝ，补回
μ_pred 丢掉的高频"结构存在性"，再作为 FIND-Net 的 prior_fuse 输入（替代 oracle edge）。

阶段 1 先做最小可跑版：一个轻量 CNN（EdgePredictor），自监督 `L = ‖ŝ − edge(GT)‖²`。
后续再升级为完整 JEPA（M1 教师 EMA + M2 学生 + 潜在空间 predictor）。

输出 ŝ ∈ [0, 1]（sigmoid 归一），与 oracle_prior_np 的 [0,255] 对齐由调用方换算。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class EdgePredictor(nn.Module):
    """从 SSM 先验 μ_pred 预测 edge 结构图 ŝ。

    输入 μ_pred: [B, 1, H, W]（HU 域，平滑先验）。
    输出 ŝ:       [B, 1, H, W]（[0,1]，结构存在性）。
    """

    def __init__(self, in_ch: int = 1, hid: int = 32, out_ch: int = 1):
        super().__init__()
        # 最小可跑版：5 层 conv。μ_pred 是平滑输入，需要足够的感受野 + 非线性才能
        # "锐化"出高频结构；先不做 U-Net 跳连，验证概念后再决定是否升级。
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hid, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hid, hid, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hid, hid, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hid, out_ch, 3, padding=1),
        )
        # 末层 bias 初始化 0、权重小随机，使初始输出 ≈ 0（不伪造结构）。
        nn.init.normal_(self.net[-1].weight, std=1e-2)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, mu_pred: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(mu_pred))


def edge_target_np(gt, sigma: float = 1.0) -> "np.ndarray":
    """自监督目标：GT 的 edge 图（中心差分梯度幅值，逐片 99.9 分位归一化到 [0,1]）。

    与 oracle_prior_np(mode='edge') 同一语义，但归一化到 [0,1]（供 sigmoid 输出对齐）。
    """
    import numpy as np
    gt = np.asarray(gt, dtype=np.float32)
    gy, gx = np.gradient(gt, axis=(-2, -1))
    p = np.hypot(gx, gy)
    shp = p.shape
    p2 = p.reshape(-1, *shp[-2:])
    pmax = np.percentile(np.abs(p2), 99.9, axis=(-2, -1), keepdims=True)
    p2 = np.clip(p2 / (pmax + 1e-6), 0.0, 1.0)
    return p2.reshape(shp).astype(np.float32)
