"""oracle_prior —— 阶段 0 的 oracle 结构先验（从 GT 派生，天花板测试）。

三种候选（V3_TODO §1 实验 0-1，计算开销升序）：
  (a) edge   强边缘图（中心差分梯度幅值）—— 结构边界位置
  (b) hpass  高通能量图（σ=1 高通后取幅值）—— 纹理位置
  (c) midlow 中低频粗粒度图（低通归一化 CT）—— 结构大致轮廓

统一输出 [0, 255]（与 FIND-Net 输入 LIct 同域），供 prior_fuse 1×1 卷积融合。
输入 gt：HU 域，shape [..., H, W]（任意前导维；训练 [B,Z,1,H,W]、评估 [Z,H,W] 皆可）。
逐片（最后两维）做鲁棒归一化，保证训练/评估一致。

注意：oracle 先验是 GT 派生的「天花板」，评估期同样从 GT 算——它回答「结构先验缺失
是否为根因」，不回答「测试期如何得到该先验」（那是 JEPA 主线要补的）。
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

ORACLE_MODES = ("edge", "hpass", "midlow")


def oracle_prior_np(gt, mode: str) -> np.ndarray:
    """gt: [..., H, W] HU → prior [..., H, W] 在 [0, 255]（与 FIND-Net LIct 同域）。"""
    gt = np.asarray(gt, dtype=np.float32)
    if mode == "edge":
        gy, gx = np.gradient(gt, axis=(-2, -1))
        p = np.hypot(gx, gy)
    elif mode == "hpass":
        p = np.abs(gt - gaussian_filter(gt, 1.0, mode="nearest"))
    elif mode == "midlow":
        c = np.clip((gt + 1500.0) / 5000.0, 0.0, 1.0)   # 归一化 CT（同 FIND-Net 翻译服）
        return (gaussian_filter(c, 1.0, mode="nearest") * 255.0).astype(np.float32)
    else:
        raise ValueError(f"未知 prior mode: {mode!r}（可选 {ORACLE_MODES}）")
    # 逐片鲁棒归一化到 [0, 255]：每片按 99.9 分位幅值缩放、clip。
    shp = p.shape
    p2 = p.reshape(-1, *shp[-2:])
    pmax = np.percentile(np.abs(p2), 99.9, axis=(-2, -1), keepdims=True)
    p2 = np.clip(p2 / (pmax + 1e-6), 0.0, 1.0) * 255.0
    return p2.reshape(shp).astype(np.float32)
