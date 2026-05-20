#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch Calculate LAM for Table IV (Case 4 Penetration Sweep)
"""
import numpy as np
import scipy.io as sio
from scipy.spatial.distance import pdist, squareform
import os

# ================= 配置 =================
# 请修改为您的实际路径
data_dir = r"D:\82261\KoopmanLab-main\KoopmanLab-main\data"

# 文件名映射 (根据您提供的截图)
files = {
    20: "case4_GFM_20.mat",
    40: "case4_GFM_40.mat",
    60: "case4_GFM_60.mat",
    80: "case4_GFM_80.mat",
    100: "case4_GFM_100.mat"
}


def time_delay_embedding(signal, d, tau):
    n = len(signal)
    m = n - (d - 1) * tau
    embedded = np.zeros((m, d))
    for i in range(d):
        embedded[:, i] = signal[i * tau:i * tau + m]
    return embedded


def compute_laminarity(data, d=3, tau=1, epsilon_quantile=0.10, min_v=2):
    traj_gfm = time_delay_embedding(data[:, 0], d, tau)
    traj_gfl = time_delay_embedding(data[:, 1], d, tau)

    # 降采样计算阈值 (加速)
    samp = np.random.choice(len(traj_gfm), min(1000, len(traj_gfm)), replace=False)
    eps_gfm = np.percentile(pdist(traj_gfm[samp]), epsilon_quantile * 100)
    eps_gfl = np.percentile(pdist(traj_gfl[samp]), epsilon_quantile * 100)

    dist_gfm = squareform(pdist(traj_gfm, metric='euclidean'))
    dist_gfl = squareform(pdist(traj_gfl, metric='euclidean'))

    R_joint = ((dist_gfm <= eps_gfm) & (dist_gfl <= eps_gfl)).astype(np.int8)

    total = np.sum(R_joint)
    if total == 0: return 0.0

    # 向量化计算垂直线
    flat_R = np.vstack([R_joint, np.zeros((1, R_joint.shape[0]), dtype=np.int8)]).flatten('F')
    diffs = np.diff(np.concatenate(([0], flat_R)))
    lengths = np.where(diffs == -1)[0] - np.where(diffs == 1)[0]

    return np.sum(lengths[lengths >= min_v]) / total


print(f"{'GFM(%)':<8} {'Far (1-11)':<12} {'Mid (3-11)':<12} {'Near (6-11)':<12}")
print("-" * 50)

for pct, filename in files.items():
    path = os.path.join(data_dir, filename)
    try:
        data = sio.loadmat(path)
        t = data['t_graph'].squeeze()
        w = data['w_out']

        # 关键：截取 10.0s - 12.5s (保持和之前分析一致的动态窗口)
        idx = np.where((t >= 10.0) & (t <= 12.5))[0]

        # 提取数据对
        # 注意：w_out 索引可能随 GFM 数量变化，请确认 w_out 的结构
        # 这里假设索引位置在 Case 4 所有文件中保持一致（通常 Bus 编号是固定的）
        # Far: Bus 1(idx 0) - Bus 11(idx 10)
        # Mid: Bus 3(idx 2) - Bus 11(idx 10)
        # Near: Bus 6(idx 5) - Bus 11(idx 10)

        far_data = np.column_stack([w[0, idx], w[10, idx]])
        mid_data = np.column_stack([w[2, idx], w[10, idx]])
        near_data = np.column_stack([w[5, idx], w[10, idx]])

        lam_far = compute_laminarity(far_data)
        lam_mid = compute_laminarity(mid_data)
        lam_near = compute_laminarity(near_data)

        print(f"{pct:<8} {lam_far:<12.4f} {lam_mid:<12.4f} {lam_near:<12.4f}")

    except Exception as e:
        print(f"{pct:<8} Error: {e}")