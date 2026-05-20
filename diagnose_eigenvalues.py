#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
诊断特征值问题
Diagnose eigenvalue problems
"""

import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

print("=" * 80)
print("EIGENVALUE DIAGNOSIS")
print("=" * 80)

# 加载模型
class SimpleKoopmanNet(nn.Module):
    def __init__(self, t_in, t_out, hidden_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(t_in, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU()
        )
        self.koopman_matrix = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 2, t_out)
        )

def analyze_eigenvalues_detailed(scenario_name, checkpoint_path):
    """详细分析特征值"""
    print(f"\n{'=' * 60}")
    print(f"DIAGNOSING: {scenario_name}")
    print('=' * 60)

    try:
        # 加载模型
        model = SimpleKoopmanNet(t_in=50, t_out=10, hidden_dim=64).to('cpu')
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])

        # 提取Koopman矩阵
        A_K = model.koopman_matrix.detach().cpu().numpy()
        eigenvalues = np.linalg.eigvals(A_K)

        print(f"Koopman Matrix Shape: {A_K.shape}")
        print(f"Matrix Norm: {np.linalg.norm(A_K):.4f}")

        # 详细特征值分析
        real_parts = eigenvalues.real
        imag_parts = eigenvalues.imag
        magnitudes = np.abs(eigenvalues)

        stable_mask = real_parts < 0
        unstable_mask = real_parts > 0

        print(f"\n[SUMMARY]")
        print(f"  Total modes: {len(eigenvalues)}")
        print(f"  Stable modes: {np.sum(stable_mask)}")
        print(f"  Unstable modes: {np.sum(unstable_mask)}")
        print(f"  Max real part: {np.max(real_parts):.6f}")
        print(f"  Min real part: {np.min(real_parts):.6f}")
        print(f"  Real part range: [{np.min(real_parts):.4f}, {np.max(real_parts):.4f}]")

        # 时间常数分析
        print(f"\n[TIME CONSTANTS]")
        if np.any(stable_mask):
            time_constants = -1.0 / real_parts[stable_mask]
            print(f"  Stable mode time constants:")
            print(f"    Min: {np.min(time_constants):.6f}s")
            print(f"    Max: {np.max(time_constants):.6f}s")
            print(f"    Mean: {np.mean(time_constants):.6f}s")
            print(f"    Median: {np.median(time_constants):.6f}s")

            # 统计不同时间范围
            very_fast = np.sum(time_constants < 0.01)      # < 10ms
            fast = np.sum((time_constants >= 0.01) & (time_constants < 0.1))  # 10-100ms
            medium = np.sum((time_constants >= 0.1) & (time_constants < 1))    # 100ms-1s
            slow = np.sum(time_constants >= 1)            # > 1s

            print(f"    Very fast (<10ms): {very_fast}")
            print(f"    Fast (10-100ms): {fast}")
            print(f"    Medium (100ms-1s): {medium}")
            print(f"    Slow (>1s): {slow}")
        else:
            print("  No stable modes found!")

        # 显示前20个特征值
        print(f"\n[TOP 20 EIGENVALUES]")
        for i in range(min(20, len(eigenvalues))):
            print(f"  {i+1:2d}: {eigenvalues[i]:.6f}")

        # 频率分析
        if np.any(np.abs(imag_parts) > 1e-6):
            frequencies = np.abs(imag_parts) / (2 * np.pi)
            print(f"\n[FREQUENCY ANALYSIS]")
            print(f"  Non-zero frequencies: {np.sum(np.abs(imag_parts) > 1e-6)}")
            print(f"  Frequency range: [{np.min(frequencies):.6f}, {np.max(frequencies):.6f}] Hz")

        # 检查训练是否收敛
        if 'metadata' in checkpoint:
            metadata = checkpoint['metadata']
            if 'rmse' in metadata:
                print(f"\n[TRAINING INFO]")
                print(f"  Final RMSE: {metadata['rmse']:.6f}")

        # 尝试手动计算alpha(eta)
        print(f"\n[MANUAL ALPHA(ETA) TEST]")
        observable_energy = np.ones(len(eigenvalues)) / len(eigenvalues)

        for eta in [0.1, 0.5, 1.0, 2.0, 5.0]:
            decay = np.exp(real_parts * eta)
            alpha_eta = np.abs(np.sum(observable_energy * decay))
            print(f"  η={eta:4.1f}s: alpha={alpha_eta:.6f}")

            if alpha_eta < 0.5:
                print(f"    -> α < 0.5 at η={eta:.1f}s")

        return eigenvalues, time_constants if np.any(stable_mask) else None

    except Exception as e:
        print(f"Error: {str(e)}")
        return None, None

# 分析所有场景
checkpoint_dir = Path('./tlr_checkpoints')
scenarios = [
    ('case4_gfm_0pct', 'GFM 0%'),
    ('case4_gfm_20pct', 'GFM 20%'),
    ('case4_gfm_40pct', 'GFM 40%'),
    ('case4_gfm_60pct', 'GFM 60%'),
    ('case4_gfm_80pct', 'GFM 80%'),
    ('case4_gfm_100pct', 'GFM 100%'),
]

all_eigenvalues = {}
all_time_constants = {}

for scenario_name, description in scenarios:
    checkpoint_path = checkpoint_dir / f'koopman_tlr_{scenario_name}.pth'
    if checkpoint_path.exists():
        eigenvals, time_consts = analyze_eigenvalues_detailed(description, checkpoint_path)
        if eigenvals is not None:
            all_eigenvalues[scenario_name] = eigenvals
            all_time_constants[scenario_name] = time_consts

# 总结
print(f"\n{'=' * 80}")
print("DIAGNOSIS SUMMARY")
print('=' * 80)

if all_eigenvalues:
    print("\n[PROBLEM IDENTIFICATION]")

    # 检查时间常数分布
    all_time_consts_flat = []
    for tc in all_time_constants.values():
        if tc is not None:
            all_time_consts_flat.extend(tc)

    if all_time_consts_flat:
        print(f"Combined time constant statistics:")
        print(f"  Min: {np.min(all_time_consts_flat):.6f}s")
        print(f"  Max: {np.max(all_time_consts_flat):.6f}s")
        print(f"  Mean: {np.mean(all_time_consts_flat):.6f}s")

        gfl_count = np.sum(np.array(all_time_consts_flat) < 0.1)
        gfm_count = np.sum((np.array(all_time_consts_flat) >= 0.1) & (np.array(all_time_consts_flat) < 1))
        system_count = np.sum(np.array(all_time_consts_flat) >= 1)

        print(f"\n[TIME CONSTANT CLASSIFICATION]")
        print(f"  GFL modes (τ < 0.1s): {gfl_count}")
        print(f"  GFM modes (0.1s ≤ τ < 1s): {gfm_count}")
        print(f"  System modes (τ ≥ 1s): {system_count}")

        if gfl_count == 0:
            print(f"\n⚠️  WARNING: No GFL modes found!")
            print(f"   This suggests the time constants are too large")
            print(f"   Possible causes:")
            print(f"   1. Koopman matrix not properly normalized")
            print(f"   2. Training didn't converge properly")
            print(f"   3. Sampling time dt is incorrect")

    # 检查稳定性
    stable_ratios = []
    for eigenvals in all_eigenvalues.values():
        stable_ratio = np.sum(eigenvals.real < 0) / len(eigenvals)
        stable_ratios.append(stable_ratio)

    print(f"\n[STABILITY ANALYSIS]")
    print(f"  Average stable ratio: {np.mean(stable_ratios):.3f}")
    print(f"  Stable ratio range: [{np.min(stable_ratios):.3f}, {np.max(stable_ratios):.3f}]")

    if np.mean(stable_ratios) < 0.7:
        print(f"⚠️  WARNING: Low stability ratio!")
        print(f"   Koopman operator should be stable for physical systems")

print(f"\n{'=' * 80}")
print("DIAGNOSIS COMPLETE")
print("=" * 80)