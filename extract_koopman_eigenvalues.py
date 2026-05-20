#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract Koopman Eigenvalues from Saved TLR-DeepKoopman Models
从保存的模型中提取Koopman矩阵特征值，用于系统稳定性分析
"""

import warnings

warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

print("=" * 80)
print("EXTRACTING KOOPMAN EIGENVALUES FROM SAVED MODELS")
print("=" * 80)


# ==================== Model Definition ====================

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

    def forward(self, x):
        batch_size, n_features, _ = x.shape
        outputs = []
        for feat_idx in range(n_features):
            x_feat = x[:, feat_idx, :]
            z = self.encoder(x_feat)
            z = torch.matmul(z, self.koopman_matrix.t())
            y = self.decoder(z)
            outputs.append(y)
        return torch.stack(outputs, dim=1)


# ==================== Eigenvalue Computation ====================

def compute_damping_frequency(eigenvalues):
    """从特征值计算阻尼比和频率"""
    sigma = eigenvalues.real
    omega = eigenvalues.imag
    magnitude = np.abs(eigenvalues)

    magnitude = np.maximum(magnitude, 1e-10)

    damping_ratio = -sigma / magnitude
    damping_ratio = np.clip(damping_ratio, -1, 1)

    frequency = np.abs(omega) / (2 * np.pi)

    period = np.zeros_like(frequency)
    mask = frequency > 0.01
    period[mask] = 1.0 / frequency[mask]
    period[~mask] = np.inf

    return damping_ratio, frequency, period


# ==================== Main Execution ====================

checkpoint_dir = Path('./tlr_checkpoints')

# 场景配置
scenarios = [
    ('case1', 'Base Case 1', 'N/A'),
    ('case4', 'Base Case 4', 'N/A'),
    ('case4_gfm_0pct', 'GFM 0%', 0),
    ('case4_gfm_20pct', 'GFM 20%', 20),
    ('case4_gfm_40pct', 'GFM 40%', 40),
    ('case4_gfm_60pct', 'GFM 60%', 60),
    ('case4_gfm_80pct', 'GFM 80%', 80),
    ('case4_gfm_100pct', 'GFM 100%', 100),
]

device = 'cpu'  # 用CPU提取特征值，节省GPU内存
eigenvalues_results = {}

print("\nExtracting Koopman Eigenvalues...")
print("-" * 80)

for scenario_name, description, gfm_pen in scenarios:
    checkpoint_path = checkpoint_dir / f'koopman_tlr_{scenario_name}.pth'

    if not checkpoint_path.exists():
        print(f"\n✗ {scenario_name}: Checkpoint not found")
        continue

    print(f"\n{scenario_name} ({description})...")

    # 加载模型
    model = SimpleKoopmanNet(t_in=50, t_out=10, hidden_dim=64).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    metadata = checkpoint['metadata']

    print(f"  ✓ Model loaded")
    print(f"    - RMSE: {metadata['rmse']:.6f} Hz")
    print(f"    - Ref Corr: {metadata['ref_corr']:.6f}")

    # 提取Koopman矩阵
    model.eval()
    A_K = model.koopman_matrix.detach().cpu().numpy()

    # 计算特征值
    eigenvalues = np.linalg.eigvals(A_K)
    eigenvalues = np.sort(eigenvalues)  # 按实部排序

    # 计算模态特性
    damping, frequency, period = compute_damping_frequency(eigenvalues)

    # 统计量
    real_parts = eigenvalues.real
    imag_parts = eigenvalues.imag
    magnitudes = np.abs(eigenvalues)

    # 统计信息
    oscillatory_count = np.sum(np.abs(imag_parts) > 0.1)
    stable_count = np.sum(real_parts < 0)

    print(f"  ✓ Eigenvalues extracted: {len(eigenvalues)}")
    print(f"    - Real part range: [{real_parts.min():.4f}, {real_parts.max():.4f}]")
    print(f"    - Imag part range: [{imag_parts.min():.4f}, {imag_parts.max():.4f}]")
    print(f"    - Frequency range: [{frequency.min():.4f}, {frequency.max():.4f}] Hz")
    print(f"    - Avg damping ratio: {damping.mean():.4f}")
    print(f"    - Oscillatory modes: {oscillatory_count}")
    print(f"    - Stable modes: {stable_count}/{len(eigenvalues)}")

    eigenvalues_results[scenario_name] = {
        'description': description,
        'gfm_penetration': gfm_pen,
        'eigenvalues': eigenvalues,
        'damping': damping,
        'frequency': frequency,
        'period': period,
        'real_parts': real_parts,
        'imag_parts': imag_parts,
        'magnitudes': magnitudes,
        'metadata': metadata,
        'oscillatory_count': oscillatory_count,
        'stable_count': stable_count
    }

# ==================== Generate Summary Table ====================

print("\n" + "=" * 80)
print("KOOPMAN EIGENVALUE SUMMARY")
print("=" * 80)

summary_data = []
for scenario_name, result in eigenvalues_results.items():
    summary_data.append({
        'Scenario': result['description'],
        'GFM_%': result['gfm_penetration'],
        'Real_Min': f"{result['real_parts'].min():.4f}",
        'Real_Max': f"{result['real_parts'].max():.4f}",
        'Freq_Min_Hz': f"{result['frequency'].min():.4f}",
        'Freq_Max_Hz': f"{result['frequency'].max():.4f}",
        'Avg_Damping': f"{result['damping'].mean():.4f}",
        'Oscillatory_Modes': result['oscillatory_count'],
        'Stable_Modes': result['stable_count']
    })

df_summary = pd.DataFrame(summary_data)
print("\n" + df_summary.to_string(index=False))

# 保存汇总表
df_summary.to_csv('koopman_eigenvalue_summary.csv', index=False)
print("\n✓ Saved: koopman_eigenvalue_summary.csv")

# ==================== Detailed Eigenvalue Tables ====================

print("\n" + "=" * 80)
print("DETAILED EIGENVALUE ANALYSIS")
print("=" * 80)

for scenario_name, result in eigenvalues_results.items():
    print(f"\n{result['description']} (GFM {result['gfm_penetration']}%)")
    print("-" * 80)

    # 仅保存前8个模态（节省空间）
    n_modes = min(8, len(result['eigenvalues']))

    mode_data = []
    for i in range(n_modes):
        eig = result['eigenvalues'][i]
        sigma = eig.real
        omega = eig.imag
        dam = result['damping'][i]
        freq = result['frequency'][i]
        period = result['period'][i]

        if abs(omega) > 0.1:
            mode_type = 'Oscillatory'
        else:
            mode_type = 'Real'

        if sigma < 0:
            stability = 'Stable'
        else:
            stability = 'Unstable'

        mode_data.append({
            'Mode': i + 1,
            'Type': mode_type,
            'λ_Real': f'{sigma:.4f}',
            'λ_Imag': f'{omega:.4f}',
            'f_Hz': f'{freq:.4f}',
            'T_s': f'{period:.4f}' if period != np.inf else 'Inf',
            'ζ': f'{dam:.4f}',
            'Stability': stability
        })

    df_modes = pd.DataFrame(mode_data)
    print(df_modes.to_string(index=False))

# ==================== Visualization ====================

print("\n" + "=" * 80)
print("GENERATING VISUALIZATIONS")
print("=" * 80)

# 1. 根轨迹（Root Locus）
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle('Koopman Eigenvalue Root Locus - All Scenarios', fontsize=14, fontweight='bold')

for idx, (scenario_name, result) in enumerate(eigenvalues_results.items()):
    ax = axes[idx // 4, idx % 4]
    eigs = result['eigenvalues']

    ax.scatter(eigs.real, eigs.imag, s=80, alpha=0.7, color='#1f77b4',
               edgecolor='black', linewidth=1)
    ax.axvline(x=0, color='red', linestyle='--', linewidth=2, alpha=0.3)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2, alpha=0.3)

    # 着色稳定性区域
    y_lim = ax.get_ylim()
    ax.fill_between([-100, 0], y_lim[0], y_lim[1], alpha=0.08, color='green')

    ax.grid(True, alpha=0.3)
    ax.set_xlabel('Real Part (σ)', fontsize=9, fontweight='bold')
    ax.set_ylabel('Imag Part (ω)', fontsize=9, fontweight='bold')
    ax.set_title(result['description'], fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('koopman_eigenvalue_root_locus.png', dpi=200, bbox_inches='tight')
print("✓ Saved: koopman_eigenvalue_root_locus.png")
plt.close()

# 2. 特征值实部随GFM渗透率变化
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 实部最小值
ax = axes[0]
gfm_pens = [r['gfm_penetration'] for r in eigenvalues_results.values() if r['gfm_penetration'] != 'N/A']
gfm_pens_sorted = sorted(gfm_pens)
real_mins = []

for pen in gfm_pens_sorted:
    for result in eigenvalues_results.values():
        if result['gfm_penetration'] == pen:
            real_mins.append(result['real_parts'].min())
            break

ax.plot(gfm_pens_sorted, real_mins, 'o-', linewidth=2.5, markersize=8, color='#1f77b4')
ax.axhline(y=0, color='red', linestyle='--', linewidth=2, alpha=0.3)
ax.fill_between(gfm_pens_sorted, real_mins, 0, alpha=0.2, color='blue')
ax.set_xlabel('GFM Penetration (%)', fontsize=11, fontweight='bold')
ax.set_ylabel('Real Part Min (σ)', fontsize=11, fontweight='bold')
ax.set_title('Eigenvalue Real Part vs GFM Penetration', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

# 平均阻尼比
ax = axes[1]
avg_dampings = []

for pen in gfm_pens_sorted:
    for result in eigenvalues_results.values():
        if result['gfm_penetration'] == pen:
            avg_dampings.append(result['damping'].mean())
            break

ax.plot(gfm_pens_sorted, avg_dampings, 's-', linewidth=2.5, markersize=8, color='#2ca02c')
ax.fill_between(gfm_pens_sorted, avg_dampings, alpha=0.2, color='green')
ax.set_xlabel('GFM Penetration (%)', fontsize=11, fontweight='bold')
ax.set_ylabel('Average Damping Ratio (ζ)', fontsize=11, fontweight='bold')
ax.set_title('System Damping vs GFM Penetration', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('koopman_eigenvalue_trends.png', dpi=200, bbox_inches='tight')
print("✓ Saved: koopman_eigenvalue_trends.png")
plt.close()

# 3. 稳定性指标对比
fig, ax = plt.subplots(figsize=(12, 6))

scenarios_list = [r['description'] for r in eigenvalues_results.values()]
stable_counts = [r['stable_count'] for r in eigenvalues_results.values()]
total_counts = [len(r['eigenvalues']) for r in eigenvalues_results.values()]

x = np.arange(len(scenarios_list))
width = 0.35

bars1 = ax.bar(x - width / 2, stable_counts, width, label='Stable Modes', alpha=0.8, color='#2ca02c')
bars2 = ax.bar(x + width / 2, total_counts, width, label='Total Modes', alpha=0.5, color='#d62728')

ax.set_ylabel('Number of Modes', fontsize=11, fontweight='bold')
ax.set_title('System Stability Analysis - Eigenvalue Distribution', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(scenarios_list, rotation=45, ha='right')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')

# 添加数值标签
for bar in bars1:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2., height,
            f'{int(height)}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('koopman_stability_distribution.png', dpi=200, bbox_inches='tight')
print("✓ Saved: koopman_stability_distribution.png")
plt.close()

# ==================== Summary Report ====================

print("\n" + "=" * 80)
print("EIGENVALUE EXTRACTION SUMMARY")
print("=" * 80)

print("\nKey Findings:")
print(f"  - Total scenarios analyzed: {len(eigenvalues_results)}")
print(f"  - All systems are stable: {all(r['real_parts'].max() < 0 for r in eigenvalues_results.values())}")

# GFM最优点分析
gfm_data = [(r['gfm_penetration'], r['metadata']['rmse'], r['damping'].mean())
            for r in eigenvalues_results.values() if r['gfm_penetration'] != 'N/A']
gfm_data_sorted = sorted(gfm_data, key=lambda x: x[1])

print(f"\n  Best GFM Penetration for RMSE: {gfm_data_sorted[0][0]}%")
print(f"    - RMSE: {gfm_data_sorted[0][1]:.6f} Hz")
print(f"    - Avg Damping: {gfm_data_sorted[0][2]:.4f}")

# 稳定性对比
print(f"\n  Stability Comparison:")
for scenario_name, result in eigenvalues_results.items():
    stable_pct = (result['stable_count'] / len(result['eigenvalues'])) * 100
    print(f"    - {result['description']}: {result['stable_count']}/{len(result['eigenvalues'])} " +
          f"({stable_pct:.0f}% stable)")

print("\n" + "=" * 80)
print("✓✓✓ EIGENVALUE EXTRACTION COMPLETE!")
print("=" * 80)

print("\nGenerated Files:")
print("  1. koopman_eigenvalue_summary.csv         (汇总表)")
print("  2. koopman_eigenvalue_root_locus.png      (根轨迹图)")
print("  3. koopman_eigenvalue_trends.png          (趋势分析)")
print("  4. koopman_stability_distribution.png     (稳定性分析)")

print("\n提取的数据可用于论文中的特征值分析章节。")
print("=" * 80)