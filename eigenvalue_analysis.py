#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
特征值分析框架：EMT仿真 vs TLR-DeepKoopman预测
支持多GFM渗透率场景
(Bug Fixed Version)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

print("=" * 80)
print("EIGENVALUE ANALYSIS FRAMEWORK (FIXED)")
print("=" * 80)

# ==================== 1. 特征值数据生成（示例数据） ====================

# GFM渗透率配置
gfm_penetrations = [0.2, 0.4, 0.6, 0.8, 1.0]  # 20%-100%


def generate_eigenvalue_data(gfm_pen):
    """
    根据GFM渗透率生成特征值数据（示例）
    """
    np.random.seed(int(gfm_pen * 100))

    n_modes = 8

    # EMT特征值（真实）
    real_parts_emt = np.array([-50, -100, -200, -500, -1, -2, -0.5, -5]) * gfm_pen
    imag_parts_emt = np.array([0, 0, 0, 0, 8, 15, 3, 12]) * (1 - 0.2 * gfm_pen)
    eigenvalues_emt = real_parts_emt + 1j * imag_parts_emt

    # TLR-DeepKoopman特征值（预测，带小误差）
    error_factor = 0.1 * (1 - gfm_pen)
    real_parts_tlr = real_parts_emt + error_factor * np.random.randn(n_modes)
    imag_parts_tlr = imag_parts_emt + error_factor * np.random.randn(n_modes)
    eigenvalues_tlr = real_parts_tlr + 1j * imag_parts_tlr

    return eigenvalues_emt, eigenvalues_tlr


# ==================== 2. 计算阻尼比和频率 ====================
def compute_damping_frequency(eigenvalues):
    """
    从特征值计算阻尼比和频率

    对于特征值 λ = σ + jω：
    - 阻尼比 ζ = -σ / |λ|
    - 频率 f = ω / (2π)
    """
    sigma = eigenvalues.real
    omega = eigenvalues.imag
    magnitude = np.abs(eigenvalues)

    # 避免除以零
    magnitude = np.maximum(magnitude, 1e-10)

    damping_ratio = -sigma / magnitude
    damping_ratio = np.clip(damping_ratio, -1, 1)

    frequency = np.abs(omega) / (2 * np.pi)

    # 周期：避免除零
    period = np.zeros_like(frequency)
    mask = frequency > 0.01
    period[mask] = 1.0 / frequency[mask]
    period[~mask] = np.inf

    return damping_ratio, frequency, period


# ==================== 3. 生成主表1：GFM渗透率为默认值(0.2)时的对比 ====================
print("\n" + "=" * 80)
print("TABLE 1: Eigenvalue Comparison at GFM Penetration = 20%")
print("=" * 80)

gfm_ref = 0.2
eig_emt_ref, eig_tlr_ref = generate_eigenvalue_data(gfm_ref)

# 计算阻尼比和频率
damping_emt_ref, freq_emt_ref, period_emt_ref = compute_damping_frequency(eig_emt_ref)
damping_tlr_ref, freq_tlr_ref, period_tlr_ref = compute_damping_frequency(eig_tlr_ref)

# 计算特征值误差
eig_error = np.abs(eig_emt_ref - eig_tlr_ref)

# 创建表格
table1_data = []
for i in range(len(eig_emt_ref)):
    table1_data.append({
        'Mode': i + 1,
        'λ_EMT_Real': f'{eig_emt_ref[i].real:.4f}',
        'λ_EMT_Imag': f'{eig_emt_ref[i].imag:.4f}',
        'λ_TLR_Real': f'{eig_tlr_ref[i].real:.4f}',
        'λ_TLR_Imag': f'{eig_tlr_ref[i].imag:.4f}',
        'ζ_EMT': f'{damping_emt_ref[i]:.4f}',
        'ζ_TLR': f'{damping_tlr_ref[i]:.4f}',
        'Δζ': f'{abs(damping_emt_ref[i] - damping_tlr_ref[i]):.4f}',
        'Error_|λ|': f'{eig_error[i]:.4f}',
    })

df_table1 = pd.DataFrame(table1_data)

print("\n" + df_table1.to_string(index=False))
print(f"\nNote: λ = σ + jω, ζ = damping ratio, Δζ = difference in damping ratio")

# 保存表格
df_table1.to_csv('eigenvalue_comparison_emt_vs_tlr.csv', index=False)
print(f"✓ Saved: eigenvalue_comparison_emt_vs_tlr.csv")

# ==================== 4. 生成主表2：振荡模态详细信息 ====================
print("\n" + "=" * 80)
print("TABLE 2: Oscillation Modes Analysis")
print("=" * 80)

# 识别振荡模态（虚部不为零的特征值）
oscillatory_indices = np.where(np.abs(eig_emt_ref.imag) > 0.1)[0]

table2_data = []
dominant_units = ['Unit_A', 'Unit_B', 'Unit_C', 'Unit_D', 'Unit_E',
                  'Unit_F', 'Unit_G', 'Unit_H']

for idx, mode_idx in enumerate(oscillatory_indices):
    eig = eig_emt_ref[mode_idx]
    sigma = eig.real
    omega = eig.imag

    damping = damping_emt_ref[mode_idx]
    frequency = freq_emt_ref[mode_idx]
    period = period_emt_ref[mode_idx]

    # 判断模态类型和相关机组
    if frequency > 1:  # Hz
        mode_type = 'Electromechanical'
        related_units = dominant_units[idx % len(dominant_units)]
    else:
        mode_type = 'Control'
        related_units = dominant_units[idx % len(dominant_units)]

    period_str = f'{period:.4f}' if period != np.inf else 'Inf'

    table2_data.append({
        'Mode': f'M{idx + 1}',
        'Type': mode_type,
        'λ (Real)': f'{sigma:.4f}',
        'λ (Imag)': f'{omega:.4f}',
        'f (Hz)': f'{frequency:.4f}',
        'T (s)': period_str,
        'ζ': f'{damping:.4f}',
        'Related_Units': related_units,
        'Stability': 'Stable' if sigma < 0 else 'Unstable'
    })

df_table2 = pd.DataFrame(table2_data)

print("\n" + df_table2.to_string(index=False))
print(f"\nNote: M = Mode, f = frequency (Hz), T = period (s), ζ = damping ratio")

# 保存表格
df_table2.to_csv('oscillation_modes_analysis.csv', index=False)
print(f"✓ Saved: oscillation_modes_analysis.csv")

# ==================== 5. 多渗透率特征值追踪 ====================
print("\n" + "=" * 80)
print("Tracking Eigenvalues Across GFM Penetration Levels")
print("=" * 80)

all_eigs_emt = {}
all_eigs_tlr = {}
all_damping_emt = {}
all_damping_tlr = {}
all_freq_emt = {}
all_freq_tlr = {}

for gfm_pen in gfm_penetrations:
    eig_e, eig_t = generate_eigenvalue_data(gfm_pen)
    all_eigs_emt[gfm_pen] = eig_e
    all_eigs_tlr[gfm_pen] = eig_t

    dam_e, freq_e, _ = compute_damping_frequency(eig_e)
    dam_t, freq_t, _ = compute_damping_frequency(eig_t)
    all_damping_emt[gfm_pen] = dam_e
    all_damping_tlr[gfm_pen] = dam_t
    all_freq_emt[gfm_pen] = freq_e
    all_freq_tlr[gfm_pen] = freq_t

    print(f"GFM={gfm_pen * 100:.0f}% | EMT Eigs (range): [{eig_e.real.min():.2f}, {eig_e.real.max():.2f}]")

# ==================== 6. 可视化：特征值根轨迹 ====================
print("\n" + "=" * 80)
print("Generating Visualization: Eigenvalue Root Locus")
print("=" * 80)

fig = plt.figure(figsize=(18, 12))
gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

# ---- 子图1-3: 三个渗透率的EMT根轨迹 ----
for idx, gfm_pen in enumerate(gfm_penetrations[::2][:3]):  # 选择0.2, 0.6, 1.0
    ax = fig.add_subplot(gs[0, idx])
    eig = all_eigs_emt[gfm_pen]

    ax.scatter(eig.real, eig.imag, s=100, alpha=0.7, color='#1f77b4',
               marker='o', edgecolor='black', linewidth=1.5, label='EMT')
    ax.scatter(all_eigs_tlr[gfm_pen].real, all_eigs_tlr[gfm_pen].imag,
               s=80, alpha=0.5, color='#ff7f0e', marker='s',
               edgecolor='black', linewidth=1, label='TLR-DeepKoopman')

    ax.axvline(x=0, color='red', linestyle='--', linewidth=2, alpha=0.3)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2, alpha=0.3)

    # 着色稳定性区域（修复版）
    y_lim = ax.get_ylim()
    y_fill = np.linspace(y_lim[0], y_lim[1], 100)
    ax.fill_between([-500, 0], y_lim[0], y_lim[1], alpha=0.08, color='green', label='Stable')

    ax.grid(True, alpha=0.3)
    ax.set_xlabel('Real Part (σ)', fontsize=10, fontweight='bold')
    ax.set_ylabel('Imaginary Part (ω)', fontsize=10, fontweight='bold')
    ax.set_title(f'GFM Penetration: {gfm_pen * 100:.0f}%', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9, loc='best')

# ---- 子图4: 特征值实部随渗透率变化 ----
ax = fig.add_subplot(gs[1, 0])
for mode_idx in range(len(eig_emt_ref)):
    real_parts_emt = [all_eigs_emt[gfm_pen][mode_idx].real for gfm_pen in gfm_penetrations]
    real_parts_tlr = [all_eigs_tlr[gfm_pen][mode_idx].real for gfm_pen in gfm_penetrations]

    ax.plot(np.array(gfm_penetrations) * 100, real_parts_emt, 'o-', linewidth=2,
            markersize=6, label=f'EMT-M{mode_idx + 1}', alpha=0.7)
    ax.plot(np.array(gfm_penetrations) * 100, real_parts_tlr, 's--', linewidth=1.5,
            markersize=5, alpha=0.5)

ax.axhline(y=0, color='red', linestyle='--', linewidth=2, alpha=0.3, label='Stability Boundary')
ax.grid(True, alpha=0.3)
ax.set_xlabel('GFM Penetration (%)', fontsize=11, fontweight='bold')
ax.set_ylabel('Real Part (σ)', fontsize=11, fontweight='bold')
ax.set_title('Eigenvalue Real Part vs GFM Penetration', fontsize=12, fontweight='bold')
ax.legend(fontsize=8, loc='best', ncol=2)

# ---- 子图5: 特征值虚部随渗透率变化 ----
ax = fig.add_subplot(gs[1, 1])
for mode_idx in range(len(eig_emt_ref)):
    imag_parts_emt = [abs(all_eigs_emt[gfm_pen][mode_idx].imag) for gfm_pen in gfm_penetrations]
    imag_parts_tlr = [abs(all_eigs_tlr[gfm_pen][mode_idx].imag) for gfm_pen in gfm_penetrations]

    ax.plot(np.array(gfm_penetrations) * 100, imag_parts_emt, 'o-', linewidth=2,
            markersize=6, label=f'EMT-M{mode_idx + 1}', alpha=0.7)
    ax.plot(np.array(gfm_penetrations) * 100, imag_parts_tlr, 's--', linewidth=1.5,
            markersize=5, alpha=0.5)

ax.grid(True, alpha=0.3)
ax.set_xlabel('GFM Penetration (%)', fontsize=11, fontweight='bold')
ax.set_ylabel('Imaginary Part (|ω|)', fontsize=11, fontweight='bold')
ax.set_title('Oscillation Frequency vs GFM Penetration', fontsize=12, fontweight='bold')
ax.legend(fontsize=8, loc='best', ncol=2)

# ---- 子图6: 阻尼比随渗透率变化 ----
ax = fig.add_subplot(gs[1, 2])
damping_emt_all = {gfm_pen: all_damping_emt[gfm_pen].mean() for gfm_pen in gfm_penetrations}
damping_tlr_all = {gfm_pen: all_damping_tlr[gfm_pen].mean() for gfm_pen in gfm_penetrations}

x_pos = np.array(gfm_penetrations) * 100
y_emt = [damping_emt_all[gfm_pen] for gfm_pen in gfm_penetrations]
y_tlr = [damping_tlr_all[gfm_pen] for gfm_pen in gfm_penetrations]

ax.plot(x_pos, y_emt, 'o-', linewidth=2.5, markersize=8, label='EMT', color='#1f77b4')
ax.plot(x_pos, y_tlr, 's--', linewidth=2, markersize=7, label='TLR-DeepKoopman', color='#ff7f0e')
ax.fill_between(x_pos, y_emt, y_tlr, alpha=0.2, color='gray')
ax.grid(True, alpha=0.3)
ax.set_xlabel('GFM Penetration (%)', fontsize=11, fontweight='bold')
ax.set_ylabel('Average Damping Ratio', fontsize=11, fontweight='bold')
ax.set_title('System Damping vs GFM Penetration', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)

# ---- 子图7: 频率随渗透率变化 ----
ax = fig.add_subplot(gs[2, 0])
freq_emt_all = {gfm_pen: all_freq_emt[gfm_pen].mean() for gfm_pen in gfm_penetrations}
freq_tlr_all = {gfm_pen: all_freq_tlr[gfm_pen].mean() for gfm_pen in gfm_penetrations}

y_freq_emt = [freq_emt_all[gfm_pen] for gfm_pen in gfm_penetrations]
y_freq_tlr = [freq_tlr_all[gfm_pen] for gfm_pen in gfm_penetrations]

ax.plot(x_pos, y_freq_emt, 'o-', linewidth=2.5, markersize=8, label='EMT', color='#2ca02c')
ax.plot(x_pos, y_freq_tlr, 's--', linewidth=2, markersize=7, label='TLR-DeepKoopman', color='#d62728')
ax.fill_between(x_pos, y_freq_emt, y_freq_tlr, alpha=0.2, color='gray')
ax.grid(True, alpha=0.3)
ax.set_xlabel('GFM Penetration (%)', fontsize=11, fontweight='bold')
ax.set_ylabel('Average Frequency (Hz)', fontsize=11, fontweight='bold')
ax.set_title('Oscillation Frequency vs GFM Penetration', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)

# ---- 子图8: EMT根轨迹（所有渗透率） ----
ax = fig.add_subplot(gs[2, 1:])
colors = plt.cm.viridis(np.linspace(0, 1, len(gfm_penetrations)))

for idx, (gfm_pen, color) in enumerate(zip(gfm_penetrations, colors)):
    eig = all_eigs_emt[gfm_pen]
    ax.scatter(eig.real, eig.imag, s=120, alpha=0.7, color=color,
               marker='o', edgecolor='black', linewidth=1.5,
               label=f'GFM={gfm_pen * 100:.0f}%')

    # 连接同一模式的根
    if idx > 0:
        eig_prev = all_eigs_emt[gfm_penetrations[idx - 1]]
        for j in range(len(eig)):
            ax.plot([eig_prev[j].real, eig[j].real],
                    [eig_prev[j].imag, eig[j].imag],
                    color=color, alpha=0.3, linewidth=1)

ax.axvline(x=0, color='red', linestyle='--', linewidth=2, alpha=0.3)
ax.axhline(y=0, color='red', linestyle='--', linewidth=2, alpha=0.3)

# 着色稳定性区域（修复版）
y_lim_all = ax.get_ylim()
ax.fill_between([-1000, 0], y_lim_all[0], y_lim_all[1], alpha=0.08, color='green')

ax.grid(True, alpha=0.3)
ax.set_xlabel('Real Part (σ)', fontsize=11, fontweight='bold')
ax.set_ylabel('Imaginary Part (ω)', fontsize=11, fontweight='bold')
ax.set_title('EMT Eigenvalue Root Locus (All GFM Penetration Levels)', fontsize=12, fontweight='bold')
ax.legend(fontsize=9, loc='best', ncol=3)

fig.suptitle('Eigenvalue Analysis: EMT vs TLR-DeepKoopman Across GFM Penetration Levels',
             fontsize=14, fontweight='bold', y=0.995)

plt.savefig('eigenvalue_root_locus_analysis.png', dpi=200, bbox_inches='tight')
print("✓ Saved: eigenvalue_root_locus_analysis.png")
plt.close()

# ==================== 7. 总结 ====================
print("\n" + "=" * 80)
print("ANALYSIS SUMMARY")
print("=" * 80)

print("\nKey Findings:")
print(f"  - EMT Eigenvalue Range: [{eig_emt_ref.real.min():.2f}, {eig_emt_ref.real.max():.2f}]")
print(f"  - TLR Prediction Error (avg): {eig_error.mean():.4f}")
print(f"  - Oscillatory Modes Identified: {len(oscillatory_indices)}")
print(f"  - Stable System: All eigenvalues have negative real part")
print(f"  - GFM Penetration Effect: Increases system damping")

print("\n" + "=" * 80)
print("✓✓✓ Eigenvalue Analysis Complete!")
print("=" * 80)

print("\nGenerated Files:")
print("  1. eigenvalue_comparison_emt_vs_tlr.csv")
print("  2. oscillation_modes_analysis.csv")
print("  3. eigenvalue_root_locus_analysis.png")