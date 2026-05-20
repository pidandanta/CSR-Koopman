#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication-Grade CSR Visualization (Inverted Contrast Style)
修改版：
1. 对调 GFM 和 GFL 的颜色方案
2. 新增波形图展示 10-12s 时间窗口内的 GFM 和 GFL 信号
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
from scipy.spatial.distance import cdist
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
import math

# ================= 1. 全局配置 =================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 14
plt.rcParams['axes.linewidth'] = 2
plt.rcParams['mathtext.fontset'] = 'cm'

MAX_PLOT_POINTS = 500

# 路径 (请修改为您的实际路径)
DATA_PATH = r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4.mat"
OUTPUT_NAME = "CSR_Inverted_Style"
WAVEFORM_OUTPUT = "GFM_GFL_Waveform_10to12s"


# ================= 2. 核心算法 =================

def time_delay_embedding(series, m, tau):
    N = len(series)
    if N <= (m - 1) * tau: return np.zeros((1, m))
    n_vec = N - (m - 1) * tau
    emb = np.zeros((n_vec, m))
    for i in range(m):
        emb[:, i] = series[i * tau: i * tau + n_vec]
    return emb


def get_recurrence_matrix(signal, m, tau, q):
    vecs = time_delay_embedding(signal, m, tau)
    dmat = cdist(vecs, vecs, 'euclidean')
    mask = np.ones_like(dmat, dtype=bool)
    np.fill_diagonal(mask, 0)
    eps = np.percentile(dmat[mask], q) if np.any(mask) else 1e-5
    return (dmat <= eps).astype(int)


# ================= 3. 高级配色方案 (颜色对调) =================

def create_inverted_cmap(bg_color, fg_color):
    """创建反转色图：0 -> 背景色(深), 1 -> 前景色(亮)"""
    return LinearSegmentedColormap.from_list("inv", [bg_color, fg_color], N=2)


def create_standard_cmap(fg_color):
    """创建标准色图：0 -> 白色, 1 -> 前景色(深)"""
    return LinearSegmentedColormap.from_list("std", ["#FFFFFF", fg_color], N=2)


# --- GFM 改用橙色系反转 (原来是 GFL 的颜色) ---
CMAP_GFM = create_inverted_cmap("#4A2500", "#FFD700")

# --- GFL 改用蓝色系反转 (原来是 GFM 的颜色) ---
CMAP_GFL = create_inverted_cmap("#002845", "#00BFFF")

# --- CSR 保持紫色系正向 ---
CMAP_CSR = create_standard_cmap("#6A00A8")


# ================= 4. 波形图绘制函数 =================

def plot_waveforms(t_window, gfm_window, gfl_window):
    """绘制 GFM 和 GFL 的时域波形图"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # GFM 波形 (橙色)
    ax1.plot(t_window, gfm_window, color='#FF8C00', linewidth=2, label='GFM')
    ax1.set_ylabel('Frequency (Hz)', fontsize=14, fontweight='bold')
    ax1.set_title('Grid-Forming (GFM) Frequency',
                  fontsize=16, fontweight='bold', color='#CC6600', pad=15)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(loc='upper right', fontsize=12)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    for spine in ['left', 'bottom']:
        ax1.spines[spine].set_linewidth(2)
        ax1.spines[spine].set_color('#CC6600')

    # GFL 波形 (蓝色)
    ax2.plot(t_window, gfl_window, color='#1E90FF', linewidth=2, label='GFL')
    ax2.set_xlabel('Time (s)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Frequency (Hz)', fontsize=14, fontweight='bold')
    ax2.set_title('Grid-Following (GFL) Frequency',
                  fontsize=16, fontweight='bold', color='#004080', pad=15)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(loc='upper right', fontsize=12)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    for spine in ['left', 'bottom']:
        ax2.spines[spine].set_linewidth(2)
        ax2.spines[spine].set_color('#004080')

    plt.suptitle('GFM and GFL Frequency Waveforms (10-12s Window)',
                 y=0.98, fontsize=18, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    plt.savefig(f"{WAVEFORM_OUTPUT}.svg", dpi=300, bbox_inches='tight')
    plt.savefig(f"{WAVEFORM_OUTPUT}.png", dpi=300, bbox_inches='tight')
    print(f"✓ Generated: {WAVEFORM_OUTPUT}.svg")
    plt.show()


# ================= 5. 主程序 =================

def main():
    # --- 数据生成 ---
    try:
        data = sio.loadmat(DATA_PATH)
        t_all = data['t_graph'].squeeze()
        w = data['w_out']

        # 提取频率
        raw_gfm = w[0, :] / (2 * np.pi)
        raw_gfl = w[10, :] / (2 * np.pi) if w.shape[0] > 10 else w[-1, :] / (2 * np.pi)

        # 截取窗口 (10s-12s)
        mask = (t_all >= 10.0) & (t_all <= 12.0)
        t_window = t_all[mask]
        gfm_window = raw_gfm[mask]
        gfl_window = raw_gfl[mask]

        # 绘制波形图
        plot_waveforms(t_window, gfm_window, gfl_window)

        # 降采样用于递归图
        step = max(1, math.ceil(len(gfm_window) / MAX_PLOT_POINTS))
        sig_gfm = gfm_window[::step]
        sig_gfl = gfl_window[::step]

    except Exception as e:
        print(f"⚠ Using synthetic data for demo... (Error: {e})")
        t = np.linspace(0, 4 * np.pi, MAX_PLOT_POINTS)
        sig_gfm = np.sin(t ** 1.5) + 0.1 * np.sin(5 * t)
        sig_gfl = np.sin(t ** 1.5 + 0.5) + 0.1 * np.cos(4 * t)

        # 生成波形图的合成数据
        t_window = np.linspace(10, 12, MAX_PLOT_POINTS)
        gfm_window = 60 + 0.5 * np.sin(2 * np.pi * 2 * (t_window - 10)) + 0.1 * np.random.randn(MAX_PLOT_POINTS)
        gfl_window = 60 + 0.5 * np.sin(2 * np.pi * 2 * (t_window - 10) + 0.5) + 0.1 * np.random.randn(MAX_PLOT_POINTS)
        plot_waveforms(t_window, gfm_window, gfl_window)

    # 标准化
    norm = lambda x: (x - x.mean()) / (x.std() + 1e-8)

    # 计算矩阵
    R_GFM = get_recurrence_matrix(norm(sig_gfm), 3, 2, 15)
    R_GFL = get_recurrence_matrix(norm(sig_gfl), 3, 2, 15)
    R_CSR = R_GFM * R_GFL

    # --- 绘图布局 ---
    fig = plt.figure(figsize=(16, 5.5))
    gs = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 0.25, 1], wspace=0.1)

    # 辅助绘图函数
    def draw_matrix(ax, mat, cmap, title, border_color):
        ax.imshow(mat, cmap=cmap, origin='lower', interpolation='nearest', aspect='equal')
        ax.set_title(title, fontsize=16, fontweight='bold', color=border_color, pad=15)

        limit = mat.shape[0] - 1
        ax.set_xticks([0, limit])
        ax.set_yticks([0, limit])
        ax.set_xticklabels(["0", "$T$"], fontsize=12, fontweight='bold')
        ax.set_yticklabels(["0", "$T$"], fontsize=12, fontweight='bold')

        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(2.5)

        ax.tick_params(length=0)

    # 1. Plot GFM (现在用橙色系)
    ax1 = plt.subplot(gs[0])
    draw_matrix(ax1, R_GFM, CMAP_GFM, r"$\mathbf{R}^{\mathrm{GFM}}$ (Grid-Forming)", "#CC6600")
    ax1.set_ylabel("Time Index $i$", fontsize=12)
    ax1.text(0.5, -0.15, "Individual State\n(Inverted View)", transform=ax1.transAxes,
             ha='center', va='top', fontsize=11, color='#555555')

    # 2. Plot GFL (现在用蓝色系)
    ax2 = plt.subplot(gs[1])
    draw_matrix(ax2, R_GFL, CMAP_GFL, r"$\mathbf{R}^{\mathrm{GFL}}$ (Grid-Following)", "#004080")
    ax2.set_yticklabels([])
    ax2.text(0.5, -0.15, "Individual State\n(Inverted View)", transform=ax2.transAxes,
             ha='center', va='top', fontsize=11, color='#555555')

    # 3. Math Operator
    ax_mid = plt.subplot(gs[2])
    ax_mid.axis('off')
    ax_mid.text(0.5, 0.6, r"$\bigodot$", fontsize=45, ha='center', va='center')
    ax_mid.text(0.5, 0.4, "Hadamard\nProduct", fontsize=12, ha='center', va='center',
                color='gray', style='italic')

    # 4. Plot CSR (保持紫色)
    ax3 = plt.subplot(gs[3])
    draw_matrix(ax3, R_CSR, CMAP_CSR, r"$\mathbf{R}^{\mathrm{c}}$ (CSR Matrix)", "#6A00A8")
    ax3.set_yticklabels([])
    ax3.text(0.5, -0.15, "Coupled Intersection\n(Standard View)", transform=ax3.transAxes,
             ha='center', va='top', fontsize=11, color='#555555')

    bbox_props = dict(boxstyle="round,pad=0.4", fc="white", ec="#6A00A8", lw=1.5)
    ax3.text(0.95, 0.05, r"$\Gamma_\eta > 1$", transform=ax3.transAxes,
             ha='right', va='bottom', fontsize=12, fontweight='bold', color="#6A00A8", bbox=bbox_props)

    plt.suptitle("Mechanism of Coupled State Recurrence (CSR): From Density to Sparsity",
                 y=0.96, fontsize=18, fontweight='bold')

    plt.savefig(f"{OUTPUT_NAME}.svg", dpi=300, bbox_inches='tight')
    plt.savefig(f"{OUTPUT_NAME}.png", dpi=300, bbox_inches='tight')
    print(f"✓ Generated: {OUTPUT_NAME}.svg")
    plt.show()


if __name__ == "__main__":
    main()