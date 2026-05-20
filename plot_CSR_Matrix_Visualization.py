#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication-Grade CSR Visualization (Inverted Contrast Style)
特点：
1. 颜色反转：GFM/GFL 使用[深底亮纹]，CSR 使用[白底深纹]，形成强烈的输入/输出对比。
2. 极简主义：去除多余刻度，强化数学逻辑。
3. 矢量输出：支持 SVG/PDF。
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
plt.rcParams['axes.linewidth'] = 2  # 边框加粗
plt.rcParams['mathtext.fontset'] = 'cm'  # 使用 LaTeX 风格数学字体

# 分辨率控制 (点越多越细腻)
MAX_PLOT_POINTS = 500

# 路径 (请修改为您的实际路径)
DATA_PATH = r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4.mat"
OUTPUT_NAME = "CSR_Inverted_Style"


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
    # 阈值计算 (排除对角线)
    mask = np.ones_like(dmat, dtype=bool)
    np.fill_diagonal(mask, 0)
    eps = np.percentile(dmat[mask], q) if np.any(mask) else 1e-5
    return (dmat <= eps).astype(int)


# ================= 3. 高级配色方案 (反转逻辑) =================

def create_inverted_cmap(bg_color, fg_color):
    """创建反转色图：0 -> 背景色(深), 1 -> 前景色(亮)"""
    return LinearSegmentedColormap.from_list("inv", [bg_color, fg_color], N=2)


def create_standard_cmap(fg_color):
    """创建标准色图：0 -> 白色, 1 -> 前景色(深)"""
    return LinearSegmentedColormap.from_list("std", ["#FFFFFF", fg_color], N=2)


# --- GFM (蓝色系反转) ---
# 背景: 深午夜蓝, 纹理: 亮青白
CMAP_GFM = create_inverted_cmap("#002845", "#00BFFF")

# --- GFL (橙色系反转) ---
# 背景: 深褐色, 纹理: 亮橙黄
CMAP_GFL = create_inverted_cmap("#4A2500", "#FFD700")

# --- CSR (紫色系正向) ---
# 背景: 纯白, 纹理: 深紫
CMAP_CSR = create_standard_cmap("#6A00A8")


# ================= 4. 主程序 =================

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
        gfm_seg = raw_gfm[mask]
        gfl_seg = raw_gfl[mask]

        # 降采样
        step = max(1, math.ceil(len(gfm_seg) / MAX_PLOT_POINTS))
        sig_gfm = gfm_seg[::step]
        sig_gfl = gfl_seg[::step]

    except:
        print("⚠ Using synthetic data for demo...")
        t = np.linspace(0, 4 * np.pi, MAX_PLOT_POINTS)
        # 生成有纹理的 Chirp 信号
        sig_gfm = np.sin(t ** 1.5) + 0.1 * np.sin(5 * t)
        sig_gfl = np.sin(t ** 1.5 + 0.5) + 0.1 * np.cos(4 * t)

    # 标准化
    norm = lambda x: (x - x.mean()) / (x.std() + 1e-8)

    # 计算矩阵
    # 提示：适当调大阈值(q=15)让反转图的亮色纹理更明显
    R_GFM = get_recurrence_matrix(norm(sig_gfm), 3, 2, 15)
    R_GFL = get_recurrence_matrix(norm(sig_gfl), 3, 2, 15)
    R_CSR = R_GFM * R_GFL

    # --- 绘图布局 ---
    fig = plt.figure(figsize=(16, 5.5))
    # 布局: GFM(1) | GFL(1) | Arrow(0.2) | CSR(1)
    gs = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 0.25, 1], wspace=0.1)

    # 辅助绘图函数
    def draw_matrix(ax, mat, cmap, title, border_color):
        ax.imshow(mat, cmap=cmap, origin='lower', interpolation='nearest', aspect='equal')

        # 标题样式
        ax.set_title(title, fontsize=16, fontweight='bold', color=border_color, pad=15)

        # 坐标轴
        limit = mat.shape[0] - 1
        ax.set_xticks([0, limit])
        ax.set_yticks([0, limit])
        ax.set_xticklabels(["0", "$T$"], fontsize=12, fontweight='bold')
        ax.set_yticklabels(["0", "$T$"], fontsize=12, fontweight='bold')

        # 边框着色
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(2.5)

        # 去除刻度线
        ax.tick_params(length=0)

    # 1. Plot GFM (Inverted Blue)
    ax1 = plt.subplot(gs[0])
    draw_matrix(ax1, R_GFM, CMAP_GFM, r"$\mathbf{R}^{\mathrm{GFM}}$ (Grid-Forming)", "#004080")
    ax1.set_ylabel("Time Index $i$", fontsize=12)
    ax1.text(0.5, -0.15, "Individual State\n(Inverted View)", transform=ax1.transAxes,
             ha='center', va='top', fontsize=11, color='#555555')

    # 2. Plot GFL (Inverted Orange)
    ax2 = plt.subplot(gs[1])
    draw_matrix(ax2, R_GFL, CMAP_GFL, r"$\mathbf{R}^{\mathrm{GFL}}$ (Grid-Following)", "#CC6600")
    ax2.set_yticklabels([])  # 隐藏Y轴
    ax2.text(0.5, -0.15, "Individual State\n(Inverted View)", transform=ax2.transAxes,
             ha='center', va='top', fontsize=11, color='#555555')

    # 3. Math Operator
    ax_mid = plt.subplot(gs[2])
    ax_mid.axis('off')
    ax_mid.text(0.5, 0.6, r"$\bigodot$", fontsize=45, ha='center', va='center')
    ax_mid.text(0.5, 0.4, "Hadamard\nProduct", fontsize=12, ha='center', va='center',
                color='gray', style='italic')

    # 4. Plot CSR (Standard Purple)
    ax3 = plt.subplot(gs[3])
    draw_matrix(ax3, R_CSR, CMAP_CSR, r"$\mathbf{R}^{\mathrm{c}}$ (CSR Matrix)", "#6A00A8")
    ax3.set_yticklabels([])

    # 特别标注：强调这是“交集”
    ax3.text(0.5, -0.15, "Coupled Intersection\n(Standard View)", transform=ax3.transAxes,
             ha='center', va='top', fontsize=11, color='#555555')

    # Gain 标注框
    bbox_props = dict(boxstyle="round,pad=0.4", fc="white", ec="#6A00A8", lw=1.5)
    ax3.text(0.95, 0.05, r"$\Gamma_\eta > 1$", transform=ax3.transAxes,
             ha='right', va='bottom', fontsize=12, fontweight='bold', color="#6A00A8", bbox=bbox_props)

    # 全局标题
    plt.suptitle("Mechanism of Coupled State Recurrence (CSR): From Density to Sparsity",
                 y=0.96, fontsize=18, fontweight='bold')

    # 导出
    plt.savefig(f"{OUTPUT_NAME}.svg", dpi=300, bbox_inches='tight')
    plt.savefig(f"{OUTPUT_NAME}.png", dpi=300, bbox_inches='tight')
    print(f"✓ Generated: {OUTPUT_NAME}.svg")
    plt.show()


if __name__ == "__main__":
    main()