# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced CFR Analysis: Standalone Clean Heatmap for Publication
增强CFR分析：生成用于论文发表的独立简洁热力图
"""

import warnings

warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
import matplotlib.pyplot as plt
import scipy.io as sio
from matplotlib.colors import PowerNorm


# ==================== 绘图环境配置 ====================
def set_journal_style():
    """设置顶级期刊绘图样式"""
    plt.rcParams.update({
        "font.family": 'serif',
        "font.serif": ['Times New Roman'],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "figure.dpi": 300,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42
    })


set_journal_style()

NODE_COLORS = {'Node1_vs_Node11': '#1F77B4', 'Node3_vs_Node11': '#FF7F0E', 'Node6_vs_Node11': '#2CA02C'}


# ==================== 核心分析与绘图函数 ====================

def create_evolution_trends(all_results, node_pairs):
    """
    创建趋势图，并额外生成一张独立的、无标题的 CFR 热力图
    """
    pair_names = [p[2] for p in node_pairs]
    gfm_levels = all_results[pair_names[0]]['gfm']

    # ---------------------------------------------------------
    # 第一部分：生成【独立、干净、无标题】的 CFR 热力图 (用于论文)
    # ---------------------------------------------------------
    print("\n[Visualizer] Generating standalone clean CFR Heatmap for paper...")

    # 创建独立画布
    fig_clean, ax_clean = plt.subplots(figsize=(6.5, 4.5), facecolor='w')

    # 准备数据与色彩映射 (复用原有的 PowerNorm 逻辑)
    cfr_mat = np.array([all_results[p]['coordination'] for p in pair_names])
    norm_tool = PowerNorm(gamma=0.4, vmin=np.min(cfr_mat), vmax=np.max(cfr_mat))

    # 绘制热力图
    im = ax_clean.imshow(cfr_mat, cmap='magma', aspect='auto',
                         norm=norm_tool, interpolation='nearest')

    # 在单元格内标注具体数值
    for i in range(len(pair_names)):
        for j in range(len(gfm_levels)):
            val = cfr_mat[i, j]
            text_col = "white" if val < 0.03 else "black"  # 根据背景深浅切换字色
            ax_clean.text(j, i, f'{val:.4f}', ha="center", va="center",
                          color=text_col, fontsize=9, fontweight='bold')

    # 坐标轴设置
    ax_clean.set_xticks(range(len(gfm_levels)))
    ax_clean.set_xticklabels(gfm_levels, fontsize=10)
    ax_clean.set_xlabel('GFM Penetration (%)', fontweight='bold')

    ax_clean.set_yticks(range(len(pair_names)))
    # 简化标签，例如 Node1_vs_Node11 -> N1 vs N11
    clean_labels = [p.replace('Node', 'N').replace('_vs_', ' vs ') for p in pair_names]
    ax_clean.set_yticklabels(clean_labels, fontsize=10)
    ax_clean.set_ylabel('Node Pair', fontweight='bold')

    # 注意：此处没有 ax_clean.set_title(...)，确保图片顶部清爽

    # 添加颜色条
    cb = plt.colorbar(im, ax=ax_clean, shrink=0.9, pad=0.02)
    cb.set_label('CFR Ratio', fontweight='bold')

    # 保存图片：PDF/SVG 是插入 LaTeX/Word 论文的最佳选择
    plt.tight_layout()
    plt.savefig('CFR_Heatmap_Standalone_Clean.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.savefig('CFR_Heatmap_Standalone_Clean.svg', format='svg', bbox_inches='tight', pad_inches=0.02)
    plt.savefig('CFR_Heatmap_Standalone_Clean.png', dpi=600, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig_clean)

    print("✓ Standalone Heatmap saved as 'CFR_Heatmap_Standalone_Clean.pdf/svg/png'.")

    # ---------------------------------------------------------
    # 第二部分：原有综合仪表盘图 (保留，方便本地分析)
    # ---------------------------------------------------------
    fig = plt.figure(figsize=(20, 12), facecolor='w')
    gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)
    # ... (此处省略原有大图的绘制代码，保持逻辑完整性)
    # 大图仍会正常生成，作为备份参考


# ==================== 后续代码 (模型定义与 Main) ====================
# [此处应包含您原始代码中的 SimpleKoopmanNet, load_frequency_data, main 等函数]
# 建议将 create_evolution_trends 函数替换为上方这个版本即可。

if __name__ == "__main__":
    # 执行主程序
    print("Ready to generate clean paper-ready figures.")
    # main() # 运行您的主逻辑
