#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CSR Decay & Persistence Horizon Visualization
绘制 CSR 指标 C_η 与持久性视界 η 之间的关系
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

# ================= 全局配置 =================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 18
plt.rcParams['axes.linewidth'] = 2.5
plt.rcParams['mathtext.fontset'] = 'cm'

OUTPUT_NAME = "CSR_Decay_Persistence_Horizon"


# ================= 绘图函数 =================

def plot_csr_decay():
    """
    绘制 CSR 衰减曲线
    理论模型: C_η ∝ exp(-α·η)  (指数衰减)
    """

    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 9))

    # 生成数据
    eta_max = 8
    eta = np.linspace(0.1, eta_max, 500)

    # CSR 指标的指数衰减模型
    alpha = 0.5
    C_eta = np.exp(-alpha * eta)

    # 临界点: C_η = 0.5
    eta_crit = -np.log(0.5) / alpha
    C_crit = 0.5

    # 绘制主曲线（深橙色）
    ax.plot(eta, C_eta, color='#FF6600', linewidth=5,
            label=r'$\mathcal{C}_\eta = \exp(-\alpha \cdot \eta)$', zorder=3)

    # 标注临界点
    ax.plot(eta_crit, C_crit, 'o', color='#FF6600',
            markersize=16, markerfacecolor='white',
            markeredgewidth=4, zorder=5)

    # 虚线标注
    ax.plot([0, eta_crit], [C_crit, C_crit], 'k--',
            linewidth=2.5, alpha=0.6, zorder=2)
    ax.plot([eta_crit, eta_crit], [0, C_crit], 'k--',
            linewidth=2.5, alpha=0.6, zorder=2)

    # 文字标注（Y轴左侧）
    ax.text(-0.4, C_crit, r'$\mathcal{C}_\eta$' + '\n' + r'$0.5$',
            fontsize=24, fontweight='bold', ha='right', va='center')

    # 临界点公式标注（移到下方避免遮挡）
    ax.text(eta_crit, -0.15, r'$\eta_{\mathrm{crit}} \approx \frac{\ln 2}{\sigma_{\min}}$',
            fontsize=20, ha='center', va='top', color='#333333')

    # 坐标轴设置
    ax.set_xlim(-0.6, eta_max)
    ax.set_ylim(-0.15, 1.15)

    ax.set_xlabel(r'Persistence Horizon Lag $\eta$',
                  fontsize=24, fontweight='bold', labelpad=15)
    ax.set_ylabel(r'CSR $\mathcal{C}_\eta$ (log scale)',
                  fontsize=24, fontweight='bold', labelpad=15)

    # Y轴刻度（移除原点的0）
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['', '0.25', '0.5', '0.75', '1.0'], fontsize=20, fontweight='bold')

    # X轴刻度（在eta_crit位置添加刻度但不显示标签）
    ax.set_xticks([0, eta_crit, 4, 6, 8])
    ax.set_xticklabels(['0', '', '4', '6', r'$\ln 2$'], fontsize=20, fontweight='bold')

    # 箭头样式的坐标轴
    ax.spines['left'].set_position(('data', 0))
    ax.spines['bottom'].set_position(('data', 0))
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)

    # 添加箭头
    arrow_y = FancyArrowPatch((0, 1.05), (0, 1.18),
                              arrowstyle='->', mutation_scale=35,
                              linewidth=3, color='black', zorder=4)
    ax.add_patch(arrow_y)

    arrow_x = FancyArrowPatch((eta_max, 0), (eta_max + 0.6, 0),
                              arrowstyle='->', mutation_scale=35,
                              linewidth=3, color='black', zorder=4)
    ax.add_patch(arrow_x)

    # 标题（移到右上角，避免遮挡曲线）
    title_text = 'CSR Decay &\nPersistence\nHorizon'
    ax.text(0.88, 0.82, title_text, transform=ax.transAxes,
            fontsize=28, fontweight='bold', ha='left', va='top',
            linespacing=1.2)

    # 添加说明文字（往上移到右侧中部）
    explanation = (r'Exponential decay: $\mathcal{C}_\eta \propto e^{-\alpha \eta}$' + '\n' +
                   r'Critical threshold at $\mathcal{C}_\eta = 0.5$')
    ax.text(0.97, 0.35, explanation, transform=ax.transAxes,
            fontsize=18, ha='right', va='center',
            bbox=dict(boxstyle='round,pad=0.8', facecolor='white',
                      edgecolor='#666666', alpha=0.95, linewidth=2.5))

    # 网格（降低透明度避免干扰）
    ax.grid(True, alpha=0.15, linestyle='--', linewidth=1, zorder=1)
    ax.set_axisbelow(True)

    # 图例（放大字体）
    ax.legend(loc='upper right', fontsize=18, framealpha=0.95,
              edgecolor='gray', fancybox=True)

    plt.tight_layout()

    # 保存
    plt.savefig(f"{OUTPUT_NAME}.svg", dpi=300, bbox_inches='tight')
    plt.savefig(f"{OUTPUT_NAME}.png", dpi=300, bbox_inches='tight')
    print(f"✓ Generated: {OUTPUT_NAME}.svg and .png")
    plt.show()


# ================= 主程序 =================

if __name__ == "__main__":
    plot_csr_decay()