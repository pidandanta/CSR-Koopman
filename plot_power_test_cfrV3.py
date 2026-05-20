#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
3D Gamma折面图生成

展示：
- X轴：时间延迟η（ms）
- Y轴：GFM渗透率（%）
- Z轴：协调增益Γ
- 不同节点对用不同颜色的曲面
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from pathlib import Path

# ==================== 数据 ====================

# 时间延迟（ms）
ETA_MS = [10, 20, 50, 100, 200]

# GFM渗透率（%）
GFM_PERCENTS = [20, 40, 60, 80, 100]

# Γ数据（GFM% × η → Γ）
# 来自实际CFR分析结果
GAMMA_DATA = {
    'Node1_vs_Node11': {  # 远距离节点
        10: [1.0132, 1.0127, 1.0172, 1.0198, 1.0150],
        20: [1.0270, 1.0303, 1.0384, 1.0410, 1.0360],
        50: [1.0734, 1.1008, 1.1098, 1.1129, 1.1070],
        100: [1.0733, 1.0964, 1.1390, 1.1726, 1.1785],
        200: [1.0798, 1.1085, 1.1308, 1.1411, 1.1465],
    },
    'Node3_vs_Node11': {  # 中距离节点
        10: [1.0132, 1.0155, 1.0166, 1.0125, 1.0125],
        20: [1.0270, 1.0366, 1.0376, 1.0275, 1.0258],
        50: [1.0738, 1.1077, 1.1088, 1.0977, 1.0870],
        100: [1.0733, 1.0963, 1.1295, 1.1651, 1.1746],
        200: [1.0798, 1.1084, 1.1208, 1.1231, 1.1237],
    },
    'Node6_vs_Node11': {  # 近距离节点
        10: [1.0207, 1.0207, 1.0207, 1.0207, 1.0207],
        20: [1.0407, 1.0407, 1.0404, 1.0404, 1.0401],
        50: [1.0592, 1.0884, 1.0882, 1.0883, 1.0879],
        100: [1.0523, 1.0594, 1.0853, 1.1160, 1.1298],
        200: [1.0569, 1.0655, 1.0704, 1.0738, 1.0768],
    },
}

NODE_NAMES = {
    'Node1_vs_Node11': 'Far (1-11)',
    'Node3_vs_Node11': 'Mid (3-11)',
    'Node6_vs_Node11': 'Near (6-11)'
}

COLORS = {
    'Node1_vs_Node11': 'viridis',
    'Node3_vs_Node11': 'plasma',
    'Node6_vs_Node11': 'coolwarm'
}

ALPHAS = {
    'Node1_vs_Node11': 0.9,
    'Node3_vs_Node11': 0.7,
    'Node6_vs_Node11': 0.5
}


# ==================== 绘图函数 ====================

def plot_3d_gamma_surfaces(output_dir):
    """绘制3D Gamma折面图"""

    fig = plt.figure(figsize=(16, 12))
    ax = fig.add_subplot(111, projection='3d')

    # 创建网格
    X = np.array(ETA_MS)
    Y = np.array(GFM_PERCENTS)
    X_mesh, Y_mesh = np.meshgrid(X, Y)

    # 绘制每个节点对的曲面
    for node_pair, cmap_name in COLORS.items():
        # 准备Z矩阵（GFM% × η）
        Z = np.array([
            GAMMA_DATA[node_pair][eta]
            for eta in ETA_MS
        ]).T  # 转置使行是GFM%，列是η

        # 绘制曲面
        surf = ax.plot_surface(X_mesh, Y_mesh, Z,
                              cmap=cmap_name,
                              alpha=ALPHAS[node_pair],
                              edgecolor='k',
                              linewidth=0.3,
                              rstride=1,
                              cstride=1)

        # 在曲面上添加数值标签（只在关键点）
        for i, gfm_pct in enumerate(GFM_PERCENTS):
            for j, eta in enumerate(ETA_MS):
                if eta in [50, 100] and gfm_pct in [40, 60, 80]:  # 只标注关键点
                    z_val = Z[i, j]
                    ax.text(eta, gfm_pct, z_val + 0.01,
                           f'{z_val:.3f}',
                           ha='center', va='center',
                           fontsize=6,
                           color='black',
                           weight='bold')

    # 设置坐标轴标签
    ax.set_xlabel(r'Time Delay $\eta$ (ms)', fontsize=14, labelpad=10)
    ax.set_ylabel(r'GFM Penetration (%)', fontsize=14, labelpad=10)
    ax.set_zlabel(r'Coordination Gain $\Gamma_\eta$', fontsize=14, labelpad=10)

    # 设置刻度
    ax.set_xticks(ETA_MS)
    ax.set_yticks(GFM_PERCENTS)
    ax.set_zlim([1.0, 1.2])

    # 设置视角
    ax.view_init(elev=25, azim=45)

    # 标题
    ax.set_title(r'Multi-Scale Coordination Dynamics:' + '\n' + r'$\Gamma_\eta(\eta, \mathrm{GFM}\%)$ Across Node Pairs',
                 fontsize=16, fontweight='bold', pad=20)

    # 添加参考平面
    # Γ=1.05平面（中等协调阈值）
    xx, yy = np.meshgrid(np.linspace(10, 200, 2), np.linspace(20, 100, 2))
    zz = np.ones_like(xx) * 1.05
    ax.plot_surface(xx, yy, zz, alpha=0.1, color='green', shade=False)
    ax.text(10, 20, 1.06, r'$\Gamma=1.05$ (Moderate)',
           fontsize=10, color='green', weight='bold')

    # Γ=1.10平面（强协调阈值）
    zz = np.ones_like(xx) * 1.10
    ax.plot_surface(xx, yy, zz, alpha=0.1, color='red', shade=False)
    ax.text(10, 20, 1.11, r'$\Gamma=1.10$ (Strong)',
           fontsize=10, color='red', weight='bold')

    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='purple', alpha=0.9, edgecolor='k',
              label='Far nodes (1-11)'),
        Patch(facecolor='orange', alpha=0.7, edgecolor='k',
              label='Mid nodes (3-11)'),
        Patch(facecolor='blue', alpha=0.5, edgecolor='k',
              label='Near nodes (6-11)')
    ]
    ax.legend(handles=legend_elements, loc='upper left',
             fontsize=11, framealpha=0.9)

    # 添加颜色条
    mappable = cm.ScalarMappable(cmap=cm.viridis)
    mappable.set_array(np.linspace(1.0, 1.2, 100))
    cbar = fig.colorbar(mappable, ax=ax, pad=0.1, shrink=0.8)
    cbar.set_label(r'$\Gamma$ Value', fontsize=12)

    plt.tight_layout()

    # 保存PNG和SVG
    output_path_png = Path(output_dir) / 'gamma_3d_surfaces_multi_nodes.png'
    output_path_svg = Path(output_dir) / 'gamma_3d_surfaces_multi_nodes.svg'
    plt.savefig(output_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(output_path_svg, format='svg', bbox_inches='tight')
    print(f"✓ 3D折面图已保存: {output_path_png}")
    print(f"✓ 3D折面图已保存: {output_path_svg}")

    plt.close()


def plot_3d_gamma_subplots(output_dir):
    """绘制三个子图，分别展示每个节点对的曲面"""

    fig = plt.figure(figsize=(18, 6))

    for idx, (node_pair, short_name) in enumerate(NODE_NAMES.items()):
        ax = fig.add_subplot(1, 3, idx+1, projection='3d')

        # 创建网格
        X = np.array(ETA_MS)
        Y = np.array(GFM_PERCENTS)
        X_mesh, Y_mesh = np.meshgrid(X, Y)

        # 准备Z矩阵
        Z = np.array([
            GAMMA_DATA[node_pair][eta]
            for eta in ETA_MS
        ]).T

        # 绘制曲面
        surf = ax.plot_surface(X_mesh, Y_mesh, Z,
                              cmap=COLORS[node_pair],
                              alpha=0.85,
                              edgecolor='k',
                              linewidth=0.5,
                              rstride=1,
                              cstride=1)

        # 标注最优点
        max_idx = np.unravel_index(np.argmax(Z), Z.shape)
        max_gfm = GFM_PERCENTS[max_idx[0]]
        max_eta = ETA_MS[max_idx[1]]
        max_gamma = Z[max_idx]

        ax.scatter([max_eta], [max_gfm], [max_gamma],
                  color='red', s=100, marker='*',
                  edgecolor='black', linewidth=1.5,
                  label=f'Max: $\Gamma$={max_gamma:.3f}')

        # 设置坐标轴
        ax.set_xlabel(r'$\eta$ (ms)', fontsize=11)
        ax.set_ylabel('GFM (%)', fontsize=11)
        ax.set_zlabel(r'$\Gamma_\eta$', fontsize=11)
        ax.set_xticks(ETA_MS)
        ax.set_yticks(GFM_PERCENTS)
        ax.set_zlim([1.0, 1.2])

        # 标题
        ax.set_title(f'{short_name}\nMax $\Gamma$={max_gamma:.3f} at {max_gfm}% GFM, $\eta$={max_eta}ms',
                    fontsize=11, fontweight='bold')

        # 视角
        ax.view_init(elev=20, azim=45)

        # 参考线
        ax.plot([10, 200], [20, 100], [1.05, 1.05],
               'g--', linewidth=1, alpha=0.5, label=r'$\Gamma=1.05$')
        ax.plot([10, 200], [20, 100], [1.10, 1.10],
               'r--', linewidth=1, alpha=0.5, label=r'$\Gamma=1.10$')

        ax.legend(fontsize=9, loc='upper left')

    plt.suptitle(r'Coordination Gain $\Gamma_\eta$ vs Time Delay and GFM Penetration',
                fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()

    # 保存PNG和SVG
    output_path_png = Path(output_dir) / 'gamma_3d_surfaces_subplot.png'
    output_path_svg = Path(output_dir) / 'gamma_3d_surfaces_subplot.svg'
    plt.savefig(output_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(output_path_svg, format='svg', bbox_inches='tight')
    print(f"✓ 3D折面子图已保存: {output_path_png}")
    print(f"✓ 3D折面子图已保存: {output_path_svg}")

    plt.close()


# ==================== 主程序 ====================

if __name__ == "__main__":
    OUTPUT_DIR = r"D:\82261\KoopmanLab-main\KoopmanLab-main\results"
    Path(OUTPUT_DIR).mkdir(exist_ok=True)

    print("=" * 80)
    print("3D Gamma折面图生成工具")
    print("=" * 80)
    print("\n生成图表：")
    print("  1. 多节点对比折面图（单个3D图）")
    print("  2. 分节点折面子图（三个3D子图）")
    print("=" * 80)

    plot_3d_gamma_surfaces(OUTPUT_DIR)
    plot_3d_gamma_subplots(OUTPUT_DIR)

    print("\n" + "=" * 80)
    print("所有图表生成完成！")
    print(f"保存位置: {OUTPUT_DIR}")
    print("=" * 80)
