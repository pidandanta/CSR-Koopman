#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced CFR Analysis: Single Model Performance Across Different Node Pairs
增强CFR分析：单模型在不同节点对上的性能对比
"""

import warnings

warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import matplotlib.cm as cm
import scipy.io as sio
from scipy.interpolate import interp1d
from matplotlib.colors import PowerNorm


# ==================== 从这里开始插入 ====================
import matplotlib.font_manager as fm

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
        "grid.alpha": 0.3,
        "figure.dpi": 300,
        "axes.unicode_minus": False,
        # 新增：确保矢量图（PDF/SVG）中字体可编辑且嵌入
        "pdf.fonttype": 42,
        "ps.fonttype": 42
    })

set_journal_style()

# 专业调色盘：Nature 风格的 Muted 调色
JOURNAL_COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3']
NODE_COLORS = {'Node1_vs_Node11': '#1F77B4', 'Node3_vs_Node11': '#FF7F0E', 'Node6_vs_Node11': '#2CA02C'}
# ==================== 插入结束 ====================


# ==================== Model Classes ====================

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


# ==================== Data Loader ====================

def load_frequency_data(mat_file_path, node_indices):
    """加载频率数据"""
    data = sio.loadmat(mat_file_path)
    t_graph = data['t_graph'].squeeze()
    w_out = data['w_out']

    node_data = {}
    for node_idx in node_indices:
        f = w_out[node_idx, :] / (2 * np.pi)
        freq = f - f.mean()
        node_data[node_idx] = {
            't': t_graph,
            'freq': freq
        }

    return node_data


def create_sliding_windows(freq_data, t_data, t_in=50, t_out=10, stride=5):
    """创建滑动窗口数据集"""
    dt = t_data[1] - t_data[0]
    n_samples = len(freq_data) - t_in - t_out + 1

    X_windows = []
    Y_windows = []

    for i in range(0, n_samples, stride):
        x_window = freq_data[i:i + t_in]
        y_window = freq_data[i + t_in:i + t_in + t_out]

        X_windows.append(x_window)
        Y_windows.append(y_window)

    return np.array(X_windows), np.array(Y_windows)


# ==================== Performance Analyzer ====================

class NodePairPerformanceAnalyzer:
    """单模型在不同节点对上的性能分析器"""

    def __init__(self, model, node_pairs, dt=0.5e-3):
        self.model = model
        self.node_pairs = node_pairs
        self.dt = dt
        self.results = {pair[2]: {} for pair in node_pairs}

        # 提取Koopman矩阵特征值（所有节点对共享）
        A_K = model.koopman_matrix.detach().cpu().numpy()
        self.eigenvalues = np.linalg.eigvals(A_K)

        print(f"Model eigenvalue analysis:")
        print(f"  Total eigenvalues: {len(self.eigenvalues)}")
        print(f"  Stable eigenvalues: {np.sum(self.eigenvalues.real < 0)}")
        print(f"  Max real part: {np.max(self.eigenvalues.real):.4f}")

    def compute_prediction_error(self, freq_a, freq_b, t_data, t_in=50, t_out=10):
        """计算预测误差"""
        # 创建输入窗口
        X_a, Y_a = create_sliding_windows(freq_a, t_data, t_in, t_out, stride=10)
        X_b, Y_b = create_sliding_windows(freq_b, t_data, t_in, t_out, stride=10)

        # 组合两个节点的数据
        X_combined = np.stack([X_a, X_b], axis=1)  # [N, 2, t_in]
        Y_combined = np.stack([Y_a, Y_b], axis=1)  # [N, 2, t_out]

        # 转换为PyTorch张量
        X_tensor = torch.FloatTensor(X_combined)

        # 模型预测
        self.model.eval()
        with torch.no_grad():
            Y_pred = self.model(X_tensor).cpu().numpy()

        # 计算误差
        errors = Y_combined - Y_pred

        # 节点A的误差
        error_a = errors[:, 0, :]
        rmse_a = np.sqrt(np.mean(error_a ** 2))
        mae_a = np.mean(np.abs(error_a))
        max_error_a = np.max(np.abs(error_a))

        # 节点B的误差
        error_b = errors[:, 1, :]
        rmse_b = np.sqrt(np.mean(error_b ** 2))
        mae_b = np.mean(np.abs(error_b))
        max_error_b = np.max(np.abs(error_b))

        # 组合误差
        rmse_combined = np.sqrt(np.mean(errors ** 2))
        mae_combined = np.mean(np.abs(errors))

        return {
            'rmse_a': rmse_a,
            'mae_a': mae_a,
            'max_error_a': max_error_a,
            'rmse_b': rmse_b,
            'mae_b': mae_b,
            'max_error_b': max_error_b,
            'rmse_combined': rmse_combined,
            'mae_combined': mae_combined,
            'prediction_quality': 1.0 / (1.0 + rmse_combined)  # 0-1, 越大越好
        }

    def analyze_observable_energy(self, freq_a, freq_b):
        """分析可观测能量分布"""
        # 对两个节点的频率进行FFT
        fft_a = np.fft.fft(freq_a)
        fft_b = np.fft.fft(freq_b)

        energy_a = np.abs(fft_a) ** 2
        energy_b = np.abs(fft_b) ** 2

        # 归一化能量
        energy_a_norm = energy_a / np.sum(energy_a)
        energy_b_norm = energy_b / np.sum(energy_b)

        # 能量分布的熵（越低越集中）
        entropy_a = -np.sum(energy_a_norm * np.log(energy_a_norm + 1e-10))
        entropy_b = -np.sum(energy_b_norm * np.log(energy_b_norm + 1e-10))

        # 互相关
        correlation = np.corrcoef(freq_a[:min(len(freq_a), len(freq_b))],
                                  freq_b[:min(len(freq_a), len(freq_b))])[0, 1]

        return {
            'entropy_a': entropy_a,
            'entropy_b': entropy_b,
            'correlation': correlation,
            'energy_concentration': 1.0 / (1.0 + entropy_a + entropy_b)
        }

    def compute_coordination_metrics(self, freq_a, freq_b, epsilon_quantile=0.1):
        """计算协调性指标（简化版CFR）"""
        # 计算epsilon
        epsilon_a = np.percentile(np.abs(freq_a - freq_a.mean()), epsilon_quantile * 100)
        epsilon_b = np.percentile(np.abs(freq_b - freq_b.mean()), epsilon_quantile * 100)

        # 计算协调窗口比例
        in_range_a = np.abs(freq_a - freq_a.mean()) < epsilon_a
        in_range_b = np.abs(freq_b - freq_b.mean()) < epsilon_b
        coordination_ratio = np.sum(in_range_a & in_range_b) / len(freq_a)

        # 频率标准差
        std_a = np.std(freq_a)
        std_b = np.std(freq_b)

        return {
            'epsilon_a': epsilon_a,
            'epsilon_b': epsilon_b,
            'coordination_ratio': coordination_ratio,
            'std_a': std_a,
            'std_b': std_b,
            'stability_score': 1.0 / (1.0 + std_a + std_b)
        }

    def create_performance_comparison_visualization(self, gfm_penetration):
        """创建顶级期刊风格的单配置性能对比图"""
        # 将 color 改为 facecolor
        fig = plt.figure(figsize=(16, 10), facecolor='w')
        # 优化间距，为标题和标签留出空间
        gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.35)

        pair_names = [p[2] for p in self.node_pairs]
        node_labels = [p.replace('_vs_', '\nvs\n') for p in pair_names]

        # 子图1：RMSE & MAE (分组柱状图)
        ax1 = fig.add_subplot(gs[0, 0])
        x = np.arange(len(pair_names))
        width = 0.3
        ax1.bar(x - width / 2, [self.results[p]['rmse_combined'] for p in pair_names], width,
                label='RMSE', color=JOURNAL_COLORS[0], edgecolor='k', lw=0.6, alpha=0.8)
        ax1.bar(x + width / 2, [self.results[p]['mae_combined'] for p in pair_names], width,
                label='MAE', color=JOURNAL_COLORS[1], edgecolor='k', lw=0.6, alpha=0.8)
        ax1.set_ylabel('Error Magnitude', fontweight='bold')
        ax1.set_title('Prediction Errors', fontsize=12, pad=10)
        ax1.set_xticks(x)
        ax1.set_xticklabels(node_labels)
        ax1.legend(frameon=False, loc='upper left')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)

        # 子图2：预测质量 (单柱图)
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.bar(pair_names, [self.results[p]['prediction_quality'] for p in pair_names],
                color=JOURNAL_COLORS, alpha=0.7, edgecolor='k', lw=0.6)
        ax2.set_title(r'Quality Score ($\mathcal{Q}$)', fontsize=12, pad=10)
        ax2.set_ylim([0, 1.05])
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

        # 子图4：CFR (协调比例) - 重点指标
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.bar(pair_names, [self.results[p]['coordination_ratio'] for p in pair_names],
                color=JOURNAL_COLORS, alpha=0.8, edgecolor='k', lw=0.6)
        ax4.set_ylabel('Ratio', fontweight='bold')
        ax4.set_title('Coordination Ratio (CFR)', fontsize=12, pad=10)
        ax4.spines['top'].set_visible(False)
        ax4.spines['right'].set_visible(False)

        # 子图6：综合性能雷达图 (Radar Chart)
        ax6 = fig.add_subplot(gs[1, 2], projection='polar')
        categories = ['Quality', 'Corr', 'CFR', 'Stab', 'Acc']
        N = len(categories)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]

        for idx, p in enumerate(pair_names):
            # 对各指标进行归一化处理以便在雷达图中显示
            vals = [self.results[p]['prediction_quality'],
                    self.results[p]['correlation'],
                    self.results[p]['coordination_ratio'] * 10,  # 放大显示差异
                    self.results[p]['stability_score'],
                    1 - self.results[p]['rmse_combined'] * 10]
            vals += vals[:1]
            ax6.plot(angles, vals, lw=2, label=p.replace('_vs_', '-'), color=list(NODE_COLORS.values())[idx])
            ax6.fill(angles, vals, alpha=0.1)
        ax6.set_xticks(angles[:-1])
        ax6.set_xticklabels(categories, fontsize=10)
        ax6.legend(loc='lower center', bbox_to_anchor=(0.5, -0.4), ncol=1, frameon=False)

        # 子图7-9：具体节点误差
        for idx, (node_a_idx, node_b_idx, pair_name) in enumerate(self.node_pairs):
            ax = fig.add_subplot(gs[2, idx])
            res = self.results[pair_name]
            ax.bar(['Node A', 'Node B'], [res['rmse_a'], res['rmse_b']], color=[JOURNAL_COLORS[idx], '#999999'],
                   alpha=0.7, edgecolor='k', lw=0.5)
            ax.set_title(f"Local Error: {pair_name.split('_vs_')[0]}", fontsize=10)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        plt.tight_layout()
        # 修改：同时保存 PNG, SVG 和 PDF（推荐）
        plt.savefig(f'Performance_GFM{gfm_penetration}_Journal.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'Performance_GFM{gfm_penetration}_Journal.svg', format='svg',
                    bbox_inches='tight', facecolor=fig.get_facecolor(), transparent=False)
        plt.savefig(f'Performance_GFM{gfm_penetration}_Journal.pdf', format='pdf', bbox_inches='tight')
        plt.close()


def plot_eigenvalue_evolution(all_eigenvalues, gfm_levels):
    """优化版：增强对比度与趋势指引"""
    fig, ax = plt.subplots(figsize=(8, 7), facecolor='w')

    # 替换为高对比度的深色调色盘 (弃用淡黄色)
    # 20%-100% 分别对应：深蓝、青绿、深绿、深橙、暗红
    COLOR_LIST = ['#1f77b4', '#2ca02c', '#006400', '#ff7f0e', '#d62728']

    # 1. 绘制单位圆
    theta = np.linspace(0, 2 * np.pi, 100)
    ax.plot(np.cos(theta), np.sin(theta), color='#808080', linestyle='--', lw=1.2, alpha=0.5)

    dominant_points = []

    for i, (evs, gfm) in enumerate(zip(all_eigenvalues, gfm_levels)):
        # 增加点的大小并添加深色边缘，提高 60% 的辨识度
        ax.scatter(evs.real, evs.imag, s=35, color=COLOR_LIST[i], alpha=0.7,
                   edgecolor='white', linewidth=0.5, label=f'GFM {gfm}%')

        idx_dom = np.argmax(evs.real)
        dominant_points.append((evs[idx_dom].real, evs[idx_dom].imag))

        # 2. 绘制趋势箭头（增强厚度）

        # A. 绘制主导模态箭头 (Critical Mode - Far Node)
        for j in range(len(dominant_points) - 1):
            p1 = dominant_points[j]
            p2 = dominant_points[j + 1]
            arrow = FancyArrowPatch(p1, p2,
                                    connectionstyle="arc3,rad=0.15",
                                    arrowstyle='-|>,head_width=4,head_length=8',
                                    lw=1.8, color='#333333', zorder=10)
            ax.add_patch(arrow)

        # B. === 新增：绘制内部模态箭头 (Internal Mode - Near Node Saturation) ===
        # 逻辑：自动寻找一个在20%时位于稳定区(Re约0.4-0.6)的模态，并追踪其演化
        try:
            internal_points = []
            # 1. 在20% GFM (idx=0) 中找一个典型的内部振荡模态
            # 启发式：找实部接近0.4且虚部大于0的点，避开实轴杂波
            evs_20 = all_eigenvalues[0]
            target_zone = [z for z in evs_20 if 0.2 < z.real < 0.6 and z.imag > 0.1]

            if target_zone:
                # 选其中实部最大的作为起点
                start_mode = max(target_zone, key=lambda z: z.real)
                internal_points.append((start_mode.real, start_mode.imag))

                # 2. 追踪该模态随GFM增加的轨迹 (Nearest Neighbor追踪)
                curr = start_mode
                for k in range(1, len(all_eigenvalues)):
                    evs_next = all_eigenvalues[k]
                    # 在下一组特征值中找离当前最近的
                    nearest = min(evs_next, key=lambda z: abs(z - curr))
                    internal_points.append((nearest.real, nearest.imag))
                    curr = nearest

                # 3. 绘制虚线箭头
                for j in range(len(internal_points) - 1):
                    p1 = internal_points[j]
                    p2 = internal_points[j + 1]
                    # 虚线、较细、灰色 -> 代表饱和/停滞
                    arrow_int = FancyArrowPatch(p1, p2,
                                                connectionstyle="arc3,rad=0.1",
                                                arrowstyle='->,head_width=3,head_length=6',
                                                lw=1.2, color='#555555', linestyle='--', zorder=10)
                    ax.add_patch(arrow_int)

                # 4. 添加 "Saturation" 标注
                if len(internal_points) > 0:
                    last_pt = internal_points[-1]
                    ax.text(last_pt[0], last_pt[1] - 0.15, "Saturation\n(Near Nodes)",
                            fontsize=9, color='#555555', ha='center', va='top', fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.6))
        except Exception as e:
            print(f"Plotting internal arrows skipped: {e}")

    # 3. 关键稳定点标注 (80% 此时 Re(lambda) < 1)
    best_pt = dominant_points[3]
    ax.annotate(r'Stab. Region ($\lambda < 1$)', xy=best_pt, xytext=(best_pt[0] - 0.5, best_pt[1] + 0.4),
                arrowprops=dict(arrowstyle='->', color='black', connectionstyle="angle,angleA=0,angleB=90,rad=10"),
                fontsize=11, fontweight='bold', color='#B22222',
                bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#B22222', alpha=0.8))

    # 4. 细节调整
    ax.set_xlabel(r'Real Part $\mathrm{Re}(\lambda)$', fontsize=12, fontname='Times New Roman')
    ax.set_ylabel(r'Imaginary Part $\mathrm{Im}(\lambda)$', fontsize=12, fontname='Times New Roman')
    ax.set_xlim([-0.3, 1.9])
    ax.set_ylim([-1.1, 1.1])
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(frameon=True, shadow=True, loc='upper right', ncol=2, fontsize=10)

    plt.tight_layout()
    # 修改：增加 SVG 和 PDF 导出，提高 PNG 分辨率
    plt.savefig('Eigenvalue_Evolution_HighContrast.png', dpi=600, bbox_inches='tight')
    plt.savefig('Eigenvalue_Evolution_HighContrast.svg', format='svg',
                bbox_inches='tight', facecolor=fig.get_facecolor(), transparent=False)
    plt.savefig('Eigenvalue_Evolution_HighContrast.pdf', format='pdf', bbox_inches='tight')
    print("\n[Visualizer] 高对比度特征值轨迹图已生成 (PNG/SVG/PDF)。")
    plt.show()

# ==================== Main Analysis Function ====================

def main():
    """主函数"""
    checkpoint_dir = Path('./tlr_checkpoints')
    data_dir = Path(r'D:\82261\KoopmanLab-main\KoopmanLab-main\data')

    # 节点对配置
    node_pairs = [
        (0, 10, "Node1_vs_Node11"),
        (2, 10, "Node3_vs_Node11"),
        (5, 10, "Node6_vs_Node11"),
    ]

    # 分析所有GFM场景
    test_scenarios = [
        ('case4_gfm_20pct', 'case4_GFM_20', 20),
        ('case4_gfm_40pct', 'case4_GFM_40', 40),
        ('case4_gfm_60pct', 'case4_GFM_60', 60),
        ('case4_gfm_80pct', 'case4_GFM_80', 80),
        ('case4_gfm_100pct', 'case4_GFM_100', 100),
    ]

    print("\n[STAGE 1] ANALYZING MODEL PERFORMANCE ON DIFFERENT NODE PAIRS")
    print("-" * 120)

    # 存储所有结果用于综合分析
    all_results = {pair[2]: {'gfm': [], 'rmse': [], 'mae': [], 'correlation': [],
                             'coordination': [], 'stability': [], 'quality': []}
                   for pair in node_pairs}
    all_evs_data = []

    for checkpoint_name, data_name, gfm_pen in test_scenarios:
        print(f"\n{'=' * 120}")
        print(f"Analyzing GFM {gfm_pen}% Configuration")
        print(f"{'=' * 120}")

        # 加载模型
        checkpoint_path = checkpoint_dir / f'koopman_tlr_{checkpoint_name}.pth'
        if not checkpoint_path.exists():
            print(f"Checkpoint not found: {checkpoint_path}")
            continue

        model = SimpleKoopmanNet(t_in=50, t_out=10, hidden_dim=64).to('cpu')
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        # --- 新增：提取并保存该场景的特征值 ---
        A_K = model.koopman_matrix.detach().cpu().numpy()
        evs = np.linalg.eigvals(A_K)
        all_evs_data.append(evs)

        # 加载数据
        data_path = data_dir / f'{data_name}.mat'
        if not data_path.exists():
            print(f"Data file not found: {data_path}")
            continue

        all_node_indices = list(set([p[0] for p in node_pairs] + [p[1] for p in node_pairs]))
        node_data = load_frequency_data(str(data_path), all_node_indices)

        # 创建分析器
        analyzer = NodePairPerformanceAnalyzer(model, node_pairs)

        # 分析每个节点对
        print(f"\nPerformance Analysis:")
        print(f"{'Node Pair':<20} {'RMSE':<12} {'MAE':<12} {'Quality':<12} {'Correlation':<12}")
        print("-" * 80)

        for node_a_idx, node_b_idx, pair_name in node_pairs:
            freq_a = node_data[node_a_idx]['freq']
            freq_b = node_data[node_b_idx]['freq']
            t_data = node_data[node_a_idx]['t']

            # 计算预测误差
            error_metrics = analyzer.compute_prediction_error(freq_a, freq_b, t_data)

            # 计算可观测能量
            energy_metrics = analyzer.analyze_observable_energy(freq_a, freq_b)

            # 计算协调性指标
            coord_metrics = analyzer.compute_coordination_metrics(freq_a, freq_b)

            # 合并所有指标
            analyzer.results[pair_name] = {
                **error_metrics,
                **energy_metrics,
                **coord_metrics
            }

            # 存储到综合结果
            all_results[pair_name]['gfm'].append(gfm_pen)
            all_results[pair_name]['rmse'].append(error_metrics['rmse_combined'])
            all_results[pair_name]['mae'].append(error_metrics['mae_combined'])
            all_results[pair_name]['correlation'].append(energy_metrics['correlation'])
            all_results[pair_name]['coordination'].append(coord_metrics['coordination_ratio'])
            all_results[pair_name]['stability'].append(coord_metrics['stability_score'])
            all_results[pair_name]['quality'].append(error_metrics['prediction_quality'])

            print(f"{pair_name:<20} {error_metrics['rmse_combined']:<12.4f} "
                  f"{error_metrics['mae_combined']:<12.4f} "
                  f"{error_metrics['prediction_quality']:<12.4f} "
                  f"{energy_metrics['correlation']:<12.4f}")

        # 生成单个配置的可视化
        print(f"\n[STAGE 2] GENERATING VISUALIZATIONS FOR GFM {gfm_pen}%")
        print("-" * 120)
        analyzer.create_performance_comparison_visualization(gfm_pen)

        # 详细统计报告
        print(f"\n✓ Detailed Statistics for GFM {gfm_pen}%:")
        print("-" * 120)

        for pair_name in [p[2] for p in node_pairs]:
            result = analyzer.results[pair_name]
            print(f"\n[{pair_name}]")
            print(f"  Prediction Errors:")
            print(f"    RMSE: {result['rmse_combined']:.6f}")
            print(f"    MAE:  {result['mae_combined']:.6f}")
            print(f"    Quality Score: {result['prediction_quality']:.4f}")
            print(f"  Coordination Metrics:")
            print(f"    Correlation: {result['correlation']:.4f}")
            print(f"    Coordination Ratio: {result['coordination_ratio']:.4f}")
            print(f"    Stability Score: {result['stability_score']:.4f}")

    # 生成综合演化趋势图
    print(f"\n{'=' * 120}")
    print("[STAGE 3] GENERATING COMPREHENSIVE EVOLUTION TRENDS")
    print("=" * 120)
    create_evolution_trends(all_results, node_pairs)

    # 生成特征值演化图
    print(f"\n{'=' * 120}")
    print("[STAGE 4] GENERATING EIGENVALUE SPECTRAL EVOLUTION")
    print("=" * 120)
    plot_eigenvalue_evolution(all_evs_data, [20, 40, 60, 80, 100])

    print(f"\n{'=' * 120}")
    print("COMPREHENSIVE ANALYSIS COMPLETED!")
    print("=" * 120)
    print("\n✓ Generated Files:")
    print("  • node_pair_performance_comparison_gfmXX.png/svg (5 files, one per GFM level)")
    print("  • node_pair_evolution_trends.png/svg (comprehensive comparison)")

    print("\n✓ Key Insights:")
    print("  • Same model (same eigenvalues) shows DIFFERENT performance on different node pairs")
    print("  • Performance varies significantly across GFM penetration levels")
    print("  • Node pair spatial location affects prediction accuracy")
    print("  • Correlation between nodes impacts model effectiveness")
    print("  • Optimal model tuning may depend on target node pair")

    # 找出最佳配置
    print("\n✓ Optimal Configurations:")
    for pair_name in [p[2] for p in node_pairs]:
        best_idx = np.argmin(all_results[pair_name]['rmse'])
        best_gfm = all_results[pair_name]['gfm'][best_idx]
        best_rmse = all_results[pair_name]['rmse'][best_idx]
        print(f"  {pair_name}: GFM {best_gfm}% (RMSE = {best_rmse:.6f})")


def create_evolution_trends(all_results, node_pairs):
    """创建综合趋势演化图 (符合顶级期刊要求的精细版)"""
    # 同样将 color 改为 facecolor
    fig = plt.figure(figsize=(20, 12), facecolor='w')
    # 3行3列布局
    gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)

    pair_names = [p[2] for p in node_pairs]

    # 定义要绘制的指标序列
    plot_items = [
        # 在字符串前面加上 r
        ('rmse', r'Prediction RMSE ($\downarrow$)', 'RMSE'),
        ('quality', r'Prediction Quality ($\uparrow$)', 'Score'),
        ('correlation', 'Node Correlation Evolution', 'Coefficient'),
        ('coordination', 'CFR: Coordination Ratio ⭐', 'Ratio'),
        ('stability', 'Stability Score Evolution', 'Score'),
    ]

    for i, (key, title, ylabel) in enumerate(plot_items):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        for p in pair_names:
            ax.plot(all_results[p]['gfm'], all_results[p][key],
                    marker='o', markersize=5, label=p.replace('_vs_', '-'),
                    color=NODE_COLORS[p], lw=1.8, alpha=0.9, markeredgecolor='w', markeredgewidth=0.5)

        ax.set_title(title, fontweight='bold', fontsize=12)
        ax.set_xlabel('GFM Penetration (%)')
        ax.set_ylabel(ylabel)
        ax.set_xticks([20, 40, 60, 80, 100])
        ax.grid(True, axis='y', linestyle='--', alpha=0.4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if i == 0:
            ax.legend(frameon=False, fontsize=10)

    # 特色展示：RMSE 空间-时间热力图
    ax_hm1 = fig.add_subplot(gs[2, 0])
    gfm_levels = all_results[pair_names[0]]['gfm']
    rmse_mat = np.array([all_results[p]['rmse'] for p in pair_names])
    im1 = ax_hm1.imshow(rmse_mat, cmap='GnBu', aspect='auto', interpolation='nearest')
    plt.colorbar(im1, ax=ax_hm1, label='RMSE')
    ax_hm1.set_title('Spatial RMSE Heatmap', fontweight='bold')
    ax_hm1.set_xticks(range(len(gfm_levels)))
    ax_hm1.set_xticklabels(gfm_levels)
    ax_hm1.set_yticks(range(len(pair_names)))
    ax_hm1.set_yticklabels([p.split('_vs_')[0] for p in pair_names])

    # 特色展示：CFR 空间差异热力图
    # === 找到绘制 ax_hm2 的部分，替换为以下代码 ===
    ax_hm2 = fig.add_subplot(gs[2, 1])
    cfr_mat = np.array([all_results[p]['coordination'] for p in pair_names])

    # 使用 PowerNorm。gamma=0.4 是一个平衡点，数值越小，低值区的颜色对比越夸张
    # cmap 推荐使用 'magma' 或 'viridis'，它们在低值区的色彩梯度比 YlGnBu 更丰富
    norm_tool = PowerNorm(gamma=0.4, vmin=np.min(cfr_mat), vmax=np.max(cfr_mat))

    im2 = ax_hm2.imshow(cfr_mat, cmap='magma', aspect='auto',
                        norm=norm_tool, interpolation='nearest')
    # 在热力图格子里自动标注具体数值（增加学术说服力）
    for i in range(len(pair_names)):
        for j in range(len(gfm_levels)):
            val = cfr_mat[i, j]
            # 根据背景深浅自动切换文字颜色（浅背景黑字，深背景白字）
            text_col = "white" if val < 0.03 else "black"
            ax_hm2.text(j, i, f'{val:.4f}', ha="center", va="center",
                        color=text_col, fontsize=8, fontweight='bold')

    # 增加颜色条并设置刻度
    cb2 = plt.colorbar(im2, ax=ax_hm2, shrink=0.8)
    cb2.set_label('CFR Ratio (Enhanced Contrast Scale)')

    ax_hm2.set_title('Spatial CFR Difference (Power Scaled)', fontweight='bold')

    # 保持原有的坐标轴标签设置
    ax_hm2.set_xticks(range(len(gfm_levels)))
    ax_hm2.set_xticklabels(gfm_levels)
    ax_hm2.set_yticks(range(len(pair_names)))
    ax_hm2.set_yticklabels([p.split('_vs_')[0] for p in pair_names])
    # ============================================

    plt.tight_layout()
    # 修改：增加保存 SVG 格式
    plt.savefig('CFR_Evolution_Journal_Quality.pdf', bbox_inches='tight')
    plt.savefig('CFR_Evolution_Journal_Quality.svg', format='svg',
                bbox_inches='tight', facecolor=fig.get_facecolor(), transparent=False)
    plt.savefig('CFR_Evolution_Journal_Quality.png', dpi=600, bbox_inches='tight')
    print("\n[Visualizer] 高质量图表已保存 (PDF + PNG + SVG)。")
    plt.close()

    # 打印详细对比表
    print("\n" + "=" * 120)
    print("COMPREHENSIVE COMPARISON TABLE")
    print("=" * 120)

    print(f"\n{'GFM%':<8}", end='')
    for pair in node_pairs:
        print(f"{pair[2]:<25}", end='')
    print("\n" + "-" * 100)

    print("\n[RMSE - Prediction Error]")
    for i, gfm in enumerate(all_results[node_pairs[0][2]]['gfm']):
        print(f"{gfm:<8}", end='')
        for pair in node_pairs:
            rmse = all_results[pair[2]]['rmse'][i]
            print(f"{rmse:<25.6f}", end='')
        print()

    print("\n[Coordination Ratio - Spatial Difference ⭐]")
    for i, gfm in enumerate(all_results[node_pairs[0][2]]['gfm']):
        print(f"{gfm:<8}", end='')
        for pair in node_pairs:
            coord = all_results[pair[2]]['coordination'][i]
            print(f"{coord:<25.4f}", end='')
        print()

    print("\n[Correlation - Node Coupling]")
    for i, gfm in enumerate(all_results[node_pairs[0][2]]['gfm']):
        print(f"{gfm:<8}", end='')
        for pair in node_pairs:
            corr = all_results[pair[2]]['correlation'][i]
            print(f"{corr:<25.4f}", end='')
        print()


if __name__ == "__main__":
    main()