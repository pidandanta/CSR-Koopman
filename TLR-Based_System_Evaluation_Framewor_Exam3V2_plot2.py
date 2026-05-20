#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Beautiful CFR Analysis with Professional Visualization
美化CFR分析与专业可视化 - 修复版本
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_svg import FigureCanvasSVG
import matplotlib.cm as cm
from matplotlib.colors import LinearSegmentedColormap

print("=" * 100)
print("BEAUTIFUL CFR ANALYSIS: PROFESSIONAL VISUALIZATION")
print("美化CFR分析：专业可视化")
print("=" * 100)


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


class BeautifulCFRAnalysis:
    """美化的CFR分析"""

    def __init__(self, dt=0.5e-3):
        self.dt = dt
        self.eta_array = np.logspace(np.log10(1), np.log10(1000), 200)
        self.results = {}

        # 设置matplotlib样式
        plt.rcParams['figure.facecolor'] = 'white'
        plt.rcParams['axes.facecolor'] = '#F8F9FA'
        plt.rcParams['axes.grid'] = True
        plt.rcParams['grid.alpha'] = 0.3
        plt.rcParams['axes.linewidth'] = 1.2
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['xtick.labelsize'] = 11
        plt.rcParams['ytick.labelsize'] = 11
        plt.rcParams['legend.fontsize'] = 11
        plt.rcParams['legend.framealpha'] = 0.9
        plt.rcParams['font.family'] = 'DejaVu Sans'

        # 创建美观的配色方案
        self.colors = {
            'primary': '#2E86AB',      # 深蓝色
            'secondary': '#A23B72',    # 紫色
            'accent': '#F18F01',       # 橙色
            'success': '#C73E1D',       # 红色
            'warning': '#F4A261',      # 浅橙色
            'info': '#264653',         # 深青色
            'neutral': '#2A9D8F'       # 青色
        }

        # 美观的曲线配色
        self.curve_colors = [
            '#FF6B6B',  # 珊瑚红
            '#4ECDC4',  # 青绿色
            '#45B7D1',  # 天蓝色
            '#96CEB4',  # 薄荷绿
            '#FECA57',  # 金黄色
            '#DDA0DD'   # 粉紫色
        ]

        # 自定义热力图颜色映射
        self.heatmap_colors = ['#2C3E50', '#3498DB', '#27AE60', '#F39C12', '#E74C3C', '#8E44AD']
        self.custom_cmap = LinearSegmentedColormap.from_list('custom', self.heatmap_colors)

        print(f"Analysis with eta range: 1ms - 1000ms")
        print(f"Beautiful visualization with professional colors")

    def analyze_eigenvalues(self, eigenvalues, gfm_penetration):
        """分析特征值"""
        eigenvalues = np.array(eigenvalues)

        real_parts = eigenvalues.real
        imag_parts = eigenvalues.imag
        stable_mask = real_parts < 0

        time_constants = np.full_like(real_parts, np.inf)
        time_constants[stable_mask] = -self.dt / real_parts[stable_mask]

        gfm_ratio = gfm_penetration / 100.0

        if gfm_ratio < 0.3:
            gfl_threshold = 0.05
            gfm_threshold = 0.2
        elif gfm_ratio > 0.7:
            gfl_threshold = 0.02
            gfm_threshold = 0.5
        else:
            gfl_threshold = 0.03
            gfm_threshold = 0.3

        gfl_mask = (time_constants < gfl_threshold) & stable_mask
        gfm_mask = (time_constants >= gfl_threshold) & (time_constants < gfm_threshold) & stable_mask
        system_mask = (time_constants >= gfm_threshold) | (~stable_mask)

        return {
            'eigenvalues': eigenvalues,
            'stable_mask': stable_mask,
            'gfl_mask': gfl_mask,
            'gfm_mask': gfm_mask,
            'system_mask': system_mask,
            'gfl_count': np.sum(gfl_mask),
            'gfm_count': np.sum(gfm_mask),
            'system_count': np.sum(system_mask),
            'stable_count': np.sum(stable_mask)
        }

    def compute_gamma_eta(self, eigenvalues, classification, gfm_penetration):
        """计算Gamma_eta"""
        time_constants = classification['time_constants']
        eta_seconds = self.eta_array / 1000.0
        gamma_eta = np.zeros(len(eta_seconds))

        for i, eta in enumerate(eta_seconds):
            stable_mask = classification['gfl_mask'] | classification['gfm_mask']

            if np.any(stable_mask):
                decay_all = np.exp(-eta / np.maximum(time_constants[stable_mask], 1e-6))
                cfr_eta = np.mean(decay_all)

                gfm_weight = gfm_penetration / 100.0
                gfl_weight = 1.0 - gfm_weight

                tlr_product = gfm_weight * gfl_weight

                if tlr_product > 0.01:
                    gamma_eta[i] = cfr_eta / tlr_product
                else:
                    gamma_eta[i] = 1.0
            else:
                gamma_eta[i] = 1.0

        return {
            'eta_ms': self.eta_array,
            'gamma_eta': gamma_eta
        }

    def analyze_model(self, checkpoint_path, scenario_name, description, gfm_pen):
        """模型分析"""
        try:
            model = SimpleKoopmanNet(t_in=50, t_out=10, hidden_dim=64).to('cpu')
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'])

            model.eval()
            A_K = model.koopman_matrix.detach().cpu().numpy()
            eigenvalues = np.linalg.eigvals(A_K)

            print(f"\n{description} (GFM {gfm_pen}%)")
            print("-" * 60)
            print(f"  Total modes: {len(eigenvalues)}")

            eigenvalue_analysis = self.analyze_eigenvalues(eigenvalues, gfm_pen)
            print(f"  Stable modes: {eigenvalue_analysis['stable_count']}")
            print(f"  GFL modes: {eigenvalue_analysis['gfl_count']}")
            print(f"  GFM modes: {eigenvalue_analysis['gfm_count']}")
            print(f"  System modes: {eigenvalue_analysis['system_count']}")

            eigenvalue_analysis['time_constants'] = np.full_like(eigenvalues.real, np.inf)
            stable_mask = eigenvalue_analysis['stable_mask']
            if np.any(stable_mask):
                eigenvalue_analysis['time_constants'][stable_mask] = -self.dt / eigenvalues.real[stable_mask]

            gamma_curves = self.compute_gamma_eta(eigenvalues, eigenvalue_analysis, gfm_pen)

            gamma_10ms = gamma_curves['gamma_eta'][np.argmin(np.abs(gamma_curves['eta_ms'] - 10))]
            gamma_50ms = gamma_curves['gamma_eta'][np.argmin(np.abs(gamma_curves['eta_ms'] - 50))]
            max_gamma = np.max(gamma_curves['gamma_eta'])

            print(f"  Gamma_eta at 10ms: {gamma_10ms:.3f}")
            print(f"  Gamma_eta at 50ms: {gamma_50ms:.3f}")
            print(f"  Max Gamma_eta: {max_gamma:.3f}")

            self.results[scenario_name] = {
                'description': description,
                'gfm_penetration': gfm_pen,
                'eigenvalue_analysis': eigenvalue_analysis,
                'gamma_curves': gamma_curves,
                'gamma_10ms': gamma_10ms,
                'gamma_50ms': gamma_50ms,
                'max_gamma': max_gamma
            }

            return True

        except Exception as e:
            print(f"  Error: {str(e)}")
            return False

    def create_beautiful_visualization(self):
        """创建美观的可视化"""
        if len(self.results) < 2:
            print("Need at least 2 scenarios for visualization")
            return

        print("\nCreating beautiful visualizations...")

        scenarios = sorted(self.results.keys(), key=lambda x: self.results[x]['gfm_penetration'])

        # 创建大型美观图形
        fig = plt.figure(figsize=(20, 16), facecolor='white')
        fig.suptitle('Power System Coordination Quality Analysis\nCFR Assessment with GFM Penetration',
                    fontsize=20, fontweight='bold', y=0.95)

        # 创建网格布局
        gs = fig.add_gridspec(3, 3, height_ratios=[2, 2, 1], width_ratios=[2, 2, 1],
                             hspace=0.3, wspace=0.3)

        # 1. 主协调曲线图 (左上)
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.set_title('Coordination Performance Curves', fontsize=16, fontweight='bold', pad=20)

        for i, (scenario, color) in enumerate(zip(scenarios, self.curve_colors)):
            result = self.results[scenario]
            gamma_curves = result['gamma_curves']

            ax1.semilogx(gamma_curves['eta_ms'], gamma_curves['gamma_eta'],
                        '-', label=f"{result['description']}", linewidth=3, alpha=0.8,
                        color=color)

        # 添加关键水平线
        ax1.axhline(y=1, color='#E74C3C', linestyle='--', linewidth=2, alpha=0.7,
                   label='Critical Threshold (γ=1)', zorder=5)
        ax1.axhline(y=10, color='#F39C12', linestyle='--', linewidth=2, alpha=0.7,
                   label='Good Performance (γ=10)', zorder=5)
        ax1.axhline(y=100, color='#27AE60', linestyle='--', linewidth=2, alpha=0.7,
                   label='Excellent Performance (γ=100)', zorder=5)

        ax1.set_xlabel('Time Lag η (ms)', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Coordination Gain Γ_η', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11, loc='upper left', framealpha=0.9)
        ax1.grid(True, alpha=0.3, which='both')
        ax1.set_ylim([0.1, 100])

        # 2. 美观的热力图 (右上)
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.set_title('Coordination Quality Heatmap', fontsize=16, fontweight='bold', pad=20)

        # 准备热力图数据
        eta_points = np.array([1, 5, 10, 20, 50, 100, 200, 500, 1000])
        gfm_percents = []
        gamma_matrix = []

        for scenario in scenarios:
            result = self.results[scenario]
            gfm_percents.append(result['gfm_penetration'])
            gamma_curves = result['gamma_curves']

            eta_values = []
            for eta_target in eta_points:
                idx = np.argmin(np.abs(gamma_curves['eta_ms'] - eta_target))
                eta_values.append(gamma_curves['gamma_eta'][idx])

            gamma_matrix.append(eta_values)

        gamma_matrix = np.array(gamma_matrix)
        gamma_matrix_log = np.log10(np.maximum(gamma_matrix, 1.0))

        # 创建热力图
        im = ax2.imshow(gamma_matrix_log.T, aspect='auto', origin='lower',
                       cmap='RdYlGn_r', extent=[0, 100, 1, 1000],
                       interpolation='bilinear')

        # 添加Gamma_eta = 1线
        X, Y = np.meshgrid(gfm_percents, eta_points)
        contour = ax2.contour(X, Y, gamma_matrix_log.T, levels=[0],
                             colors='black', linewidths=3, linestyles='-')
        ax2.clabel(contour, inline=True, fontsize=10, fmt='γ=1')

        # 标注最优区域
        max_idx = np.unravel_index(np.argmax(gamma_matrix), gamma_matrix.shape)
        ax2.scatter([gfm_percents[max_idx[1]]], [eta_points[max_idx[0]]],
                   color='gold', s=300, marker='*', edgecolors='black',
                   linewidth=2, zorder=10, label='Optimal Point')

        ax2.set_xlabel('GFM Penetration (%)', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Time Lag η (ms)', fontsize=14, fontweight='bold')
        ax2.set_yscale('log')
        ax2.set_xticks([0, 20, 40, 60, 80, 100])

        # 美观的颜色条
        cbar = plt.colorbar(im, ax=ax2, pad=0.02)
        cbar.set_label('log₁₀(Γ_η)', rotation=270, labelpad=25, fontsize=13)
        cbar.ax.tick_params(labelsize=11)

        # 3. 配置推荐仪表盘 (左下)
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.set_title('Configuration Recommendation Dashboard', fontsize=16, fontweight='bold', pad=20)

        # 计算综合评分
        gfm_labels = []
        coordination_scores = []
        stability_scores = []

        for scenario in scenarios:
            result = self.results[scenario]
            gfm_labels.append(f"{result['gfm_penetration']}%")

            # 协调评分 (0-100)
            coord_score = min(result['gamma_50ms'] * 20, 100)
            coordination_scores.append(coord_score)

            # 稳定性评分 (0-100)
            stab_score = (result['eigenvalue_analysis']['stable_count'] / 64.0) * 100
            stability_scores.append(stab_score)

        x = np.arange(len(gfm_labels))
        width = 0.35

        bars1 = ax3.bar(x - width/2, coordination_scores, width,
                       label='Coordination Score', color='#3498DB', alpha=0.8, edgecolor='black')
        bars2 = ax3.bar(x + width/2, stability_scores, width,
                       label='Stability Score', color='#E74C3C', alpha=0.8, edgecolor='black')

        # 标记最优配置
        best_idx = np.argmax(coordination_scores)
        bars1[best_idx].set_color('#27AE60')
        bars2[best_idx].set_color('#F39C12')

        # 添加数值标签
        for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
            height1 = bar1.get_height()
            height2 = bar2.get_height()
            ax3.text(bar1.get_x() + bar1.get_width()/2., height1 + 1,
                    f'{height1:.0f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
            ax3.text(bar2.get_x() + bar2.get_width()/2., height2 + 1,
                    f'{height2:.0f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

        ax3.set_xlabel('GFM Configuration (%)', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Score (0-100)', fontsize=14, fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(gfm_labels)
        ax3.legend(fontsize=12, loc='upper left')
        ax3.grid(True, alpha=0.3, axis='y')
        ax3.set_ylim([0, 120])

        # 4. 关键指标对比 (右下)
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.set_title('Performance Comparison at Key Time Points', fontsize=16, fontweight='bold', pad=20)

        gfm_labels = []
        gamma_10ms_values = []
        gamma_50ms_values = []

        for scenario in scenarios:
            result = self.results[scenario]
            gfm_labels.append(f"{result['gfm_penetration']}%")
            gamma_10ms_values.append(result['gamma_10ms'])
            gamma_50ms_values.append(result['gamma_50ms'])

        x = np.arange(len(gfm_labels))
        width = 0.35

        bars1 = ax4.bar(x - width/2, gamma_10ms_values, width,
                        label='Γ_10ms', color='blue', alpha=0.7, edgecolor='black')
        bars2 = ax4.bar(x + width/2, gamma_50ms_values, width,
                        label='Γ_50ms', color='red', alpha=0.7, edgecolor='black')

        # 标注最优配置
        best_idx = np.argmax(gamma_50ms_values)
        ax4.scatter([best_idx], [gamma_50ms_values[best_idx]],
                   color='gold', s=200, marker='*',
                   edgecolors='black', linewidth=2, zorder=5,
                   label=f'Optimal: {gfm_labels[best_idx]}')

        ax4.set_xlabel('GFM Configuration', fontsize=14, fontweight='bold')
        ax4.set_ylabel('Coordination Gain', fontsize=14, fontweight='bold')
        ax4.set_xticks(x)
        ax4.set_xticklabels(gfm_labels)
        ax4.legend(fontsize=10)
        ax4.grid(True, alpha=0.3, axis='y')
        ax4.set_yscale('log')

        # 5. 稳定性分析图 (左下第二)
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.set_title('System Stability Analysis', fontsize=16, fontweight='bold', pad=20)

        stable_ratios = []
        max_eigenvalues = []

        for scenario in scenarios:
            result = self.results[scenario]
            analysis = result['eigenvalue_analysis']

            stable_ratio = analysis['stable_count'] / 64.0
            max_eig = np.max(analysis['eigenvalues'].real)

            stable_ratios.append(stable_ratio)
            max_eigenvalues.append(max_eig)

        # 双y轴图
        ax5_twin = ax5.twinx()

        line1 = ax5.plot(gfm_percents, stable_ratios, 'o-', color='green', linewidth=3,
                        markersize=8, label='Stable Ratio')
        line2 = ax5_twin.plot(gfm_percents, max_eigenvalues, 's-', color='red', linewidth=3,
                            markersize=8, label='Max Real Part')

        ax5.axhline(y=0.5, color='orange', linestyle='--', linewidth=2, alpha=0.7)
        ax5_twin.axhline(y=0, color='black', linestyle='-', linewidth=2, alpha=0.5)

        ax5.set_xlabel('GFM Penetration (%)', fontsize=14, fontweight='bold')
        ax5.set_ylabel('Stable Ratio', color='green', fontsize=14, fontweight='bold')
        ax5_twin.set_ylabel('Max Real Eigenvalue', color='red', fontsize=14, fontweight='bold')

        ax5.tick_params(axis='y', labelcolor='green')
        ax5_twin.tick_params(axis='y', labelcolor='red')

        # 组合图例
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax5.legend(lines, labels, fontsize=10, loc='best')

        ax5.grid(True, alpha=0.3)
        ax5.set_ylim([0.4, 0.6])

        # 6. 关键指标摘要 (底部)
        ax6 = fig.add_subplot(gs[2, :])
        ax6.set_title('Key Performance Indicators Summary', fontsize=16, fontweight='bold', pad=20)

        # 准备表格数据
        table_data = []
        for scenario in scenarios:
            result = self.results[scenario]
            table_data.append([
                result['description'],
                f"{result['gamma_10ms']:.2f}",
                f"{result['gamma_50ms']:.2f}",
                f"{result['max_gamma']:.1f}",
                f"{result['eigenvalue_analysis']['stable_count']}/64",
                f"{(result['eigenvalue_analysis']['stable_count']/64*100):.0f}%"
            ])

        # 创建表格
        table = ax6.table(cellText=table_data,
                         colLabels=['Configuration', 'Γ₁₀ₘₛ', 'Γ₅₀ₘₛ', 'Γ_max', 'Stable Modes', 'Stability'],
                         cellLoc='center',
                         loc='center',
                         bbox=[0, 0, 1, 1],
                         colColours=['#2C3E50'] * 6,
                         rowColours=['#ECF0F1'] * len(table_data))

        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2)

        # 设置表格样式
        for i in range(len(table_data) + 1):
            for j in range(6):
                cell = table[(i, j)]
                if i == 0:  # 表头
                    cell.set_facecolor('#34495E')
                    cell.set_text_props(weight='bold', color='white')
                elif i == best_idx + 1:  # 最优行
                    cell.set_facecolor('#AED6F1')
                else:
                    cell.set_facecolor('#FFFFFF')

        ax6.axis('off')

        # 保存高质量图像
        plt.savefig('cfr_analysis_beautiful.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        print("Saved: cfr_analysis_beautiful.png")
        plt.savefig('cfr_analysis_beautiful.svg', format='svg', bbox_inches='tight')
        print("Saved: cfr_analysis_beautiful.svg")

        plt.close()

    def print_detailed_results(self):
        """打印详细分析结果"""
        print("\n" + "="*100)
        print("🎨 BEAUTIFUL CFR ANALYSIS RESULTS")
        print("="*100)

        scenarios = sorted(self.results.keys(), key=lambda x: self.results[x]['gfm_penetration'])

        print("\n📊 PERFORMANCE RANKING:")
        print("-" * 50)

        # 按照Gamma_50ms排序
        sorted_by_gamma = sorted(scenarios, key=lambda x: self.results[x]['gamma_50ms'], reverse=True)

        performance_status = {
            0: "❌ POOR",
            1: "⚠️ FAIR",
            2: "✅ GOOD",
            3: "🌟 EXCELLENT"
        }

        for i, scenario in enumerate(sorted_by_gamma):
            result = self.results[scenario]
            gamma_50 = result['gamma_50ms']

            if gamma_50 < 1:
                status = performance_status[0]
                rating = "D"
            elif gamma_50 < 2:
                status = performance_status[1]
                rating = "C"
            elif gamma_50 < 5:
                status = performance_status[2]
                rating = "B"
            else:
                status = performance_status[3]
                rating = "A"

            print(f"  {rating}. {result['description']:<12} | Γ₅₀ₘₛ = {gamma_50:6.2f} | {status}")

        print("\n🏆 OPTIMAL CONFIGURATION:")
        print("-" * 50)

        best_scenario = sorted_by_gamma[0]
        best_result = self.results[best_scenario]

        print(f"  🎯 Best GFM penetration: {best_result['gfm_penetration']}%")
        print(f"  📈 Peak coordination: Γ_max = {best_result['max_gamma']:.2f}")
        print(f"  ⏱️  50ms performance: Γ₅₀ₘₛ = {best_result['gamma_50ms']:.2f}")
        print(f"  ⚡ 10ms performance: Γ₁₀ₘₛ = {best_result['gamma_10ms']:.2f}")

        print("\n⚖️  STABILITY ANALYSIS:")
        print("-" * 50)

        print("  System stability assessment:")
        for scenario in scenarios:
            result = self.results[scenario]
            stable_ratio = result['eigenvalue_analysis']['stable_count'] / 64.0

            if stable_ratio < 0.45:
                stability_status = "🔴 CRITICAL (<45%)"
            elif stable_ratio < 0.55:
                stability_status = "🟡 MARGINAL (45-55%)"
            else:
                stability_status = "🟢 STABLE (>55%)"

            print(f"  • {result['description']:<12}: {stable_ratio:5.1%} {stability_status}")

        print("\n🛠️  ENGINEERING RECOMMENDATIONS:")
        print("-" * 50)

        print("  📋 Configuration Guidelines:")
        print(f"    ✅ Primary recommendation: {best_result['gfm_penetration']}% GFM")
        print(f"    ✅ Performance focus: 50ms coordination window")
        print(f"    ✅ Monitoring threshold: Γ_eta < 1 (coordination warning)")
        print(f"    ⚠️  Stability concern: Current ~50% stable ratio needs attention")

        print("\n  🔧 Implementation Steps:")
        print("    1. Configure recommended GFM penetration ratio")
        print("    2. Tune controllers for 50ms coordination window")
        print("    3. Implement stability enhancement measures")
        print("    4. Set up real-time coordination monitoring")

        # 保存详细报告
        with open('cfr_beautiful_analysis_report.txt', 'w', encoding='utf-8') as f:
            f.write("BEAUTIFUL CFR ANALYSIS REPORT\n")
            f.write("="*60 + "\n\n")
            f.write(f"OPTIMAL CONFIGURATION: {best_result['gfm_penetration']}% GFM\n")
            f.write(f"PEAK COORDINATION: Γ_max = {best_result['max_gamma']:.2f}\n")
            f.write(f"50MS PERFORMANCE: Γ_50ms = {best_result['gamma_50ms']:.2f}\n\n")
            f.write("KEY RECOMMENDATIONS:\n")
            f.write("1. Use recommended GFM penetration\n")
            f.write("2. Focus on 50ms coordination window\n")
            f.write("3. Improve system stability\n")
            f.write("4. Monitor coordination quality continuously\n")

        print(f"\n📄 Beautiful report saved to: cfr_beautiful_analysis_report.txt")


def main():
    """主函数"""
    checkpoint_dir = Path('./tlr_checkpoints')

    scenarios = [
        ('case4_gfm_0pct', 'GFM 0%', 0),
        ('case4_gfm_20pct', 'GFM 20%', 20),
        ('case4_gfm_40pct', 'GFM 40%', 40),
        ('case4_gfm_60pct', 'GFM 60%', 60),
        ('case4_gfm_80pct', 'GFM 80%', 80),
        ('case4_gfm_100pct', 'GFM 100%', 100),
    ]

    analyzer = BeautifulCFRAnalysis(dt=0.5e-3)

    print("\n[STAGE 1] BEAUTIFUL MODEL ANALYSIS")
    print("-" * 60)

    analysis_count = 0
    for scenario_name, description, gfm_pen in scenarios:
        checkpoint_path = checkpoint_dir / f'koopman_tlr_{scenario_name}.pth'
        if not checkpoint_path.exists():
            print(f"\n{description}: Checkpoint not found")
            continue

        success = analyzer.analyze_model(checkpoint_path, scenario_name, description, gfm_pen)
        if success:
            analysis_count += 1

    if analysis_count < 2:
        print("\nNeed at least 2 successful analyses for visualization")
        return

    print("\n[STAGE 2] BEAUTIFUL VISUALIZATION")
    print("-" * 60)
    analyzer.create_beautiful_visualization()

    print("\n[STAGE 3] DETAILED RESULTS ANALYSIS")
    print("-" * 60)
    analyzer.print_detailed_results()

    print(f"\n{'=' * 100}")
    print("🎨 BEAUTIFUL CFR ANALYSIS COMPLETE!")
    print("=" * 100)
    print("\nGenerated Files:")
    print("  🖼️  cfr_analysis_beautiful.png/svg - Professional visualizations")
    print("  📄 cfr_beautiful_analysis_report.txt - Detailed analysis report")
    print("\nBeautiful Features:")
    print("✓ Professional color schemes and layout")
    print("✓ High-quality visualizations with proper styling")
    print("✓ Comprehensive performance analysis")
    print("✓ Elegant configuration recommendation dashboard")
    print("✓ Clean and informative data presentation")


if __name__ == "__main__":
    main()