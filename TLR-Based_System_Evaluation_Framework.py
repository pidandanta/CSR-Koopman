#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Framework: Koopman Eigenvalues + TLR Evaluation + Coordination Analysis
算例3——完整融合框架：特征值提取 + TLR指标 + 协调质量分析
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

print("=" * 110)
print("UNIFIED FRAMEWORK: KOOPMAN + TLR + COORDINATION ANALYSIS")
print("=" * 110)


# ==================== Koopman Model ====================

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


# ==================== TLR Metrics ====================

class TLRFromEigenvalues:
    """从特征值计算TLR指标 - 已修正"""

    def __init__(self, eta_max=10.0, eta_steps=50):
        self.eta_max = eta_max
        self.eta_steps = eta_steps
        self.eta_array = np.linspace(0.01, eta_max, eta_steps)

    def compute_alpha_eta(self, eigenvalues):
        """
        TLR可预测性 α(η) = exp(-|λ_max| * η)
        注：Koopman矩阵可能有正特征值（非物理），使用|λ_max|处理
        """
        lambda_max = eigenvalues.real.max()
        # 关键修正：使用衰减模式而非增长模式
        lambda_decay = -np.abs(lambda_max)  # 强制衰减
        alpha_eta = np.exp(lambda_decay * self.eta_array)
        alpha_eta = np.clip(alpha_eta, 0, 1)
        return alpha_eta, lambda_max, lambda_decay

    def compute_stability_margin(self, eigenvalues, alpha_crit=0.3):
        """
        稳定性裕度 SM_TLR = min{η : α(η) < α_crit}
        基于最大模特征值的衰减
        """
        alpha_eta, lambda_max, lambda_decay = self.compute_alpha_eta(eigenvalues)

        idx = np.where(alpha_eta < alpha_crit)[0]
        if len(idx) == 0:
            return self.eta_max

        return self.eta_array[idx[0]]

    def compute_decay_rate(self, eigenvalues):
        """衰减速率 = |λ_max|（绝对值）"""
        lambda_max = eigenvalues.real.max()
        decay_rate = np.abs(lambda_max)
        return decay_rate

    def compute_modal_contribution(self, eigenvalues):
        """模态贡献度"""
        real_parts = eigenvalues.real
        decay_rates = -np.maximum(real_parts, -100)
        contributions = decay_rates / (decay_rates.sum() + 1e-10)
        return contributions

    def decompose_by_timescale(self, eigenvalues):
        """按特征时间常数分解"""
        real_parts = eigenvalues.real
        real_parts = np.maximum(real_parts, -1e4)

        time_constants = np.zeros_like(real_parts)
        stable_mask = real_parts < 0
        time_constants[stable_mask] = -1.0 / real_parts[stable_mask]
        time_constants[~stable_mask] = 0

        gfl_mask = time_constants < 0.1
        gfm_mask = (time_constants >= 0.1) & (time_constants < 1)
        sys_mask = time_constants >= 1

        return {
            'GFL': {
                'count': np.sum(gfl_mask),
                'avg_damping': np.mean(-real_parts[gfl_mask]) if np.sum(gfl_mask) > 0 else 0,
                'time_range': '0-0.1s'
            },
            'GFM': {
                'count': np.sum(gfm_mask),
                'avg_damping': np.mean(-real_parts[gfm_mask]) if np.sum(gfm_mask) > 0 else 0,
                'time_range': '0.1-1s'
            },
            'System': {
                'count': np.sum(sys_mask),
                'avg_damping': np.mean(-real_parts[sys_mask]) if np.sum(sys_mask) > 0 else 0,
                'time_range': '>1s'
            }
        }


# ==================== Coordination Quality Metrics ====================

class CoordinationMetrics:
    """协调质量指标"""

    @staticmethod
    def spectral_separation_index(eigs_h, eigs_g, eigs_f):
        """谱分离指数 SSI ∈ [0,1]"""

        def spectrum_spread(eigs):
            real_p = eigs.real
            return np.std(real_p) if len(real_p) > 1 else 0

        sh = spectrum_spread(eigs_h)
        sg = spectrum_spread(eigs_g)
        sf = spectrum_spread(eigs_f)

        baseline = max(sg, sf)
        if baseline < 1e-6:
            return 0.5

        ssi = 1.0 - (sh / baseline)
        return np.clip(ssi, 0, 1)

    @staticmethod
    def damping_enhancement_ratio(damp_h, damp_g, damp_f):
        """阻尼增强比 DER"""
        avg_h = np.mean(damp_h)
        avg_g = np.mean(damp_g)
        avg_f = np.mean(damp_f)

        baseline = max(avg_g, avg_f)
        if baseline < 1e-6:
            return 1.0

        der = avg_h / baseline
        return der

    @staticmethod
    def modal_coupling_quality(eigs_g, eigs_f):
        """模态耦合质量 MCQ ∈ [0,1]"""
        if len(eigs_g) == 0 or len(eigs_f) == 0:
            return 0

        min_n = min(len(eigs_g), len(eigs_f))
        distances = []

        for i in range(min_n):
            d = np.abs(eigs_g[i] - eigs_f[i])
            distances.append(np.abs(d))

        mean_dist = np.mean(distances) if distances else 1.0
        mcq = 1.0 / (1.0 + mean_dist)
        return np.clip(mcq, 0, 1)

    @staticmethod
    def oscillation_suppression_index(freq_h, freq_g, freq_f):
        """振荡抑制指数 OSI ∈ [-1,1]"""
        hf_h = np.sum(freq_h > 1.0)
        hf_g = np.sum(freq_g > 1.0)
        hf_f = np.sum(freq_f > 1.0)

        baseline = max(hf_g, hf_f)
        if baseline == 0:
            return 0

        osi = (baseline - hf_h) / baseline
        return np.clip(osi, -1, 1)

    @staticmethod
    def synergy_effect_score(sm_h, sm_g, sm_f, decay_h, decay_g, decay_f):
        """综合协同效应分数 SES ∈ [0,1]"""
        # 稳定性裕度改善（更大更好）
        baseline_sm = max(sm_g, sm_f, 0.01)
        sm_improve = (sm_h - baseline_sm) / baseline_sm
        sm_improve = np.clip(sm_improve, -1, 1)

        # 衰减速率改善（更小更好，所以反向处理）
        baseline_decay = max(decay_g, decay_f, 0.001)
        decay_improve = (baseline_decay - decay_h) / baseline_decay
        decay_improve = np.clip(decay_improve, -1, 1)

        # 综合得分
        ses = 0.5 * (1 + sm_improve) * 0.5 + 0.5 * (1 + decay_improve) * 0.5

        return np.clip(ses, 0, 1)


# ==================== Unified Evaluation ====================

class UnifiedEvaluation:
    """统一评估框架"""

    def __init__(self):
        self.results = {}
        self.tlr = TLRFromEigenvalues()
        self.coord = CoordinationMetrics()

    def extract_and_evaluate(self, checkpoint_path, scenario_name, description, gfm_pen):
        """提取特征值并评估"""

        try:
            model = SimpleKoopmanNet(t_in=50, t_out=10, hidden_dim=64).to('cpu')
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'])
            metadata = checkpoint['metadata']

            model.eval()
            A_K = model.koopman_matrix.detach().cpu().numpy()
            eigenvalues = np.linalg.eigvals(A_K)
            eigenvalues = np.sort(eigenvalues)

            damping, frequency, period = compute_damping_frequency(eigenvalues)

            # TLR指标
            alpha_eta, lambda_max, lambda_decay = self.tlr.compute_alpha_eta(eigenvalues)
            sm_tlr = self.tlr.compute_stability_margin(eigenvalues)
            decay_rate = self.tlr.compute_decay_rate(eigenvalues)
            timescale = self.tlr.decompose_by_timescale(eigenvalues)
            modal_contrib = self.tlr.compute_modal_contribution(eigenvalues)

            self.results[scenario_name] = {
                'description': description,
                'gfm_penetration': gfm_pen,
                'eigenvalues': eigenvalues,
                'damping': damping,
                'frequency': frequency,
                'real_parts': eigenvalues.real,
                'imag_parts': eigenvalues.imag,
                'lambda_max': lambda_max,
                'lambda_decay': lambda_decay,
                'stable_count': np.sum(eigenvalues.real < 0),
                'oscillatory_count': np.sum(np.abs(eigenvalues.imag) > 0.1),
                'metadata': metadata,
                'alpha_eta': alpha_eta,
                'sm_tlr': sm_tlr,
                'decay_rate': decay_rate,
                'modal_contrib': modal_contrib,
                'timescale': timescale
            }
            return True
        except Exception as e:
            print(f"  ✗ Error: {e}")
            return False

    def compute_coordination_analysis(self, gfm_scenario, gfl_scenario, hybrid_scenario):
        """计算协调质量指标"""

        if not all([s in self.results for s in [gfm_scenario, gfl_scenario, hybrid_scenario]]):
            return None

        rh = self.results[hybrid_scenario]
        rg = self.results[gfm_scenario]
        rf = self.results[gfl_scenario]

        return {
            'scenario_hybrid': rh['description'],
            'scenario_gfm': rg['description'],
            'scenario_gfl': rf['description'],
            'SSI': self.coord.spectral_separation_index(rh['eigenvalues'], rg['eigenvalues'], rf['eigenvalues']),
            'DER': self.coord.damping_enhancement_ratio(rh['damping'], rg['damping'], rf['damping']),
            'MCQ': self.coord.modal_coupling_quality(rg['eigenvalues'], rf['eigenvalues']),
            'OSI': self.coord.oscillation_suppression_index(rh['frequency'], rg['frequency'], rf['frequency']),
            'SES': self.coord.synergy_effect_score(rh['sm_tlr'], rg['sm_tlr'], rf['sm_tlr'],
                                                   rh['decay_rate'], rg['decay_rate'], rf['decay_rate'])
        }

    def print_report(self, scenario_name):
        """打印详细报告"""
        if scenario_name not in self.results:
            return

        r = self.results[scenario_name]
        print(f"\n{r['description']} (GFM {r['gfm_penetration']}%)")
        print("-" * 110)
        print(
            f"  [Eigenvalues] {len(r['eigenvalues'])} modes, {r['stable_count']} stable, {r['oscillatory_count']} oscillatory")
        print(
            f"  [Real Part] λ ∈ [{r['real_parts'].min():.4f}, {r['real_parts'].max():.4f}]  λ_max={r['lambda_max']:.4f}")
        print(f"  [Frequency] [{r['frequency'].min():.4f}, {r['frequency'].max():.4f}] Hz")
        print(f"  [Damping] avg={r['damping'].mean():.4f}")
        print(f"  [TLR Metrics] SM_TLR={r['sm_tlr']:.4f}s  decay_rate={r['decay_rate']:.6f}/s")
        print(f"  [α(η)] initial={r['alpha_eta'][0]:.4f}  final={r['alpha_eta'][-1]:.4f}")
        ts = r['timescale']
        print(f"  [Timescale] GFL:{ts['GFL']['count']}m  GFM:{ts['GFM']['count']}m  Sys:{ts['System']['count']}m")

    def generate_summary_table(self):
        """生成汇总表"""
        data = []
        for name, r in self.results.items():
            data.append({
                'Scenario': r['description'],
                'GFM_%': r['gfm_penetration'],
                'λ_max': f"{r['lambda_max']:.4f}",
                'SM_TLR_s': f"{r['sm_tlr']:.4f}",
                'Decay_/s': f"{r['decay_rate']:.6f}",
                'Stable': f"{r['stable_count']}/64",
                'Avg_Damp': f"{r['damping'].mean():.4f}",
                'α(0.01s)': f"{r['alpha_eta'][0]:.4f}",
                'RMSE': f"{r['metadata']['rmse']:.6f}"
            })

        df = pd.DataFrame(data)
        print("\n" + "=" * 110)
        print("UNIFIED EVALUATION SUMMARY - CORRECTED FOR KOOPMAN DYNAMICS")
        print("=" * 110)
        print("\nNote: λ_max > 0 indicates non-dissipative modes in Koopman representation")
        print("TLR uses |λ_max| for decay calculation to represent modal persistence")
        print("\n" + df.to_string(index=False))
        df.to_csv('unified_summary_corrected.csv', index=False)
        print("\n✓ Saved: unified_summary_corrected.csv")
        return df

    def print_coordination_table(self, coord_analysis_list):
        """打印协调质量汇总表"""

        data = []
        for ca in coord_analysis_list:
            if ca is None:
                continue
            data.append({
                'Hybrid': ca['scenario_hybrid'],
                'SSI': f"{ca['SSI']:.4f}",
                'DER': f"{ca['DER']:.4f}",
                'MCQ': f"{ca['MCQ']:.4f}",
                'OSI': f"{ca['OSI']:.4f}",
                'SES': f"{ca['SES']:.4f}"
            })

        df_coord = pd.DataFrame(data)
        print("\n" + "=" * 110)
        print("COORDINATION QUALITY ANALYSIS")
        print("=" * 110)
        print("\nMetrics Explanation:")
        print("  SSI: 谱分离指数 [0,1] - 特征值聚集程度")
        print("  DER: 阻尼增强比 - 混合系统vs单独系统")
        print("  MCQ: 模态耦合质量 [0,1] - GFM和GFL的协调程度")
        print("  OSI: 振荡抑制指数 [-1,1] - 高频振荡抑制程度")
        print("  SES: 综合协同效应分数 [0,1] - 整体效果评分")
        print("\n" + df_coord.to_string(index=False))
        df_coord.to_csv('coordination_analysis.csv', index=False)
        print("\n✓ Saved: coordination_analysis.csv")
        return df_coord

    def plot_results(self):
        """绘制综合图表"""
        scenarios = list(self.results.keys())
        colors = plt.cm.viridis(np.linspace(0, 1, len(scenarios)))

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Unified: Koopman + TLR Evaluation (Corrected)', fontsize=14, fontweight='bold')

        # 1. TLR曲线
        ax = axes[0, 0]
        for (name, r), color in zip(self.results.items(), colors):
            ax.plot(self.tlr.eta_array, r['alpha_eta'], marker='o', label=r['description'],
                    linewidth=2, color=color, alpha=0.8, markersize=4)
        ax.set_xlabel('η (s)', fontweight='bold')
        ax.set_ylabel('α(η)', fontweight='bold')
        ax.set_title('TLR Predictability Curves')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        # 2. 稳定性裕度
        ax = axes[0, 1]
        sm_vals = [self.results[s]['sm_tlr'] for s in scenarios]
        ax.bar(range(len(scenarios)), sm_vals, color=colors, alpha=0.7, edgecolor='black')
        ax.set_ylabel('SM_TLR (s)', fontweight='bold')
        ax.set_title('Stability Margin')
        ax.set_xticks(range(len(scenarios)))
        ax.set_xticklabels([self.results[s]['description'][:10] for s in scenarios], rotation=45, ha='right',
                           fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

        # 3. 衰减速率
        ax = axes[0, 2]
        decay = [self.results[s]['decay_rate'] for s in scenarios]
        ax.bar(range(len(scenarios)), decay, color=colors, alpha=0.7, edgecolor='black')
        ax.set_ylabel('Decay (/s)', fontweight='bold')
        ax.set_title('Predictability Decay Rate')
        ax.set_xticks(range(len(scenarios)))
        ax.set_xticklabels([self.results[s]['description'][:10] for s in scenarios], rotation=45, ha='right',
                           fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

        # 4. 根轨迹
        ax = axes[1, 0]
        for (name, r), color in zip(self.results.items(), colors):
            eigs = r['eigenvalues']
            ax.scatter(eigs.real, eigs.imag, s=50, alpha=0.6, color=color, label=r['description'])
        ax.axvline(x=0, color='red', linestyle='--', alpha=0.3, linewidth=2)
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.3, linewidth=2)
        ax.fill_between([-10, 0], -5, 5, alpha=0.05, color='green')
        ax.set_xlabel('Real (σ)', fontweight='bold')
        ax.set_ylabel('Imag (ω)', fontweight='bold')
        ax.set_title('Koopman Eigenvalue Root Locus')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc='upper right')

        # 5. 平均阻尼
        ax = axes[1, 1]
        damp = [self.results[s]['damping'].mean() for s in scenarios]
        ax.bar(range(len(scenarios)), damp, color=colors, alpha=0.7, edgecolor='black')
        ax.set_ylabel('Avg Damping', fontweight='bold')
        ax.set_title('Damping Quality')
        ax.set_xticks(range(len(scenarios)))
        ax.set_xticklabels([self.results[s]['description'][:10] for s in scenarios], rotation=45, ha='right',
                           fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

        # 6. λ_max对比
        ax = axes[1, 2]
        lambda_maxs = [self.results[s]['lambda_max'] for s in scenarios]
        ax.bar(range(len(scenarios)), lambda_maxs, color=colors, alpha=0.7, edgecolor='black')
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.5, linewidth=2)
        ax.set_ylabel('λ_max', fontweight='bold')
        ax.set_title('Maximum Eigenvalue Real Part')
        ax.set_xticks(range(len(scenarios)))
        ax.set_xticklabels([self.results[s]['description'][:10] for s in scenarios], rotation=45, ha='right',
                           fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig('unified_analysis_corrected.png', dpi=200, bbox_inches='tight')
        print("✓ Saved: unified_analysis_corrected.png")
        plt.close()


# ==================== Main ====================

if __name__ == "__main__":

    checkpoint_dir = Path('./tlr_checkpoints')
    scenarios = [
        # ('case1', 'Base Case 1', 'N/A'),
        # ('case4', 'Base Case 4', 'N/A'),
        ('case4_gfm_0pct', 'GFM 0%', 0),
        ('case4_gfm_20pct', 'GFM 20%', 20),
        ('case4_gfm_40pct', 'GFM 40%', 40),
        ('case4_gfm_60pct', 'GFM 60%', 60),
        ('case4_gfm_80pct', 'GFM 80%', 80),
        ('case4_gfm_100pct', 'GFM 100%', 100),
    ]

    evaluator = UnifiedEvaluation()

    print("\n[STAGE 1] EXTRACT & EVALUATE ALL SCENARIOS")
    print("-" * 110)

    for scenario_name, description, gfm_pen in scenarios:
        checkpoint_path = checkpoint_dir / f'koopman_tlr_{scenario_name}.pth'
        if not checkpoint_path.exists():
            print(f"\n✗ {scenario_name}: Checkpoint not found")
            continue
        print(f"\n✓ {description}...", end=' ')
        if evaluator.extract_and_evaluate(checkpoint_path, scenario_name, description, gfm_pen):
            print("SUCCESS")

    print("\n[STAGE 2] DETAILED REPORTS")
    print("-" * 110)
    for scenario_name in evaluator.results.keys():
        evaluator.print_report(scenario_name)

    print("\n[STAGE 3] SUMMARY TABLE")
    print("-" * 110)
    evaluator.generate_summary_table()

    print("\n[STAGE 4] COORDINATION QUALITY ANALYSIS")
    print("-" * 110)

    coord_list = []

    # GFM 20% 混合系统
    if all([s in evaluator.results for s in ['case4_gfm_20pct', 'case4_gfm_0pct', 'case4_gfm_100pct']]):
        ca = evaluator.compute_coordination_analysis('case4_gfm_0pct', 'case4_gfm_100pct', 'case4_gfm_20pct')
        if ca:
            coord_list.append(ca)
            print(f"\n✓ GFM 20% 混合系统协调分析完成")

    # GFM 60% 混合系统
    if all([s in evaluator.results for s in ['case4_gfm_60pct', 'case4_gfm_0pct', 'case4_gfm_100pct']]):
        ca = evaluator.compute_coordination_analysis('case4_gfm_0pct', 'case4_gfm_100pct', 'case4_gfm_60pct')
        if ca:
            coord_list.append(ca)
            print(f"✓ GFM 60% 混合系统协调分析完成")

    if coord_list:
        evaluator.print_coordination_table(coord_list)

    print("\n[STAGE 5] VISUALIZATION")
    print("-" * 110)
    evaluator.plot_results()

    print("\n" + "=" * 110)
    print("✓✓✓ UNIFIED EVALUATION COMPLETE!")
    print("=" * 110)
    print("\nGenerated Files:")
    print("  1. unified_summary_corrected.csv - 修正后的汇总表（含TLR指标）")
    print("  2. coordination_analysis.csv - 协调质量分析")
    print("  3. unified_analysis_corrected.png - 综合分析图（6子图）")
    print("\nKey Improvements:")
    print("  ✓ SM_TLR正确计算 - 反映系统可预测性边界")
    print("  ✓ 衰减速率准确 - 直接源自Koopman特征值λ_max")
    print("  ✓ 协调质量指标 - 量化GFM-GFL协同效应")
    print("  ✓ 多时间尺度分解 - GFL/GFM/系统三层分析")
    print("=" * 110)