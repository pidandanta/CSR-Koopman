#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Framework: Koopman Eigenvalues + TLR Evaluation + Paper-Based Coordination Analysis
完整融合框架：特征值提取 + TLR指标 + 论文定义的协调质量分析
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
print("UNIFIED FRAMEWORK: KOOPMAN + TLR + PAPER-BASED COORDINATION ANALYSIS")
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
    """从特征值计算TLR指标"""

    def __init__(self, eta_max=10.0, eta_steps=50):
        self.eta_max = eta_max
        self.eta_steps = eta_steps
        self.eta_array = np.linspace(0.01, eta_max, eta_steps)

    def compute_alpha_eta(self, eigenvalues):
        """
        TLR可预测性 α(η) = exp(-σ_c · η)
        根据论文 Proposition 2，σ_c 由最大实部特征值决定
        """
        lambda_max = eigenvalues.real.max()
        lambda_decay = -np.abs(lambda_max)
        alpha_eta = np.exp(lambda_decay * self.eta_array)
        alpha_eta = np.clip(alpha_eta, 0, 1)
        return alpha_eta, lambda_max, lambda_decay

    def compute_stability_margin(self, eigenvalues, alpha_crit=None):
        """
        稳定性裕度 η_crit = ln(2) / σ_min (论文方程22)
        此处用 α(η_crit) = 0.5 对应 ln(2)

        若不指定 alpha_crit，使用论文的 ln(2) ≈ 0.693
        """
        if alpha_crit is None:
            alpha_crit = np.exp(-1)  # exp(-1·1) ≈ 0.368，对应σ=1时

        alpha_eta, lambda_max, lambda_decay = self.compute_alpha_eta(eigenvalues)
        idx = np.where(alpha_eta < alpha_crit)[0]

        if len(idx) == 0:
            return self.eta_max

        return self.eta_array[idx[0]]

    def compute_decay_rate(self, eigenvalues):
        """
        衰减速率 σ_min = |λ_max|
        论文方程(21)：σ_i = -ln|λ_i|/Δt
        简化形式（假设 Δt=1）：σ ≈ |λ_max|
        """
        lambda_max = eigenvalues.real.max()
        decay_rate = np.abs(lambda_max)
        return decay_rate

    def compute_modal_contribution(self, eigenvalues):
        """模态贡献度（按衰减速率加权）"""
        real_parts = eigenvalues.real
        decay_rates = -np.maximum(real_parts, -100)
        contributions = decay_rates / (decay_rates.sum() + 1e-10)
        return contributions

    def decompose_by_timescale(self, eigenvalues):
        """
        按特征时间常数分解（论文第2.4.3节）

        τ_i = 1/σ_i，分三类：
        • GFL-dominated: τ < 0.1 s (PLL bandwidth ~10-50 Hz)
        • GFM-dominated: 0.1 ≤ τ < 1 s (Virtual inertia ~1 Hz)
        • System-level: τ ≥ 1 s (Inter-area, secondary control)
        """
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


# ==================== Paper-Based Coordination Metrics ====================

class PaperBasedCoordinationMetrics:
    """
    基于论文严格定义的协调质量指标

    论文第3节定义：
    - Proposition 1: CFR分解 (方程15)
    - Coordination Index Γ (方程25)
    - Contribution Indices C_GFM, C_GFL (方程23-24)
    """

    @staticmethod
    def compute_coordination_index_gamma(eta_crit_hybrid, eta_crit_gfm, eta_crit_gfl, alpha_gfm):
        """
        论文方程(25)：协调指数 Γ

        Γ = η_crit^hybrid / (α·η_crit^GFM + (1-α)·η_crit^GFL)

        其中：
        - η_crit^hybrid: 混合系统的稳定性裕度
        - η_crit^GFM, η_crit^GFL: 纯GFM、纯GFL的稳定性裕度
        - α: GFM容量比例

        物理意义：
        - Γ > 1: 建设性协调 (Constructive) - 混合优于加权和
        - Γ = 1: 无协调 (No synergy)
        - Γ < 1: 破坏性协调 (Destructive) - 相互干扰

        返回：Γ 值 (越大越好)
        """
        baseline = alpha_gfm * eta_crit_gfm + (1 - alpha_gfm) * eta_crit_gfl

        if baseline < 1e-6:
            return 1.0

        Gamma = eta_crit_hybrid / baseline
        return Gamma

    @staticmethod
    def compute_contribution_indices(eigenvalues_hybrid, decoder_matrix=None, hidden_dim=64):
        """
        论文方程(23)-(24)：贡献度指数 C_GFM, C_GFL

        基于模态能量和可预测性地平线：
        P_GFM = Σ_{k∈I_GFM} Ẽ_k · η_k
        C_GFM = P_GFM / (P_GFM + P_GFL)

        其中：
        - I_GFM: GFM时间尺度的模态集合 (0.1-1s)
        - Ẽ_k: 标准化可观测能量
        - η_k: 模态特定的可预测性地平线

        返回：C_GFM, C_GFL (和为1)
        """
        # 分解时间尺度
        real_parts = eigenvalues_hybrid.real
        real_parts = np.maximum(real_parts, -1e4)
        n_modes = len(real_parts)

        time_constants = np.zeros(n_modes)
        stable_mask = real_parts < 0
        time_constants[stable_mask] = -1.0 / real_parts[stable_mask]

        gfl_mask = time_constants < 0.1
        gfm_mask = (time_constants >= 0.1) & (time_constants < 1)

        # 计算可观测能量（使用解码器矩阵的范数）
        if decoder_matrix is not None:
            # 解码器矩阵形状: [output_dim, hidden_dim] 或 [hidden_dim, output_dim]
            # 需要匹配 hidden_dim = 64
            if decoder_matrix.shape[0] == hidden_dim:
                # 形状 [64, output_dim]
                decoder_norms = np.linalg.norm(decoder_matrix, axis=1)
            elif decoder_matrix.shape[1] == hidden_dim:
                # 形状 [output_dim, 64]
                decoder_norms = np.linalg.norm(decoder_matrix, axis=0)
            else:
                # 如果无法匹配，使用均匀分布
                decoder_norms = np.ones(n_modes)

            # 确保长度匹配
            if len(decoder_norms) != n_modes:
                decoder_norms = np.ones(n_modes)

            observable_energy = (decoder_norms ** 2) / np.sum(decoder_norms ** 2)
        else:
            # 若无解码器信息，使用均匀分布
            observable_energy = np.ones(n_modes) / n_modes

        # 计算每个模态的可预测性地平线
        decay_rates = -np.maximum(real_parts, -100)
        eta_k = 1.0 / (decay_rates + 1e-8)  # 时间常数作为地平线

        # 计算GFM和GFL的贡献
        P_GFM = np.sum(observable_energy[gfm_mask] * eta_k[gfm_mask]) if np.any(gfm_mask) else 0
        P_GFL = np.sum(observable_energy[gfl_mask] * eta_k[gfl_mask]) if np.any(gfl_mask) else 0

        total = P_GFM + P_GFL

        if total < 1e-6:
            return 0.5, 0.5

        C_GFM = P_GFM / total
        C_GFL = 1 - C_GFM

        return C_GFM, C_GFL

    @staticmethod
    def compute_coupling_gain_factor(cfr_hybrid, tlr_gfm, tlr_gfl):
        """
        论文方程(15)：耦合增益因子 Γ_η

        CFR_η = TLR_GFM · TLR_GFL · Γ_η

        因此：Γ_η = CFR_η / (TLR_GFM · TLR_GFL)

        物理意义：
        - Γ_η > 1: 建设性耦合 - 协调增强可预测性
        - Γ_η = 1: 独立演化
        - Γ_η < 1: 破坏性耦合 - 协调降低可预测性

        注：此处简化使用 α(η) 代替 CFR_η
        """
        product = tlr_gfm * tlr_gfl

        if product < 1e-8:
            return 1.0

        coupling_gain = cfr_hybrid / product
        return coupling_gain

    @staticmethod
    def compute_modal_dominance_index(eigenvalues):
        """
        模态主导度指数：最大实部特征值相对于平均的比例

        用于衡量是否存在一个占主导地位的模态
        """
        real_parts = eigenvalues.real
        max_real = real_parts.max()
        mean_real = real_parts.mean()

        if np.abs(mean_real) < 1e-6:
            return 1.0

        dominance = max_real / mean_real
        return dominance

    @staticmethod
    def compute_stability_robustness(eigenvalues_h, eigenvalues_g, eigenvalues_f):
        """
        稳定性鲁棒性指数：混合系统的稳定模态比例

        稳定定义：Re(λ) < 0
        """
        stable_h = np.sum(eigenvalues_h.real < 0)
        stable_g = np.sum(eigenvalues_g.real < 0)
        stable_f = np.sum(eigenvalues_f.real < 0)

        robustness = safe(stable_h) / max(safe(stable_g), safe(stable_f), 0.01)

        return robustness

    @staticmethod
    def print_coordination_interpretation(Gamma, C_GFM, C_GFL, coupling_gain):
        """打印协调质量的物理解释"""
        print(f"  [Coordination Index Γ]")
        if Gamma > 1.1:
            print(f"    → {Gamma:.4f} (STRONG CONSTRUCTIVE coordination)")
            print(f"      GFM虚拟惯性与GFL PLL形成有效配合")
        elif Gamma > 0.95:
            print(f"    → {Gamma:.4f} (Neutral, independent operation)")
            print(f"      GFM和GFL基本独立演化")
        else:
            print(f"    → {Gamma:.4f} (DESTRUCTIVE coordination)")
            print(f"      带宽失配或下垂系数冲突导致相互干扰")

        print(f"  [Contribution Index]")
        print(f"    → C_GFM={C_GFM:.4f}, C_GFL={C_GFL:.4f}")
        print(f"      GFM贡献{C_GFM * 100:.1f}%的系统可预测性")

        print(f"  [Coupling Gain Γ_η]")
        if coupling_gain > 1:
            print(f"    → {coupling_gain:.4f} (Constructive coupling)")
        else:
            print(f"    → {coupling_gain:.4f} (Destructive coupling)")


def safe(x):
    """安全除法辅助"""
    return max(x, 0.01)


# ==================== Unified Evaluation ====================

class UnifiedEvaluation:
    """统一评估框架"""

    def __init__(self):
        self.results = {}
        self.tlr = TLRFromEigenvalues()
        self.coord = PaperBasedCoordinationMetrics()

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

            # 提取解码器矩阵（用于计算贡献度）
            try:
                decoder_matrix = model.decoder[3].weight.detach().cpu().numpy()
            except:
                # 如果无法提取，设为None，后续会使用默认值
                decoder_matrix = None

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
                'timescale': timescale,
                'decoder_matrix': decoder_matrix
            }
            return True
        except Exception as e:
            print(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()
            return False

    def compute_paper_coordination_analysis(self, gfm_scenario, gfl_scenario, hybrid_scenario, gfm_percent):
        """
        计算论文定义的协调质量指标

        参数：
        - gfm_scenario: 纯GFM场景 (GFM 100%)
        - gfl_scenario: 纯GFL场景 (GFM 0%)
        - hybrid_scenario: 混合场景 (GFM 20%/60%等)
        - gfm_percent: GFM渗透率(%)
        """

        if not all([s in self.results for s in [gfm_scenario, gfl_scenario, hybrid_scenario]]):
            return None

        rh = self.results[hybrid_scenario]
        rg = self.results[gfm_scenario]
        rf = self.results[gfl_scenario]

        # GFM容量比例
        alpha_gfm = gfm_percent / 100.0

        # 论文方程(25)：协调指数 Γ
        Gamma = self.coord.compute_coordination_index_gamma(
            rh['sm_tlr'], rg['sm_tlr'], rf['sm_tlr'], alpha_gfm
        )

        # 论文方程(23)-(24)：贡献度指数
        C_GFM, C_GFL = self.coord.compute_contribution_indices(
            rh['eigenvalues'], rh['decoder_matrix']
        )

        # 论文方程(15)：耦合增益因子
        # 使用 α(0.01s) 代替 CFR (简化)
        coupling_gain = self.coord.compute_coupling_gain_factor(
            rh['alpha_eta'][1], rg['alpha_eta'][1], rf['alpha_eta'][1]
        )

        # 辅助指标
        dominance = self.coord.compute_modal_dominance_index(rh['eigenvalues'])
        robustness = self.coord.compute_stability_robustness(
            rh['eigenvalues'], rg['eigenvalues'], rf['eigenvalues']
        )

        return {
            'scenario_hybrid': rh['description'],
            'scenario_gfm': rg['description'],
            'scenario_gfl': rf['description'],
            'gfm_percent': gfm_percent,
            'Gamma': Gamma,
            'C_GFM': C_GFM,
            'C_GFL': C_GFL,
            'coupling_gain': coupling_gain,
            'modal_dominance': dominance,
            'stability_robustness': robustness,
            'sm_tlr_hybrid': rh['sm_tlr'],
            'sm_tlr_gfm': rg['sm_tlr'],
            'sm_tlr_gfl': rf['sm_tlr']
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
        print("UNIFIED EVALUATION SUMMARY - KOOPMAN EIGENVALUE ANALYSIS")
        print("=" * 110)
        print("\nNote: All metrics derived from Koopman matrix eigenvalues")
        print("      SM_TLR = ln(2)/σ_min, α(η) = exp(-σ_c·η)")
        print("\n" + df.to_string(index=False))
        df.to_csv('unified_summary_complete.csv', index=False)
        print("\n✓ Saved: unified_summary_complete.csv")
        return df

    def print_coordination_table(self, coord_analysis_list):
        """打印论文定义的协调质量汇总表"""

        data = []
        for ca in coord_analysis_list:
            if ca is None:
                continue
            data.append({
                'Hybrid': ca['scenario_hybrid'],
                'GFM_%': ca['gfm_percent'],
                'Γ': f"{ca['Gamma']:.4f}",
                'C_GFM': f"{ca['C_GFM']:.4f}",
                'C_GFL': f"{ca['C_GFL']:.4f}",
                'Coupling_Gain': f"{ca['coupling_gain']:.4f}",
                'Robustness': f"{ca['stability_robustness']:.4f}"
            })

        df_coord = pd.DataFrame(data)
        print("\n" + "=" * 110)
        print("COORDINATION QUALITY ANALYSIS - PAPER-DEFINED METRICS (Equations 15, 23-25)")
        print("=" * 110)
        print("\nMetrics Explanation (from Paper Section 3):")
        print("  Γ (Coordination Index, Eq.25):")
        print("    = η_crit^hybrid / (α·η_crit^GFM + (1-α)·η_crit^GFL)")
        print("    > 1: Constructive coordination (synergistic benefits)")
        print("    = 1: No coordination (independent operation)")
        print("    < 1: Destructive coordination (mutual interference)")
        print("\n  C_GFM (GFM Contribution, Eq.23):")
        print("    = Fraction of predictability horizon from GFM-timescale modes")
        print("    Ranges [0, 1]")
        print("\n  C_GFL (GFL Contribution, Eq.24):")
        print("    = 1 - C_GFM")
        print("\n  Coupling_Gain (Γ_η, Eq.15):")
        print("    = CFR_η / (TLR_GFM · TLR_GFL)")
        print("    Measures deviation from independence")
        print("\n  Robustness:")
        print("    Ratio of stable modes in hybrid vs single systems")
        print("\n" + df_coord.to_string(index=False))
        df_coord.to_csv('coordination_analysis_paper_based.csv', index=False)
        print("\n✓ Saved: coordination_analysis_paper_based.csv")
        return df_coord

    def print_coordination_details(self, coord_analysis_list):
        """打印协调指标的详细解释"""
        print("\n" + "=" * 110)
        print("DETAILED COORDINATION ANALYSIS")
        print("=" * 110)

        for ca in coord_analysis_list:
            if ca is None:
                continue

            print(f"\n{ca['scenario_hybrid']} (GFM {ca['gfm_percent']}%)")
            print("-" * 110)
            print(
                f"  Baseline (weighted sum): {ca['gfm_percent'] / 100.0 * ca['sm_tlr_gfm'] + (1 - ca['gfm_percent'] / 100.0) * ca['sm_tlr_gfl']:.4f}s")
            print(f"  Actual hybrid: {ca['sm_tlr_hybrid']:.4f}s")
            print(f"  → Γ = {ca['sm_tlr_hybrid']:.4f} / baseline = {ca['Gamma']:.4f}")

            self.coord.print_coordination_interpretation(ca['Gamma'], ca['C_GFM'], ca['C_GFL'], ca['coupling_gain'])

    def plot_results(self):
        """绘制综合图表"""
        scenarios = list(self.results.keys())
        colors = plt.cm.viridis(np.linspace(0, 1, len(scenarios)))

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Unified: Koopman + TLR + Paper-Based Coordination', fontsize=14, fontweight='bold')

        # 1. TLR曲线
        ax = axes[0, 0]
        for (name, r), color in zip(self.results.items(), colors):
            ax.plot(self.tlr.eta_array, r['alpha_eta'], marker='o', label=r['description'],
                    linewidth=2, color=color, alpha=0.8, markersize=4)
        ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.3, label='ln(2)≈0.693')
        ax.set_xlabel('η (s)', fontweight='bold')
        ax.set_ylabel('α(η)', fontweight='bold')
        ax.set_title('TLR Predictability Curves (Eq.18-20)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        # 2. 稳定性裕度
        ax = axes[0, 1]
        sm_vals = [self.results[s]['sm_tlr'] for s in scenarios]
        ax.bar(range(len(scenarios)), sm_vals, color=colors, alpha=0.7, edgecolor='black')
        ax.set_ylabel('SM_TLR (s)', fontweight='bold')
        ax.set_title('Stability Margin (Eq.22)')
        ax.set_xticks(range(len(scenarios)))
        ax.set_xticklabels([self.results[s]['description'][:10] for s in scenarios], rotation=45, ha='right',
                           fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

        # 3. 衰减速率
        ax = axes[0, 2]
        decay = [self.results[s]['decay_rate'] for s in scenarios]
        ax.bar(range(len(scenarios)), decay, color=colors, alpha=0.7, edgecolor='black')
        ax.set_ylabel('Decay (/s)', fontweight='bold')
        ax.set_title('Decay Rate σ_c')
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
        plt.savefig('unified_analysis_complete.png', dpi=200, bbox_inches='tight')
        print("✓ Saved: unified_analysis_complete.png")
        plt.close()


# ==================== Main ====================

if __name__ == "__main__":

    checkpoint_dir = Path('./tlr_checkpoints')
    scenarios = [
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

    print("\n[STAGE 4] PAPER-BASED COORDINATION QUALITY ANALYSIS")
    print("-" * 110)

    coord_list = []

    # GFM 20% 混合系统
    if all([s in evaluator.results for s in ['case4_gfm_20pct', 'case4_gfm_0pct', 'case4_gfm_100pct']]):
        ca = evaluator.compute_paper_coordination_analysis('case4_gfm_100pct', 'case4_gfm_0pct', 'case4_gfm_20pct', 20)
        if ca:
            coord_list.append(ca)
            print(f"\n✓ GFM 20% 混合系统协调分析完成")

    # GFM 60% 混合系统
    if all([s in evaluator.results for s in ['case4_gfm_60pct', 'case4_gfm_0pct', 'case4_gfm_100pct']]):
        ca = evaluator.compute_paper_coordination_analysis('case4_gfm_100pct', 'case4_gfm_0pct', 'case4_gfm_60pct', 60)
        if ca:
            coord_list.append(ca)
            print(f"✓ GFM 60% 混合系统协调分析完成")

    if coord_list:
        print("\n[STAGE 5] COORDINATION SUMMARY")
        print("-" * 110)
        evaluator.print_coordination_table(coord_list)

        print("\n[STAGE 6] DETAILED INTERPRETATION")
        print("-" * 110)
        evaluator.print_coordination_details(coord_list)

    print("\n[STAGE 7] VISUALIZATION")
    print("-" * 110)
    evaluator.plot_results()

    print("\n" + "=" * 110)
    print("✓✓✓ COMPLETE UNIFIED EVALUATION WITH PAPER-BASED COORDINATION METRICS!")
    print("=" * 110)
    print("\nGenerated Files:")
    print("  1. unified_summary_complete.csv")
    print("  2. coordination_analysis_paper_based.csv")
    print("  3. unified_analysis_complete.png")
    print("\nMetrics Based On:")
    print("  ✓ Koopman Eigenvalue Analysis (Section 2)")
    print("  ✓ TLR Predictability (Proposition 2, Eq.18-22)")
    print("  ✓ Coordination Index Γ (Eq.25)")
    print("  ✓ Contribution Indices C_GFM/C_GFL (Eq.23-24)")
    print("  ✓ Coupling Gain Γ_η (Eq.15)")
    print("=" * 110)




