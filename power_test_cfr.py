#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch CFR Analysis for Multiple GFM Penetration Cases
- Processes 6 cases: 0%, 20%, 40%, 60%, 80%, 100% GFM
- Compares CFR metrics across configurations
- Generates publication-quality comparison plots
"""

import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')

# ==================== CFR Implementation ====================

class CFRAnalyzer:
    """
    Coupled Frequency Recurrence Analyzer
    Implements the theoretical CFR definition based on recurrence sets.
    """

    def __init__(self, freq_gfm: np.ndarray, freq_gfl: np.ndarray,
                 t_array: np.ndarray, quantile: float = 0.1):
        self.freq_gfm = freq_gfm
        self.freq_gfl = freq_gfl
        self.t_array = t_array
        self.quantile = quantile
        self.epsilon_gfm = self._compute_epsilon(freq_gfm, quantile)
        self.epsilon_gfl = self._compute_epsilon(freq_gfl, quantile)

    def _compute_epsilon(self, freq_data: np.ndarray, quantile: float) -> float:
        freq_deviation = np.abs(freq_data - freq_data.mean())
        epsilon = np.percentile(freq_deviation, quantile * 100)
        return epsilon

    def _get_recurrence_set(self, freq_data: np.ndarray, t_idx: int, epsilon: float) -> np.ndarray:
        freq_ref = freq_data[t_idx]
        in_recurrence = np.abs(freq_data - freq_ref) < epsilon
        return in_recurrence

    def get_coordination_set(self, t_idx: int) -> np.ndarray:
        r_gfm = self._get_recurrence_set(self.freq_gfm, t_idx, self.epsilon_gfm)
        r_gfl = self._get_recurrence_set(self.freq_gfl, t_idx, self.epsilon_gfl)
        r_coord = r_gfm & r_gfl
        return r_coord

    def compute_cfr(self, eta_samples: int, transient_window: Tuple[float, float] = (10.0, 11.5)) -> float:
        mask = (self.t_array >= transient_window[0]) & (self.t_array <= transient_window[1])
        idx_transient = np.where(mask)[0]
        if len(idx_transient) < eta_samples + 1:
            return 0.0

        coordination_persistent_count = 0
        coordination_total_count = 0

        for t_idx in idx_transient[:-eta_samples]:
            r_t_c = self.get_coordination_set(t_idx)
            r_t_eta_c = self.get_coordination_set(t_idx + eta_samples)
            n_coord_t = np.sum(r_t_c)
            if n_coord_t > 0:
                persistent = r_t_c & r_t_eta_c
                coordination_persistent_count += np.sum(persistent)
                coordination_total_count += n_coord_t

        return coordination_persistent_count / coordination_total_count if coordination_total_count > 0 else 0.0

    def compute_tlr_gfm(self, eta_samples: int, transient_window: Tuple[float, float] = (10.0, 11.5)) -> float:
        mask = (self.t_array >= transient_window[0]) & (self.t_array <= transient_window[1])
        idx_transient = np.where(mask)[0]
        if len(idx_transient) < eta_samples + 1:
            return 0.0

        persistent_count = 0
        total_count = 0
        for t_idx in idx_transient[:-eta_samples]:
            r_t = self._get_recurrence_set(self.freq_gfm, t_idx, self.epsilon_gfm)
            r_t_eta = self._get_recurrence_set(self.freq_gfm, t_idx + eta_samples, self.epsilon_gfm)
            n_t = np.sum(r_t)
            if n_t > 0:
                persistent = r_t & r_t_eta
                persistent_count += np.sum(persistent)
                total_count += n_t
        return persistent_count / total_count if total_count > 0 else 0.0

    def compute_tlr_gfl(self, eta_samples: int, transient_window: Tuple[float, float] = (10.0, 11.5)) -> float:
        mask = (self.t_array >= transient_window[0]) & (self.t_array <= transient_window[1])
        idx_transient = np.where(mask)[0]
        if len(idx_transient) < eta_samples + 1:
            return 0.0

        persistent_count = 0
        total_count = 0
        for t_idx in idx_transient[:-eta_samples]:
            r_t = self._get_recurrence_set(self.freq_gfl, t_idx, self.epsilon_gfl)
            r_t_eta = self._get_recurrence_set(self.freq_gfl, t_idx + eta_samples, self.epsilon_gfl)
            n_t = np.sum(r_t)
            if n_t > 0:
                persistent = r_t & r_t_eta
                persistent_count += np.sum(persistent)
                total_count += n_t
        return persistent_count / total_count if total_count > 0 else 0.0

    def compute_coordination_gain(self, eta_samples: int,
                                  transient_window: Tuple[float, float] = (10.0, 11.5)) -> Tuple:
        cfr = self.compute_cfr(eta_samples, transient_window)
        tlr_gfm = self.compute_tlr_gfm(eta_samples, transient_window)
        tlr_gfl = self.compute_tlr_gfl(eta_samples, transient_window)
        if tlr_gfm * tlr_gfl > 1e-10:
            gamma = cfr / (tlr_gfm * tlr_gfl)
        else:
            gamma = 0.0
        return gamma, cfr, tlr_gfm, tlr_gfl

    def compute_cfr_decay_profile(self, eta_range: List[int],
                                   transient_window: Tuple[float, float] = (10.0, 11.5)) -> Dict:
        results = {'eta_samples': eta_range, 'eta_ms': [], 'cfr': [], 'gamma': [], 'tlr_gfm': [], 'tlr_gfl': []}
        dt = self.t_array[1] - self.t_array[0]
        for eta in eta_range:
            gamma, cfr, tlr_gfm, tlr_gfl = self.compute_coordination_gain(eta, transient_window)
            results['eta_ms'].append(eta * dt * 1000)
            results['cfr'].append(cfr)
            results['gamma'].append(gamma)
            results['tlr_gfm'].append(tlr_gfm)
            results['tlr_gfl'].append(tlr_gfl)
        return results

    def compute_critical_time_horizon(self, eta_range: List[int],
                                      cfr_threshold: float = 0.5,
                                      transient_window: Tuple[float, float] = (10.0, 11.5)) -> Dict:
        decay_profile = self.compute_cfr_decay_profile(eta_range, transient_window)
        eta_ms = np.array(decay_profile['eta_ms'])
        cfr_values = np.array(decay_profile['cfr'])
        valid_mask = cfr_values > 0.1

        if np.sum(valid_mask) < 3:
            return {'eta_crit': 0.0, 'sigma_min': 0.0, 'cfr_0': 0.0, 'fit_quality': 0.0}

        log_cfr = np.log(cfr_values[valid_mask] + 1e-10)
        eta_valid = eta_ms[valid_mask] / 1000.0
        coeffs = np.polyfit(eta_valid, log_cfr, 1)
        cfr_0 = np.exp(coeffs[1])
        sigma_min = -coeffs[0]

        if sigma_min > 1e-10:
            eta_crit = np.log(2) / sigma_min
        else:
            eta_crit = 0.0

        if len(eta_valid) > 2:
            log_cfr_pred = coeffs[1] + coeffs[0] * eta_valid
            ss_res = np.sum((log_cfr - log_cfr_pred) ** 2)
            ss_tot = np.sum((log_cfr - np.mean(log_cfr)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 1e-10 else 0.0
        else:
            r_squared = 0.0

        return {'eta_crit': eta_crit * 1000, 'sigma_min': sigma_min, 'cfr_0': cfr_0, 'fit_quality': r_squared}

# ==================== Configuration ====================
# NOTE: 0% GFM case removed due to data duplication with 100% GFM
CASES = [
    ("case4_GFM_20", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_20.mat"),
    ("case4_GFM_40", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_40.mat"),
    ("case4_GFM_60", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_60.mat"),
    ("case4_GFM_80", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_80.mat"),
    ("case4_GFM_100", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_100.mat"),
]

OUTPUT_DIR = r"D:\82261\KoopmanLab-main\KoopmanLab-main\results"

# ==================== Data Loading ====================

def load_case_data(data_path: str):
    """Load frequency data from .mat file"""
    data = sio.loadmat(data_path)

    t_graph = data['t_graph'].squeeze()
    w_out = data['w_out']

    # Convert to frequency deviation (Hz)
    f_gfm = w_out[0, :] / (2 * np.pi)  # Bus 1 (GFM)
    f_gfl = w_out[10, :] / (2 * np.pi)  # Bus 11 (GFL)

    # Convert to deviation from mean
    freq_gfm = f_gfm - f_gfm.mean()
    freq_gfl = f_gfl - f_gfl.mean()

    return t_graph, freq_gfm, freq_gfl

# ==================== Batch Processing ====================

def process_all_cases(cases, output_dir):
    """
    Process all cases and extract CFR metrics

    Returns:
        results_dict: Dictionary with all metrics
    """
    print("=" * 80)
    print("BATCH CFR ANALYSIS - 5 GFM Penetration Cases")
    print("=" * 80)

    results = {
        'case_names': [],
        'gfm_percent': [],
        'eta_crit': [],
        'sigma_min': [],
        'cfr_0': [],
        'gamma_10ms': [],
        'gamma_20ms': [],
        'gamma_50ms': [],
        'cfr_10ms': [],
        'cfr_20ms': [],
        'cfr_50ms': [],
        'tlr_gfm_10ms': [],
        'tlr_gfl_10ms': [],
        'epsilon_gfm': [],
        'epsilon_gfl': [],
    }

    # Key eta values for comparison (in samples)
    eta_keys = {
        '10ms': 10,   # Assuming 1 kHz sampling
        '20ms': 20,
        '50ms': 50,
    }

    for case_name, data_path in cases:
        print(f"\n{'='*70}")
        print(f"Processing: {case_name}")
        print(f"{'='*70}")

        try:
            # Load data
            t_graph, freq_gfm, freq_gfl = load_case_data(data_path)
            gfm_percent = int(case_name.split('_')[-1])

            print(f"  ✓ Data loaded: GFM {gfm_percent}%")
            print(f"    Duration: {t_graph[-1]:.2f}s | Samples: {len(t_graph)}")

            # Initialize CFR analyzer
            analyzer = CFRAnalyzer(freq_gfm, freq_gfl, t_graph, quantile=0.1)

            print(f"  ✓ Epsilon thresholds:")
            print(f"    GFM: {analyzer.epsilon_gfm:.6f} Hz")
            print(f"    GFL: {analyzer.epsilon_gfl:.6f} Hz")

            # Compute critical time horizon
            eta_range = list(range(5, 105, 5))
            crit_results = analyzer.compute_critical_time_horizon(eta_range)

            print(f"  ✓ Critical metrics:")
            print(f"    η_crit: {crit_results['eta_crit']:.2f} ms")
            print(f"    σ_min: {crit_results['sigma_min']:.4f} s⁻¹")
            print(f"    CFR_0: {crit_results['cfr_0']:.4f}")

            # Compute coordination gain at key time lags
            print(f"  ✓ Coordination gain Γ_η:")

            dt = t_graph[1] - t_graph[0]
            print(f"    Sampling dt: {dt*1000:.3f} ms")

            for key, eta_ms in eta_keys.items():
                eta_samples = int(eta_ms / (dt * 1000))
                print(f"    Converting {eta_ms} ms to {eta_samples} samples")

                if eta_samples < 1:
                    eta_samples = 1
                    print(f"    Warning: eta_samples < 1, setting to 1")

                if eta_samples >= len(t_graph) // 2:
                    print(f"    Warning: eta_samples too large, skipping")
                    continue

                gamma, cfr, tlr_gfm, tlr_gfl = analyzer.compute_coordination_gain(eta_samples)

                gamma_key = f'gamma_{key}'
                cfr_key = f'cfr_{key}'

                if gamma_key not in results:
                    results[gamma_key] = []
                if cfr_key not in results:
                    results[cfr_key] = []

                results[gamma_key].append(gamma)
                results[cfr_key].append(cfr)

                interpretation = "Constructive" if gamma > 1 else ("Destructive" if gamma < 1 else "Neutral")
                print(f"    η = {eta_ms} ms: Γ = {gamma:.4f} ({interpretation})")

                if key == '10ms':
                    results['tlr_gfm_10ms'].append(tlr_gfm)
                    results['tlr_gfl_10ms'].append(tlr_gfl)

            # Store results
            results['case_names'].append(case_name)
            results['gfm_percent'].append(gfm_percent)
            results['eta_crit'].append(crit_results['eta_crit'])
            results['sigma_min'].append(crit_results['sigma_min'])
            results['cfr_0'].append(crit_results['cfr_0'])
            results['epsilon_gfm'].append(analyzer.epsilon_gfm)
            results['epsilon_gfl'].append(analyzer.epsilon_gfl)

            print(f"  ✓ {case_name} completed")

        except Exception as e:
            print(f"  ✗ Error: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    return results

# ==================== Visualization ====================

def plot_comprehensive_comparison(results, output_dir):
    """Generate comprehensive comparison plots"""

    gfm_percent = np.array(results['gfm_percent'])

    # Create figure with 2x3 subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('CFR Analysis: GFM Penetration Impact (Recurrence-Set Method)\n5 Configurations: 20%, 40%, 60%, 80%, 100%',
                 fontsize=16, fontweight='bold')

    # Plot 1: η_crit (Critical Time Horizon)
    ax1 = axes[0, 0]
    ax1.plot(gfm_percent, results['eta_crit'], 'bo-', linewidth=2.5, markersize=10)
    ax1.set_xlabel('GFM Penetration (%)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('η_crit (ms)', fontsize=12, fontweight='bold')
    ax1.set_title('Critical Time Horizon\n(Longer = Better Coordination)', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')

    # Highlight optimal point
    best_idx = np.argmax(results['eta_crit'])
    ax1.scatter(gfm_percent[best_idx], results['eta_crit'][best_idx],
                s=200, color='gold', marker='*', edgecolors='black', linewidth=2, zorder=10)
    ax1.annotate(f'Optimal: {gfm_percent[best_idx]}%\nη_crit = {results["eta_crit"][best_idx]:.1f} ms',
                 xy=(gfm_percent[best_idx], results['eta_crit'][best_idx]),
                 xytext=(10, 20), textcoords='offset points',
                 fontsize=10, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8),
                 arrowprops=dict(arrowstyle='->', color='black', linewidth=1.5))

    # Plot 2: Coordination Gain Γ at different η
    ax2 = axes[0, 1]
    ax2.plot(gfm_percent, results['gamma_10ms'], 'o-', linewidth=2.5, markersize=10,
             label='η = 10 ms', color='#1f77b4')
    ax2.plot(gfm_percent, results['gamma_20ms'], 's-', linewidth=2.5, markersize=10,
             label='η = 20 ms', color='#ff7f0e')
    ax2.plot(gfm_percent, results['gamma_50ms'], '^-', linewidth=2.5, markersize=10,
             label='η = 50 ms', color='#2ca02c')

    ax2.axhline(y=1.0, color='black', linestyle='--', linewidth=1.5, alpha=0.5, label='Γ = 1 (No interaction)')
    ax2.fill_between(gfm_percent, 1, results['gamma_10ms'],
                     where=np.array(results['gamma_10ms']) > 1,
                     alpha=0.2, color='green')
    ax2.fill_between(gfm_percent, 1, results['gamma_10ms'],
                     where=np.array(results['gamma_10ms']) < 1,
                     alpha=0.2, color='red')

    ax2.set_xlabel('GFM Penetration (%)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Coordination Gain Γ_η', fontsize=12, fontweight='bold')
    ax2.set_title('Coordination Gain Profile\n(Γ > 1: Constructive, Γ < 1: Destructive)',
                  fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10, loc='best')
    ax2.grid(True, alpha=0.3, linestyle='--')

    # Plot 3: CFR at different η
    ax3 = axes[0, 2]
    ax3.plot(gfm_percent, results['cfr_10ms'], 'o-', linewidth=2.5, markersize=10,
             label='η = 10 ms', color='#1f77b4')
    ax3.plot(gfm_percent, results['cfr_20ms'], 's-', linewidth=2.5, markersize=10,
             label='η = 20 ms', color='#ff7f0e')
    ax3.plot(gfm_percent, results['cfr_50ms'], '^-', linewidth=2.5, markersize=10,
             label='η = 50 ms', color='#2ca02c')

    ax3.set_xlabel('GFM Penetration (%)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('CFR_η', fontsize=12, fontweight='bold')
    ax3.set_title('Coupled Frequency Recurrence\n(Higher = Better Coordination Persistence)',
                  fontsize=13, fontweight='bold')
    ax3.legend(fontsize=10, loc='best')
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.set_ylim([0, 1.1])

    # Plot 4: TLR comparison (individual vs coupled)
    ax4 = axes[1, 0]
    width = 0.25
    x = np.arange(len(gfm_percent))

    ax4.bar(x - width, results['tlr_gfm_10ms'], width, label='TLR^GFM',
            color='#1f77b4', alpha=0.8, edgecolor='black', linewidth=1.5)
    ax4.bar(x, results['tlr_gfl_10ms'], width, label='TLR^GFL',
            color='#ff7f0e', alpha=0.8, edgecolor='black', linewidth=1.5)
    ax4.bar(x + width, results['cfr_10ms'], width, label='CFR',
            color='#2ca02c', alpha=0.8, edgecolor='black', linewidth=1.5)

    ax4.set_xlabel('GFM Penetration (%)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Recurrence Probability', fontsize=12, fontweight='bold')
    ax4.set_title('Individual vs Coupled Recurrence (η = 10 ms)',
                  fontsize=13, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(gfm_percent)
    ax4.legend(fontsize=10, loc='best')
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.set_ylim([0, 1.1])

    # Plot 5: Decay rate σ_min
    ax5 = axes[1, 1]
    ax5.plot(gfm_percent, results['sigma_min'], 'ro-', linewidth=2.5, markersize=10)
    ax5.set_xlabel('GFM Penetration (%)', fontsize=12, fontweight='bold')
    ax5.set_ylabel('σ_min (s⁻¹)', fontsize=12, fontweight='bold')
    ax5.set_title('CFR Decay Rate\n(Lower = Slower Decay = Better)', fontsize=13, fontweight='bold')
    ax5.grid(True, alpha=0.3, linestyle='--')

    # Highlight optimal point
    best_sigma_idx = np.argmin(results['sigma_min'])
    ax5.scatter(gfm_percent[best_sigma_idx], results['sigma_min'][best_sigma_idx],
                s=200, color='gold', marker='*', edgecolors='black', linewidth=2, zorder=10)
    ax5.annotate(f'Optimal: {gfm_percent[best_sigma_idx]}%',
                 xy=(gfm_percent[best_sigma_idx], results['sigma_min'][best_sigma_idx]),
                 xytext=(10, -25), textcoords='offset points',
                 fontsize=10, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8),
                 arrowprops=dict(arrowstyle='->', color='black', linewidth=1.5))

    # Plot 6: ε thresholds
    ax6 = axes[1, 2]
    ax6.plot(gfm_percent, results['epsilon_gfm'], 'o-', linewidth=2.5, markersize=10,
             label='ε_GFM', color='#1f77b4')
    ax6.plot(gfm_percent, results['epsilon_gfl'], 's-', linewidth=2.5, markersize=10,
             label='ε_GFL', color='#ff7f0e')

    ax6.set_xlabel('GFM Penetration (%)', fontsize=12, fontweight='bold')
    ax6.set_ylabel('ε Threshold (Hz)', fontsize=12, fontweight='bold')
    ax6.set_title('Recurrence Set Thresholds (10th Percentile)',
                  fontsize=13, fontweight='bold')
    ax6.legend(fontsize=10, loc='best')
    ax6.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()

    # Save figure
    output_path = Path(output_dir) / 'cfr_comparison_all_cases.png'
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    fig.savefig(output_path.with_suffix('.svg'), format='svg', bbox_inches='tight')

    print(f"\n✓ Comparison figure saved: {output_path}")
    plt.close()

    return output_path


def plot_gamma_heatmap(results, output_dir):
    """Generate heatmap of Gamma across configurations and time lags"""

    gfm_percent = np.array(results['gfm_percent'])

    # Create Gamma matrix
    eta_values = [10, 20, 50]  # ms
    gamma_matrix = np.array([
        results['gamma_10ms'],
        results['gamma_20ms'],
        results['gamma_50ms']
    ])

    # Create heatmap
    fig, ax = plt.subplots(figsize=(10, 6))

    im = ax.imshow(gamma_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=2)

    # Set ticks
    ax.set_xticks(np.arange(len(gfm_percent)))
    ax.set_xticklabels([f'{p}%' for p in gfm_percent])
    ax.set_yticks(np.arange(len(eta_values)))
    ax.set_yticklabels([f'η = {e} ms' for e in eta_values])

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Coordination Gain Γ_η', rotation=270, labelpad=15, fontsize=12, fontweight='bold')

    # Add text annotations
    for i in range(len(eta_values)):
        for j in range(len(gfm_percent)):
            value = gamma_matrix[i, j]
            text_color = 'white' if value < 1 or value > 1.5 else 'black'
            text = ax.text(j, i, f'{value:.2f}',
                          ha="center", va="center", color=text_color,
                          fontsize=11, fontweight='bold')

    ax.set_xlabel('GFM Penetration (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Time Lag', fontsize=12, fontweight='bold')
    ax.set_title('Coordination Gain Γ_η Heatmap\n(Green = Constructive, Red = Destructive)',
                 fontsize=14, fontweight='bold')

    plt.tight_layout()

    # Save figure
    output_path = Path(output_dir) / 'cfr_gamma_heatmap.png'
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    fig.savefig(output_path.with_suffix('.svg'), format='svg', bbox_inches='tight')

    print(f"✓ Heatmap saved: {output_path}")
    plt.close()


def print_summary_report(results):
    """Print comprehensive summary report"""

    print("\n" + "=" * 80)
    print("CFR BATCH ANALYSIS - SUMMARY REPORT")
    print("=" * 80)

    gfm_percent = np.array(results['gfm_percent'])

    print(f"\n{'Configuration':<20} {'η_crit':<12} {'σ_min':<12} {'CFR_0':<10} {'Γ_10ms':<10} {'Γ_20ms':<10} {'Γ_50ms':<10}")
    print("-" * 90)

    for i, name in enumerate(results['case_names']):
        print(f"{name:<20} {results['eta_crit'][i]:<12.2f} {results['sigma_min'][i]:<12.4f} "
              f"{results['cfr_0'][i]:<10.4f} {results['gamma_10ms'][i]:<10.4f} "
              f"{results['gamma_20ms'][i]:<10.4f} {results['gamma_50ms'][i]:<10.4f}")

    print("\n" + "=" * 80)
    print("OPTIMAL CONFIGURATION ANALYSIS")
    print("=" * 80)

    # Find optimal by different metrics
    best_eta_idx = np.argmax(results['eta_crit'])
    best_sigma_idx = np.argmin(results['sigma_min'])
    best_gamma_10_idx = np.argmax(results['gamma_10ms'])
    best_cfr_10_idx = np.argmax(results['cfr_10ms'])

    print(f"\nBest η_crit (Coordination Horizon): {gfm_percent[best_eta_idx]}% GFM "
          f"(η_crit = {results['eta_crit'][best_eta_idx]:.2f} ms)")
    print(f"Best σ_min (Slowest Decay): {gfm_percent[best_sigma_idx]}% GFM "
          f"(σ_min = {results['sigma_min'][best_sigma_idx]:.4f} s⁻¹)")
    print(f"Best Γ_10ms (Coordination Gain): {gfm_percent[best_gamma_10_idx]}% GFM "
          f"(Γ = {results['gamma_10ms'][best_gamma_10_idx]:.4f})")
    print(f"Best CFR_10ms (Recurrence): {gfm_percent[best_cfr_10_idx]}% GFM "
          f"(CFR = {results['cfr_10ms'][best_cfr_10_idx]:.4f})")

    # Compute consensus
    votes = [best_eta_idx, best_sigma_idx, best_gamma_10_idx, best_cfr_10_idx]
    from collections import Counter
    vote_counts = Counter(votes)
    consensus_idx, consensus_votes = vote_counts.most_common(1)[0]

    print(f"\n{'='*80}")
    print(f"CONSENSUS OPTIMAL: {gfm_percent[consensus_idx]}% GFM ({consensus_votes}/4 metrics)")
    print(f"{'='*80}")

    # Coordination quality classification
    print(f"\nCoordination Quality Classification (η = 10 ms):")
    print(f"{'Configuration':<20} {'Γ_10ms':<10} {'Interpretation':<40}")
    print("-" * 80)

    for i, name in enumerate(results['case_names']):
        gamma = results['gamma_10ms'][i]

        if gamma > 1.1:
            interpretation = "Strong Constructive Coordination"
        elif gamma > 1.0:
            interpretation = "Moderate Constructive Coordination"
        elif gamma > 0.9:
            interpretation = "Neutral (Independent Operation)"
        elif gamma > 0.8:
            interpretation = "Mild Destructive Coordination"
        else:
            interpretation = "Strong Destructive Coordination"

        print(f"{name:<20} {gamma:<10.4f} {interpretation:<40}")

    print("\n" + "=" * 80)


# ==================== Main Execution ====================

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("CFR BATCH ANALYSIS START")
    print("=" * 80)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"Total cases to process: {len(CASES)} (20%, 40%, 60%, 80%, 100% GFM)")
    print(f"Note: 0% GFM case excluded due to data duplication with 100% GFM")

    # Create output directory
    Path(OUTPUT_DIR).mkdir(exist_ok=True)

    # Process all cases
    results = process_all_cases(CASES, OUTPUT_DIR)

    # Check if we got results
    if len(results['case_names']) > 0:
        print("\n" + "=" * 80)
        print("GENERATING VISUALIZATIONS")
        print("=" * 80)

        # Generate comparison plots
        plot_comprehensive_comparison(results, OUTPUT_DIR)
        plot_gamma_heatmap(results, OUTPUT_DIR)

        # Print summary report
        print_summary_report(results)

        print("\n" + "=" * 80)
        print("BATCH CFR ANALYSIS COMPLETE")
        print("=" * 80)
        print(f"\nResults saved to: {OUTPUT_DIR}")
        print("  - cfr_comparison_all_cases.png/svg")
        print("  - cfr_gamma_heatmap.png/svg")
        print("=" * 80)
    else:
        print("\n✗ No cases processed successfully. Please check data paths.")
