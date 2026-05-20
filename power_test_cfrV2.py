#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CFR分析（多节点对比版本）

分析三个对比情况：
1. 节点1 vs 节点11 (行0 vs 行10) - 原版配置
2. 节点3 vs 节点11 (行2 vs 行10)
3. 节点6 vs 节点11 (行5 vs 行10)

关键修复：
1. 使用全数据计算epsilon（符合论文理论）
2. CFR在10-11.5s窗口内计算
"""

import numpy as np
import scipy.io as sio
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')


class CFRAnalyzer:
    """CFR分析器"""

    def __init__(self, freq_node_a: np.ndarray, freq_node_b: np.ndarray,
                 t_array: np.ndarray, quantile: float = 0.1,
                 transient_window: Tuple[float, float] = (10.0, 11.5),
                 node_a_name: str = "Node A", node_b_name: str = "Node B"):
        """
        初始化CFR分析器

        Args:
            freq_node_a: 节点A的频率偏差数组
            freq_node_b: 节点B的频率偏差数组
            t_array: 时间数组
            quantile: Epsilon分位数（默认0.1）
            transient_window: CFR计算的时间窗口
            node_a_name: 节点A的名称
            node_b_name: 节点B的名称
        """
        self.freq_a = freq_node_a
        self.freq_b = freq_node_b
        self.t_array = t_array
        self.quantile = quantile
        self.transient_window = transient_window
        self.node_a_name = node_a_name
        self.node_b_name = node_b_name

        # 关键：使用全数据计算epsilon（符合论文理论）
        self.epsilon_a = self._compute_epsilon(freq_node_a, quantile)
        self.epsilon_b = self._compute_epsilon(freq_node_b, quantile)

    def _compute_epsilon(self, freq_data: np.ndarray, quantile: float) -> float:
        """
        计算epsilon阈值（基于全数据）

        论文原文："ε_q is the q-quantile of frequency deviation distribution"
        """
        freq_deviation = np.abs(freq_data - freq_data.mean())
        epsilon = np.percentile(freq_deviation, quantile * 100)
        return max(epsilon, 1e-10)

    def _get_recurrence_set(self, freq_data: np.ndarray, t_idx: int, epsilon: float) -> np.ndarray:
        """获取递归集"""
        freq_ref = freq_data[t_idx]
        in_recurrence = np.abs(freq_data - freq_ref) < epsilon
        return in_recurrence

    def get_coordination_set(self, t_idx: int) -> np.ndarray:
        """获取协调集"""
        r_a = self._get_recurrence_set(self.freq_a, t_idx, self.epsilon_a)
        r_b = self._get_recurrence_set(self.freq_b, t_idx, self.epsilon_b)
        r_coord = r_a & r_b
        return r_coord

    def compute_cfr(self, eta_samples: int) -> float:
        """计算CFR"""
        mask = (self.t_array >= self.transient_window[0]) & (self.t_array <= self.transient_window[1])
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

    def compute_tlr_a(self, eta_samples: int) -> float:
        """计算TLR_A"""
        mask = (self.t_array >= self.transient_window[0]) & (self.t_array <= self.transient_window[1])
        idx_transient = np.where(mask)[0]

        if len(idx_transient) < eta_samples + 1:
            return 0.0

        persistent_count = 0
        total_count = 0

        for t_idx in idx_transient[:-eta_samples]:
            r_t = self._get_recurrence_set(self.freq_a, t_idx, self.epsilon_a)
            r_t_eta = self._get_recurrence_set(self.freq_a, t_idx + eta_samples, self.epsilon_a)
            n_t = np.sum(r_t)

            if n_t > 0:
                persistent = r_t & r_t_eta
                persistent_count += np.sum(persistent)
                total_count += n_t

        return persistent_count / total_count if total_count > 0 else 0.0

    def compute_tlr_b(self, eta_samples: int) -> float:
        """计算TLR_B"""
        mask = (self.t_array >= self.transient_window[0]) & (self.t_array <= self.transient_window[1])
        idx_transient = np.where(mask)[0]

        if len(idx_transient) < eta_samples + 1:
            return 0.0

        persistent_count = 0
        total_count = 0

        for t_idx in idx_transient[:-eta_samples]:
            r_t = self._get_recurrence_set(self.freq_b, t_idx, self.epsilon_b)
            r_t_eta = self._get_recurrence_set(self.freq_b, t_idx + eta_samples, self.epsilon_b)
            n_t = np.sum(r_t)

            if n_t > 0:
                persistent = r_t & r_t_eta
                persistent_count += np.sum(persistent)
                total_count += n_t

        return persistent_count / total_count if total_count > 0 else 0.0

    def compute_coordination_gain(self, eta_samples: int) -> Tuple:
        """计算协调增益Γ_η"""
        cfr = self.compute_cfr(eta_samples)
        tlr_a = self.compute_tlr_a(eta_samples)
        tlr_b = self.compute_tlr_b(eta_samples)

        if tlr_a * tlr_b > 1e-10:
            gamma = cfr / (tlr_a * tlr_b)
        else:
            gamma = 0.0

        return gamma, cfr, tlr_a, tlr_b

    def compute_cfr_decay_profile(self, eta_range: List[int]) -> Dict:
        """计算CFR衰减曲线"""
        results = {
            'eta_samples': eta_range,
            'eta_ms': [],
            'cfr': [],
            'gamma': [],
            'tlr_a': [],
            'tlr_b': []
        }

        dt = self.t_array[1] - self.t_array[0]

        for eta in eta_range:
            gamma, cfr, tlr_a, tlr_b = self.compute_coordination_gain(eta)
            results['eta_ms'].append(eta * dt * 1000)
            results['cfr'].append(cfr)
            results['gamma'].append(gamma)
            results['tlr_a'].append(tlr_a)
            results['tlr_b'].append(tlr_b)

        return results


def load_case_data_multi_nodes(data_path: str, node_pairs: List[Tuple[int, int, str]]) -> Dict:
    """
    加载数据（多节点版本）

    Args:
        data_path: .mat文件路径
        node_pairs: 节点对列表 [(node_a_idx, node_b_idx, pair_name), ...]
                   注意：使用0-based索引

    Returns:
        包含所有节点对频率数据的字典
    """
    data = sio.loadmat(data_path)
    t_graph = data['t_graph'].squeeze()
    w_out = data['w_out']

    result = {
        't_graph': t_graph,
        'node_pairs': {}
    }

    for node_a_idx, node_b_idx, pair_name in node_pairs:
        f_a = w_out[node_a_idx, :] / (2 * np.pi)
        f_b = w_out[node_b_idx, :] / (2 * np.pi)

        # 转换为偏差
        freq_a = f_a - f_a.mean()
        freq_b = f_b - f_b.mean()

        result['node_pairs'][pair_name] = {
            'freq_a': freq_a,
            'freq_b': freq_b,
            'node_a_idx': node_a_idx,
            'node_b_idx': node_b_idx
        }

    return result


def standardize_sampling_rate(t_array: np.ndarray, freq_a: np.ndarray, freq_b: np.ndarray,
                              target_fs: float = 2000.0) -> Tuple:
    """重采样到统一采样率"""
    dt_original = t_array[1] - t_array[0]
    fs_original = 1.0 / dt_original

    if abs(fs_original - target_fs) / target_fs < 0.01:
        return t_array, freq_a, freq_b

    f_a_interp = interp1d(t_array, freq_a, kind='cubic', bounds_error=False, fill_value='extrapolate')
    f_b_interp = interp1d(t_array, freq_b, kind='cubic', bounds_error=False, fill_value='extrapolate')

    dt_new = 1.0 / target_fs
    t_new = np.arange(t_array[0], t_array[-1], dt_new)

    freq_a_new = f_a_interp(t_new)
    freq_b_new = f_b_interp(t_new)

    return t_new, freq_a_new, freq_b_new


# ==================== 配置 ====================

# 节点对配置：(node_a_idx, node_b_idx, pair_name)
# 注意：Python使用0-based索引，所以：
#   节点1 -> 行0
#   节点3 -> 行2
#   节点6 -> 行5
#   节点11 -> 行10
NODE_PAIRS = [
    (0, 10, "Node1_vs_Node11"),  # 节点1 vs 节点11 (原版)
    (2, 10, "Node3_vs_Node11"),  # 节点3 vs 节点11
    (5, 10, "Node6_vs_Node11"),  # 节点6 vs 节点11
]

CASES = [
    ("case4_GFM_20", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_20.mat"),
    ("case4_GFM_40", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_40.mat"),
    ("case4_GFM_60", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_60.mat"),
    ("case4_GFM_80", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_80.mat"),
    ("case4_GFM_100", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_100.mat"),
]

OUTPUT_DIR = r"D:\82261\KoopmanLab-main\KoopmanLab-main\results"
TARGET_SAMPLING_RATE = 2000.0
TRANSIENT_WINDOW = (10.0, 11.5)


# ==================== 批量处理 ====================

def process_all_cases(cases, node_pairs, output_dir, target_fs=2000.0):
    """处理所有案例"""
    print("=" * 100)
    print("CFR分析（多节点对比版本）")
    print("=" * 100)
    print(f"\n节点对配置:")
    for node_a_idx, node_b_idx, pair_name in node_pairs:
        print(f"  {pair_name}: 行{node_a_idx} vs 行{node_b_idx}")
    print(f"\n关键配置:")
    print(f"  1. Epsilon: 使用全数据计算（符合论文理论）")
    print(f"  2. CFR计算窗口: {TRANSIENT_WINDOW[0]}-{TRANSIENT_WINDOW[1]}s")
    print(f"  3. 采样率: {target_fs} Hz")
    print("=" * 100)

    # 结果存储：按节点对组织
    all_results = {}
    for _, _, pair_name in node_pairs:
        all_results[pair_name] = {
            'case_names': [],
            'gfm_percent': [],
            'epsilon_a': [],
            'epsilon_b': [],
            'gamma_10ms': [],
            'gamma_20ms': [],
            'gamma_50ms': [],
            'cfr_10ms': [],
            'cfr_20ms': [],
            'cfr_50ms': [],
            'tlr_a_10ms': [],
            'tlr_b_10ms': [],
            'eta_crit': [],
            'sigma_min': [],
            'cfr_0': [],
        }

    eta_keys = {'10ms': 10, '20ms': 20, '50ms': 50}

    for case_name, data_path in cases:
        print(f"\n{'=' * 100}")
        print(f"处理案例: {case_name}")
        print(f"{'=' * 100}")

        try:
            # 加载所有节点对的数据
            data_dict = load_case_data_multi_nodes(data_path, node_pairs)
            t_graph = data_dict['t_graph']
            gfm_percent = int(case_name.split('_')[-1])

            print(f"  ✓ 数据加载成功")
            print(f"    GFM渗透率: {gfm_percent}%")

            # 处理每个节点对
            for node_a_idx, node_b_idx, pair_name in node_pairs:
                print(f"\n  --- {pair_name} (行{node_a_idx} vs 行{node_b_idx}) ---")

                pair_data = data_dict['node_pairs'][pair_name]
                freq_a = pair_data['freq_a']
                freq_b = pair_data['freq_b']

                # 标准化采样率
                t_std, freq_a_std, freq_b_std = standardize_sampling_rate(
                    t_graph, freq_a, freq_b, target_fs
                )

                # 数据诊断
                mask_diag = (t_std >= TRANSIENT_WINDOW[0]) & (t_std <= TRANSIENT_WINDOW[1])
                f_a_diag = freq_a_std[mask_diag]
                f_b_diag = freq_b_std[mask_diag]

                print(f"    数据诊断（{TRANSIENT_WINDOW[0]}-{TRANSIENT_WINDOW[1]}秒）:")
                print(f"      节点A (行{node_a_idx}): std={np.std(f_a_diag):.6f} Hz")
                print(f"      节点B (行{node_b_idx}): std={np.std(f_b_diag):.6f} Hz")

                # 初始化分析器
                node_a_name = f"Node_{node_a_idx+1}"
                node_b_name = f"Node_{node_b_idx+1}"
                analyzer = CFRAnalyzer(freq_a_std, freq_b_std, t_std,
                                     quantile=0.1,
                                     transient_window=TRANSIENT_WINDOW,
                                     node_a_name=node_a_name,
                                     node_b_name=node_b_name)

                print(f"    Epsilon阈值（全数据计算）:")
                print(f"      {node_a_name}: ε = {analyzer.epsilon_a:.6f} Hz")
                print(f"      {node_b_name}: ε = {analyzer.epsilon_b:.6f} Hz")

                # 计算CFR衰减曲线
                eta_range = list(range(5, 105, 5))
                decay_profile = analyzer.compute_cfr_decay_profile(eta_range)

                # 计算eta_crit
                eta_ms = np.array(decay_profile['eta_ms'])
                cfr_values = np.array(decay_profile['cfr'])
                valid_mask = cfr_values > 0.1

                if np.sum(valid_mask) >= 3:
                    log_cfr = np.log(cfr_values[valid_mask] + 1e-10)
                    eta_valid = eta_ms[valid_mask] / 1000.0
                    coeffs = np.polyfit(eta_valid, log_cfr, 1)
                    cfr_0 = np.exp(coeffs[1])
                    sigma_min = -coeffs[0]

                    if sigma_min > 1e-10:
                        eta_crit = np.log(2) / sigma_min * 1000  # ms
                    else:
                        eta_crit = 0.0
                        sigma_min = 0.0
                        cfr_0 = 0.0

                    print(f"    特征时间尺度:")
                    print(f"      η_crit = {eta_crit:.2f} ms")
                    print(f"      σ_min = {sigma_min:.4f} s⁻¹")
                else:
                    eta_crit = 0.0
                    sigma_min = 0.0
                    cfr_0 = 0.0

                # 计算协调增益
                dt_std = t_std[1] - t_std[0]

                for key, eta_ms_val in eta_keys.items():
                    eta_samples = int(np.round(eta_ms_val / (dt_std * 1000)))
                    if eta_samples < 1:
                        eta_samples = 1
                    if eta_samples >= len(t_std) // 2:
                        continue

                    gamma, cfr, tlr_a, tlr_b = analyzer.compute_coordination_gain(eta_samples)

                    if key == '10ms':
                        interpretation = "建设性协调" if gamma > 1.05 else ("接近独立" if gamma > 0.95 else "破坏性协调")
                        print(f"    协调增益: η = {eta_ms_val} ms, Γ = {gamma:.4f} ({interpretation})")

                    all_results[pair_name][f'gamma_{key}'].append(gamma)
                    all_results[pair_name][f'cfr_{key}'].append(cfr)

                    if key == '10ms':
                        all_results[pair_name]['tlr_a_10ms'].append(tlr_a)
                        all_results[pair_name]['tlr_b_10ms'].append(tlr_b)

                # 存储基本信息
                all_results[pair_name]['case_names'].append(case_name)
                all_results[pair_name]['gfm_percent'].append(gfm_percent)
                all_results[pair_name]['epsilon_a'].append(analyzer.epsilon_a)
                all_results[pair_name]['epsilon_b'].append(analyzer.epsilon_b)
                all_results[pair_name]['eta_crit'].append(eta_crit)
                all_results[pair_name]['sigma_min'].append(sigma_min)
                all_results[pair_name]['cfr_0'].append(cfr_0)

            print(f"  ✓ {case_name} 处理完成")

        except Exception as e:
            print(f"  ✗ 错误: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    return all_results


def print_summary_report(all_results, node_pairs):
    """打印汇总报告"""
    print("\n" + "=" * 140)
    print("CFR分析汇总报告（多节点对比）")
    print("=" * 140)

    for node_a_idx, node_b_idx, pair_name in node_pairs:
        results = all_results[pair_name]
        print(f"\n{'=' * 140}")
        print(f"节点对: {pair_name} (节点{node_a_idx+1} vs 节点{node_b_idx+1})")
        print("=" * 140)

        print(f"\n{'配置':<20} {'η_crit(ms)':<12} {'σ_min(s⁻¹)':<12} {'CFR_0':<10} {'Γ@10ms':<10} {'CFR@10ms':<10}")
        print("-" * 100)

        for i, name in enumerate(results['case_names']):
            print(f"{name:<20} {results['eta_crit'][i]:<12.2f} {results['sigma_min'][i]:<12.4f} "
                  f"{results['cfr_0'][i]:<10.4f} {results['gamma_10ms'][i]:<10.4f} {results['cfr_10ms'][i]:<10.4f}")

        # 找最优配置
        print("\n最优配置:")
        best_eta_idx = np.argmax(results['eta_crit'])
        best_sigma_idx = np.argmin(results['sigma_min'])
        best_gamma_idx = np.argmax(results['gamma_10ms'])

        print(f"  最长协调时间: {results['case_names'][best_eta_idx]} (η_crit = {results['eta_crit'][best_eta_idx]:.2f} ms)")
        print(f"  最慢衰减率: {results['case_names'][best_sigma_idx]} (σ_min = {results['sigma_min'][best_sigma_idx]:.4f} s⁻¹)")
        print(f"  最强协调增益: {results['case_names'][best_gamma_idx]} (Γ = {results['gamma_10ms'][best_gamma_idx]:.4f})")

    # 跨节点对对比
    print("\n" + "=" * 140)
    print("跨节点对对比（Γ@10ms）")
    print("=" * 140)

    print(f"\n{'配置':<20}", end='')
    for _, _, pair_name in node_pairs:
        print(f"{pair_name + ' Γ@10ms':<20}", end='')
    print()
    print("-" * 140)

    for i in range(len(CASES)):
        case_name = CASES[i][0]
        print(f"{case_name:<20}", end='')
        for _, _, pair_name in node_pairs:
            results = all_results[pair_name]
            gamma = results['gamma_10ms'][i]
            print(f"{gamma:<20.4f}", end='')
        print()

    print("\n" + "=" * 140)


def generate_latex_tables(all_results, node_pairs, output_dir):
    """生成LaTeX格式的对比表"""
    latex_lines = []

    latex_lines.append("% CFR分析结果对比表（多节点）")
    latex_lines.append("\\begin{table}[htbp]")
    latex_lines.append("\\centering")
    latex_lines.append("\\caption{CFR指标对比（多节点对）}")
    latex_lines.append("\\label{tab:cfr_multi_nodes}")
    latex_lines.append("\\begin{tabular}{c|ccc|ccc|ccc}")
    latex_lines.append("\\hline")
    latex_lines.append("\\multirow{2}{*}{GFM(\\%)} & \\multicolumn{3}{c|}{节点1 vs 节点11} & \\multicolumn{3}{c|}{节点3 vs 节点11} & \\multicolumn{3}{c}{节点6 vs 节点11} \\\\")
    latex_lines.append("\\cline{2-10}")
    latex_lines.append(" & $\epsilon_A$ & $\Gamma_{10ms}$ & $\eta_{crit}$ & $\epsilon_A$ & $\Gamma_{10ms}$ & $\eta_{crit}$ & $\epsilon_A$ & $\Gamma_{10ms}$ & $\eta_{crit}$ \\\\\\hline")

    for i in range(len(CASES)):
        percent = all_results['Node1_vs_Node11']['gfm_percent'][i]
        line = f"{percent} "

        for _, _, pair_name in node_pairs:
            results = all_results[pair_name]
            eps_a = results['epsilon_a'][i]
            gamma = results['gamma_10ms'][i]
            eta_crit = results['eta_crit'][i]
            line += f"& {eps_a:.6f} & {gamma:.4f} & {eta_crit:.1f} "

        line += "\\\\"
        latex_lines.append(line)

    latex_lines.append("\\hline")
    latex_lines.append("\\end{tabular}")
    latex_lines.append("\\end{table}")

    latex_content = "\n".join(latex_lines)

    # 保存文件
    latex_path = Path(output_dir) / 'cfr_results_multi_nodes.tex'
    with open(latex_path, 'w', encoding='utf-8') as f:
        f.write(latex_content)

    print(f"\n✓ LaTeX表格已保存: {latex_path}")

    return latex_content


if __name__ == "__main__":
    print("\n" + "=" * 100)
    print("CFR分析工具（多节点对比版本）")
    print("=" * 100)

    Path(OUTPUT_DIR).mkdir(exist_ok=True)

    all_results = process_all_cases(CASES, NODE_PAIRS, OUTPUT_DIR, TARGET_SAMPLING_RATE)

    if all_results and len(all_results[NODE_PAIRS[0][2]]['case_names']) > 0:
        print_summary_report(all_results, NODE_PAIRS)
        latex_content = generate_latex_tables(all_results, NODE_PAIRS, OUTPUT_DIR)

    print("\n分析完成")
    print("=" * 100)
