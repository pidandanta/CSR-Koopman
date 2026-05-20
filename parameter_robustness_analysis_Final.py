#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive RQA Parameter Robustness Analysis
合并版：包含 ε, η, d 敏感性分析 + Case1 vs Case4 对比
导出完整的 MATLAB 数据文件
"""

import warnings

warnings.filterwarnings('ignore')

import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.spatial.distance import pdist, squareform
import os

# 设置绘图参数
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 11

# 配色方案
colors = {
    'Near': '#d62728',
    'Mid': '#ff7f0e',
    'Far': '#1f77b4'
}

print("=" * 70)
print("Comprehensive RQA Parameter Robustness Analysis")
print("=" * 70)


# ==================== 核心函数 ====================

def time_delay_embedding(signal, d, tau=1):
    """时间延迟嵌入"""
    n = len(signal)
    m = n - (d - 1) * tau
    embedded = np.zeros((m, d))
    for i in range(d):
        embedded[:, i] = signal[i * tau:i * tau + m]
    return embedded


def compute_recurrence_matrix(trajectory, epsilon):
    """计算递归矩阵"""
    distances = squareform(pdist(trajectory, metric='euclidean'))
    recurrence = (distances <= epsilon).astype(int)
    return recurrence


def compute_joint_recurrence(data, d=3, tau=1, epsilon=None, epsilon_quantile=0.10):
    """计算联合递归矩阵"""
    traj_gfm = time_delay_embedding(data[:, 0], d, tau)
    traj_gfl = time_delay_embedding(data[:, 1], d, tau)

    if epsilon is None:
        dist_gfm = pdist(traj_gfm, metric='euclidean')
        dist_gfl = pdist(traj_gfl, metric='euclidean')
        eps_gfm = np.percentile(dist_gfm, epsilon_quantile * 100)
        eps_gfl = np.percentile(dist_gfl, epsilon_quantile * 100)
    else:
        eps_gfm = eps_gfl = epsilon

    R_gfm = compute_recurrence_matrix(traj_gfm, eps_gfm)
    R_gfl = compute_recurrence_matrix(traj_gfl, eps_gfl)
    R_joint = R_gfm * R_gfl

    return R_joint


def compute_CSR(R_joint, eta):
    """计算 Coupled State Recurrence (向量化优化版)"""
    T = R_joint.shape[0]
    if eta >= T:
        return 0.0

    if T > 500:
        sample_step = 5
        time_indices = np.arange(0, T - eta, sample_step)
    else:
        time_indices = np.arange(T - eta)

    csr_values = []

    for t in time_indices:
        recurrent_mask = R_joint[t, :] == 1
        recurrent_indices = np.where(recurrent_mask)[0]

        if len(recurrent_indices) == 0:
            continue

        valid_mask = (recurrent_indices + eta) < T
        valid_indices = recurrent_indices[valid_mask]

        if len(valid_indices) == 0:
            continue

        future_recurrent = R_joint[t + eta, valid_indices + eta] == 1
        persistence_rate = np.sum(future_recurrent) / len(valid_indices)
        csr_values.append(persistence_rate)

    return np.mean(csr_values) if len(csr_values) > 0 else 0.0


def compute_laminarity(R_joint, v_min=2):
    """计算 Laminarity"""
    T = R_joint.shape[0]
    vertical_lengths = []

    for j in range(T):
        current_length = 0
        for i in range(T):
            if R_joint[i, j] == 1:
                current_length += 1
            else:
                if current_length >= v_min:
                    vertical_lengths.append(current_length)
                current_length = 0
        if current_length >= v_min:
            vertical_lengths.append(current_length)

    if len(vertical_lengths) == 0:
        return 0.0

    total_recurrence = np.sum(R_joint)
    vertical_recurrence = np.sum(vertical_lengths)
    LAM = vertical_recurrence / total_recurrence if total_recurrence > 0 else 0.0

    return LAM


def compute_coordination_gain(data, d=3, tau=1, epsilon_quantile=0.10, eta=5):
    """计算 Coordination Gain"""
    R_joint = compute_joint_recurrence(data, d, tau, epsilon=None,
                                       epsilon_quantile=epsilon_quantile)

    traj_gfm = time_delay_embedding(data[:, 0], d, tau)
    traj_gfl = time_delay_embedding(data[:, 1], d, tau)

    dist_gfm = pdist(traj_gfm, metric='euclidean')
    dist_gfl = pdist(traj_gfl, metric='euclidean')
    eps_gfm = np.percentile(dist_gfm, epsilon_quantile * 100)
    eps_gfl = np.percentile(dist_gfl, epsilon_quantile * 100)

    R_gfm = compute_recurrence_matrix(traj_gfm, eps_gfm)
    R_gfl = compute_recurrence_matrix(traj_gfl, eps_gfl)

    CSR = compute_CSR(R_joint, eta)
    TLR_gfm = compute_CSR(R_gfm, eta)
    TLR_gfl = compute_CSR(R_gfl, eta)

    denominator = TLR_gfm * TLR_gfl
    if denominator > 1e-6:
        Gamma = CSR / denominator
    else:
        Gamma = 1.0

    return Gamma, CSR


def compute_coordination_laminarity(data, d=3, tau=1, epsilon_quantile=0.10):
    """计算联合递归的 Laminarity"""
    R_joint = compute_joint_recurrence(data, d, tau, epsilon=None,
                                       epsilon_quantile=epsilon_quantile)
    return compute_laminarity(R_joint, v_min=2)


def bootstrap_metric(data, metric_func, n_bootstrap=50, **kwargs):
    """Bootstrap 置信区间"""
    bootstrap_vals = []
    n_samples = len(data)

    for _ in range(n_bootstrap):
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        resampled_data = data[indices, :]

        try:
            val = metric_func(resampled_data, **kwargs)
            if isinstance(val, tuple):
                val = val[0]
            if not np.isnan(val):
                bootstrap_vals.append(val)
        except:
            continue

    if len(bootstrap_vals) < 10:
        return np.nan, np.nan, np.nan

    bootstrap_vals = np.array(bootstrap_vals)
    mean = np.mean(bootstrap_vals)
    lower = np.percentile(bootstrap_vals, 2.5)
    upper = np.percentile(bootstrap_vals, 97.5)

    return mean, lower, upper


def load_case_data(case_name, data_dir=r"D:\82261\KoopmanLab-main\KoopmanLab-main\data"):
    """加载 case 数据"""
    data_path = os.path.join(data_dir, f"{case_name}.mat")

    try:
        data = sio.loadmat(data_path)
        print(f"✓ Loading {case_name}.mat...")

        t_graph = data['t_graph'].squeeze() if 't_graph' in data else np.arange(0, 100, 0.01)
        w_out = data['w_out'] if 'w_out' in data else data.get('w', None)

        if w_out is None:
            raise ValueError(f"Required field 'w_out' not found")

        f_gfm_far = w_out[0, :] / (2 * np.pi)
        f_gfm_mid = w_out[2, :] / (2 * np.pi)
        f_gfm_near = w_out[5, :] / (2 * np.pi)
        f_gfl = w_out[10, :] / (2 * np.pi)

        idx_analysis = np.where((t_graph >= 10.0) & (t_graph <= 12.0))[0]

        data_far = np.column_stack([f_gfm_far[idx_analysis], f_gfl[idx_analysis]])
        data_mid = np.column_stack([f_gfm_mid[idx_analysis], f_gfl[idx_analysis]])
        data_near = np.column_stack([f_gfm_near[idx_analysis], f_gfl[idx_analysis]])

        datasets = {'Far': data_far, 'Mid': data_mid, 'Near': data_near}

        print(f"  - Data points: {len(idx_analysis)}")
        return datasets

    except Exception as e:
        print(f"✗ Error loading {case_name}: {e}")
        return None


# ==================== 主分析流程 ====================

# 1. 加载数据
print("\n" + "=" * 70)
print("Loading data...")
print("=" * 70)

datasets_case4 = load_case_data('case4')
datasets_case1 = load_case_data('case1')

if datasets_case4 is None or datasets_case1 is None:
    print("✗ Data loading failed. Exiting...")
    exit(1)

# ==================== Part 1: Case4 完整分析 ====================

print("\n" + "=" * 70)
print("Part 1: Case 4 Parameter Sensitivity Analysis")
print("=" * 70)

# 参数范围
epsilon_quantiles = np.arange(0.05, 0.26, 0.025)
eta_range = np.arange(5, 51, 5)
d_range = np.arange(2, 7, 1)

# 存储结果
results_epsilon = {scenario: {'mean': [], 'lower': [], 'upper': []}
                   for scenario in ['Far', 'Mid', 'Near']}
results_eta = {scenario: {'mean': [], 'lower': [], 'upper': []}
               for scenario in ['Far', 'Mid', 'Near']}
results_d = {scenario: {'mean': [], 'lower': [], 'upper': []}
             for scenario in ['Far', 'Mid', 'Near']}

# 1.1 Epsilon 敏感性
print("\n[1/3] Analyzing ε sensitivity (Case 4)...")
for eps_q in epsilon_quantiles:
    print(f"  ε = {eps_q:.3f}...", end=' ')
    for scenario, data in datasets_case4.items():
        mean, lower, upper = bootstrap_metric(
            data, compute_coordination_gain, n_bootstrap=50,
            d=3, tau=1, epsilon_quantile=eps_q, eta=10
        )
        results_epsilon[scenario]['mean'].append(mean)
        results_epsilon[scenario]['lower'].append(lower)
        results_epsilon[scenario]['upper'].append(upper)
    print("✓")

# 1.2 Eta 敏感性
print("\n[2/3] Analyzing η sensitivity (Case 4)...")
for eta in eta_range:
    print(f"  η = {eta}...", end=' ')
    for scenario, data in datasets_case4.items():
        mean, lower, upper = bootstrap_metric(
            data, compute_coordination_gain, n_bootstrap=50,
            d=3, tau=1, epsilon_quantile=0.10, eta=int(eta)
        )
        results_eta[scenario]['mean'].append(mean)
        results_eta[scenario]['lower'].append(lower)
        results_eta[scenario]['upper'].append(upper)
    print("✓")

# 1.3 d 敏感性 (LAM)
print("\n[3/3] Analyzing d sensitivity (Case 4, LAM)...")
for d in d_range:
    print(f"  d = {d}...", end=' ')
    for scenario, data in datasets_case4.items():
        mean, lower, upper = bootstrap_metric(
            data, compute_coordination_laminarity, n_bootstrap=50,
            d=int(d), tau=1, epsilon_quantile=0.10
        )
        results_d[scenario]['mean'].append(mean)
        results_d[scenario]['lower'].append(lower)
        results_d[scenario]['upper'].append(upper)
    print("✓")

# ==================== Part 2: Case 对比分析 ====================

print("\n" + "=" * 70)
print("Part 2: Case 1 vs Case 4 Comparison (LAM)")
print("=" * 70)

results_case1 = {scenario: {'mean': [], 'lower': [], 'upper': []}
                 for scenario in ['Far', 'Mid', 'Near']}
results_case4_lam = {scenario: {'mean': [], 'lower': [], 'upper': []}
                     for scenario in ['Far', 'Mid', 'Near']}

print("\n[1/2] Analyzing Case 1...")
for d in d_range:
    print(f"  d = {d}...", end=' ')
    for scenario, data in datasets_case1.items():
        mean, lower, upper = bootstrap_metric(
            data, compute_coordination_laminarity, n_bootstrap=50,
            d=int(d), tau=1, epsilon_quantile=0.10
        )
        results_case1[scenario]['mean'].append(mean)
        results_case1[scenario]['lower'].append(lower)
        results_case1[scenario]['upper'].append(upper)
    print("✓")

print("\n[2/2] Analyzing Case 4...")
for d in d_range:
    print(f"  d = {d}...", end=' ')
    for scenario, data in datasets_case4.items():
        mean, lower, upper = bootstrap_metric(
            data, compute_coordination_laminarity, n_bootstrap=50,
            d=int(d), tau=1, epsilon_quantile=0.10
        )
        results_case4_lam[scenario]['mean'].append(mean)
        results_case4_lam[scenario]['lower'].append(lower)
        results_case4_lam[scenario]['upper'].append(upper)
    print("✓")

# ==================== 导出 MATLAB 数据 ====================

print("\n" + "=" * 70)
print("Exporting comprehensive results to MATLAB...")
print("=" * 70)

matlab_export = {
    # 参数范围
    'epsilon_quantiles': epsilon_quantiles * 100,  # 转换为百分比
    'eta_range': eta_range,
    'd_range': d_range,

    # Case 4 - Epsilon 敏感性
    'case4_eps_Far_mean': np.array(results_epsilon['Far']['mean']),
    'case4_eps_Far_lower': np.array(results_epsilon['Far']['lower']),
    'case4_eps_Far_upper': np.array(results_epsilon['Far']['upper']),
    'case4_eps_Mid_mean': np.array(results_epsilon['Mid']['mean']),
    'case4_eps_Mid_lower': np.array(results_epsilon['Mid']['lower']),
    'case4_eps_Mid_upper': np.array(results_epsilon['Mid']['upper']),
    'case4_eps_Near_mean': np.array(results_epsilon['Near']['mean']),
    'case4_eps_Near_lower': np.array(results_epsilon['Near']['lower']),
    'case4_eps_Near_upper': np.array(results_epsilon['Near']['upper']),

    # Case 4 - Eta 敏感性
    'case4_eta_Far_mean': np.array(results_eta['Far']['mean']),
    'case4_eta_Far_lower': np.array(results_eta['Far']['lower']),
    'case4_eta_Far_upper': np.array(results_eta['Far']['upper']),
    'case4_eta_Mid_mean': np.array(results_eta['Mid']['mean']),
    'case4_eta_Mid_lower': np.array(results_eta['Mid']['lower']),
    'case4_eta_Mid_upper': np.array(results_eta['Mid']['upper']),
    'case4_eta_Near_mean': np.array(results_eta['Near']['mean']),
    'case4_eta_Near_lower': np.array(results_eta['Near']['lower']),
    'case4_eta_Near_upper': np.array(results_eta['Near']['upper']),

    # Case 4 - d 敏感性 (LAM)
    'case4_d_Far_mean': np.array(results_d['Far']['mean']),
    'case4_d_Far_lower': np.array(results_d['Far']['lower']),
    'case4_d_Far_upper': np.array(results_d['Far']['upper']),
    'case4_d_Mid_mean': np.array(results_d['Mid']['mean']),
    'case4_d_Mid_lower': np.array(results_d['Mid']['lower']),
    'case4_d_Mid_upper': np.array(results_d['Mid']['upper']),
    'case4_d_Near_mean': np.array(results_d['Near']['mean']),
    'case4_d_Near_lower': np.array(results_d['Near']['lower']),
    'case4_d_Near_upper': np.array(results_d['Near']['upper']),

    # Case 1 - d 敏感性 (LAM)
    'case1_d_Far_mean': np.array(results_case1['Far']['mean']),
    'case1_d_Far_lower': np.array(results_case1['Far']['lower']),
    'case1_d_Far_upper': np.array(results_case1['Far']['upper']),
    'case1_d_Mid_mean': np.array(results_case1['Mid']['mean']),
    'case1_d_Mid_lower': np.array(results_case1['Mid']['lower']),
    'case1_d_Mid_upper': np.array(results_case1['Mid']['upper']),
    'case1_d_Near_mean': np.array(results_case1['Near']['mean']),
    'case1_d_Near_lower': np.array(results_case1['Near']['lower']),
    'case1_d_Near_upper': np.array(results_case1['Near']['upper']),
}

# 保存为 .mat 文件
output_filename = 'comprehensive_robustness_analysis.mat'
sio.savemat(output_filename, matlab_export)
print(f"✓ Saved: {output_filename}")

# ==================== 统计汇总 ====================

print("\n" + "=" * 70)
print("STATISTICAL SUMMARY")
print("=" * 70)

print("\n--- Case 4: ε Sensitivity (Γ_η) ---")
for scenario in ['Far', 'Mid', 'Near']:
    means = np.array(results_epsilon[scenario]['mean'])
    valid = means[~np.isnan(means)]
    if len(valid) > 0:
        print(f"{scenario:<6} Mean={np.mean(valid):.3f}, CV={np.std(valid) / np.mean(valid) * 100:.1f}%")

print("\n--- Case 4: η Sensitivity (Γ_η) ---")
for scenario in ['Far', 'Mid', 'Near']:
    means = np.array(results_eta[scenario]['mean'])
    valid = means[~np.isnan(means)]
    if len(valid) > 0:
        print(f"{scenario:<6} Mean={np.mean(valid):.3f}, CV={np.std(valid) / np.mean(valid) * 100:.1f}%")

print("\n--- Case 4: d Sensitivity (LAM) ---")
for scenario in ['Far', 'Mid', 'Near']:
    means = np.array(results_d[scenario]['mean'])
    valid = means[~np.isnan(means)]
    if len(valid) > 0:
        print(f"{scenario:<6} Mean={np.mean(valid):.4f}, CV={np.std(valid) / np.mean(valid) * 100:.1f}%")

print("\n--- Case 1 vs Case 4: LAM Comparison ---")
for scenario in ['Far', 'Mid', 'Near']:
    lam1 = np.mean(np.array(results_case1[scenario]['mean']))
    lam4 = np.mean(np.array(results_case4_lam[scenario]['mean']))
    print(f"{scenario:<6} Case1={lam1:.4f}, Case4={lam4:.4f}, Diff={lam1 - lam4:+.4f}")

print("\n" + "=" * 70)
print("✓✓✓ Analysis completed! ✓✓✓")
print("=" * 70)
print(f"\nMATLAB data file: {output_filename}")
print("Ready for visualization in MATLAB!")