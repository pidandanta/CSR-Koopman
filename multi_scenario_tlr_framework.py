#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-Scenario TLR-DeepKoopman Comparison Framework (WITH MODEL SAVING)
修改版：包含模型保存功能，可供后续特征值分析使用
"""

import warnings

warnings.filterwarnings('ignore')

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import os

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

print("=" * 80)
print("MULTI-SCENARIO TLR-DEEPKOOPMAN COMPARISON FRAMEWORK (WITH MODEL SAVING)")
print("=" * 80)


# ==================== Helper Functions ====================

def create_sequences(data, t_in, t_out):
    """创建序列"""
    X, Y = [], []
    for i in range(data.shape[1] - t_in - t_out + 1):
        X.append(data[:, i:i + t_in])
        Y.append(data[:, i + t_in:i + t_in + t_out])
    return np.array(X), np.array(Y)


def compute_pearson_corr(x, y):
    """Compute Pearson correlation"""
    x = np.atleast_1d(x - np.mean(x))
    y = np.atleast_1d(y - np.mean(y))
    numerator = np.sum(x * y)
    denominator = np.sqrt(np.sum(x ** 2) * np.sum(y ** 2)) + 1e-8
    return numerator / denominator


def compute_ref_tlr(freq_data, t_graph, eta=5):
    """Pre-compute reference TLR from EMT data"""
    transient_mask = (t_graph >= 10.0) & (t_graph <= 11.5)
    idx_tr = np.where(transient_mask)[0]

    if len(idx_tr) < eta + 1:
        return 0.0, transient_mask

    df_gfm = freq_data[1, idx_tr[:-eta]] - freq_data[1, idx_tr[eta:]]
    df_gfl = freq_data[2, idx_tr[:-eta]] - freq_data[2, idx_tr[eta:]]

    ref_corr = compute_pearson_corr(df_gfm, df_gfl)
    return ref_corr, transient_mask


def load_and_preprocess(filepath):
    """加载和预处理数据"""
    try:
        data = sio.loadmat(filepath)

        t_graph = data['t_graph'].squeeze()
        w_out = data['w_out']
        wcoi_out = data['wcoi_out'].squeeze()

        n_tot = int(data['n_tot'][0, 0])
        n_gfm = int(data['n_gfm'][0, 0])
        n_gfl = int(data['n_gfl'][0, 0])

        # 频率转换
        f_coi_hz = wcoi_out / (2 * np.pi)
        f_gfm_hz = w_out[0, :] / (2 * np.pi)
        f_gfl_hz = w_out[10, :] / (2 * np.pi)

        freq_data = np.array([f_coi_hz, f_gfm_hz, f_gfl_hz])
        freq_mean = freq_data.mean(axis=1, keepdims=True)
        freq_std = freq_data.std(axis=1, keepdims=True) + 1e-8
        freq_normalized = (freq_data - freq_mean) / freq_std

        return {
            'success': True,
            'freq_data': freq_data,
            'freq_normalized': freq_normalized,
            'freq_mean': freq_mean,
            'freq_std': freq_std,
            't_graph': t_graph,
            'n_tot': n_tot,
            'n_gfm': n_gfm,
            'n_gfl': n_gfl,
            'error': None
        }
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }


# ==================== Configuration ====================

data_dir = r"D:\82261\KoopmanLab-main\KoopmanLab-main\data"

scenarios = {
    'case1': {
        'filepath': os.path.join(data_dir, 'case1.mat'),
        'description': 'Base Case 1'
    },
    'case4': {
        'filepath': os.path.join(data_dir, 'case4.mat'),
        'description': 'Base Case 4'
    }
}

gfm_penetrations = {
    0: os.path.join(data_dir, 'case4_GFM_0.mat'),
    20: os.path.join(data_dir, 'case4_GFM_20.mat'),
    40: os.path.join(data_dir, 'case4_GFM_40.mat'),
    60: os.path.join(data_dir, 'case4_GFM_60.mat'),
    80: os.path.join(data_dir, 'case4_GFM_80.mat'),
    100: os.path.join(data_dir, 'case4_GFM_100.mat'),
}


# ==================== Model Definition ====================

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


def tlr_loss(pred, ref_corr, eta=5):
    """TLR loss function"""
    if pred.shape[-1] < eta + 1:
        return torch.tensor(0.0, device=pred.device)

    df_gfm = pred[:, 1, :-eta] - pred[:, 1, eta:]
    df_gfl = pred[:, 2, :-eta] - pred[:, 2, eta:]

    df_gfm = df_gfm - df_gfm.mean(dim=-1, keepdim=True)
    df_gfl = df_gfl - df_gfl.mean(dim=-1, keepdim=True)

    numerator = torch.sum(df_gfm * df_gfl, dim=-1)
    denom_gfm = torch.sqrt(torch.sum(df_gfm ** 2, dim=-1) + 1e-8)
    denom_gfl = torch.sqrt(torch.sum(df_gfl ** 2, dim=-1) + 1e-8)

    corr = numerator / (denom_gfm * denom_gfl + 1e-8)
    return torch.mean((corr - ref_corr) ** 2)


# ==================== Training Function ====================

def train_koopman_tlr(freq_normalized, ref_corr, scenario_name,
                      epochs=50, lambda_tlr=1e-4, eta_tlr=5, batch_size=32):
    """训练KON+TLR模型"""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T_in, T_out = 50, 10

    # 创建序列
    X, Y = create_sequences(freq_normalized, T_in, T_out)

    X_tensor = torch.FloatTensor(X).to(device)
    Y_tensor = torch.FloatTensor(Y).to(device)

    train_size = int(0.8 * len(X_tensor))
    X_train, X_val = X_tensor[:train_size], X_tensor[train_size:]
    Y_train, Y_val = Y_tensor[:train_size], Y_tensor[train_size:]

    train_loader = DataLoader(TensorDataset(X_train, Y_train),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, Y_val),
                            batch_size=batch_size, shuffle=False)

    # 模型和优化器
    model = SimpleKoopmanNet(T_in, T_out, hidden_dim=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    criterion = nn.MSELoss()

    train_losses, val_losses, train_mse, train_tlr = [], [], [], []

    print(f"\n  Training {scenario_name}... (λ={lambda_tlr})")

    for epoch in range(epochs):
        model.train()
        train_loss, train_mse_val, train_tlr_val = 0.0, 0.0, 0.0

        for x, y in train_loader:
            optimizer.zero_grad()
            y_pred = model(x)

            mse = criterion(y_pred, y)
            tlr = tlr_loss(y_pred, ref_corr, eta=eta_tlr)
            loss = mse + lambda_tlr * tlr

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item() * x.size(0)
            train_mse_val += mse.item() * x.size(0)
            train_tlr_val += tlr.item() * x.size(0)

        train_loss /= len(X_train)
        train_mse_val /= len(X_train)
        train_tlr_val /= len(X_train)
        train_losses.append(train_loss)
        train_mse.append(train_mse_val)
        train_tlr.append(train_tlr_val)

        # 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                y_pred = model(x)
                mse = criterion(y_pred, y)
                tlr = tlr_loss(y_pred, ref_corr, eta=eta_tlr)
                loss = mse + lambda_tlr * tlr
                val_loss += loss.item() * x.size(0)

        val_loss /= len(X_val)
        val_losses.append(val_loss)
        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch + 1:3d}/{epochs} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")

    # 获取预测
    model.eval()
    all_predictions = []
    with torch.no_grad():
        for x, y in DataLoader(TensorDataset(X_tensor, Y_tensor), batch_size=32):
            y_pred = model(x)
            all_predictions.append(y_pred.cpu().numpy())

    predictions = np.concatenate(all_predictions, axis=0)

    return {
        'model': model,
        'predictions': predictions,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_mse': train_mse,
        'train_tlr': train_tlr,
        'device': device,
        'Y_tensor': Y_tensor
    }


# ==================== Main Execution ====================

print("\n" + "=" * 80)
print("LOADING AND PROCESSING DATA")
print("=" * 80)

all_results = {}
scenario_comparison = []

# 处理基础案例
for scenario_name, scenario_info in scenarios.items():
    print(f"\nProcessing {scenario_name}...")

    result = load_and_preprocess(scenario_info['filepath'])

    if not result['success']:
        print(f"  ✗ Failed to load: {result['error']}")
        continue

    print(f"  ✓ Loaded successfully")
    print(f"    - Duration: {result['t_graph'][-1]:.2f}s")

    # 计算参考TLR
    ref_corr, _ = compute_ref_tlr(result['freq_data'], result['t_graph'], eta=5)
    print(f"    - Reference correlation: {ref_corr:.6f}")

    # 训练模型
    training_result = train_koopman_tlr(
        result['freq_normalized'], ref_corr, scenario_name,
        epochs=50, lambda_tlr=1e-4
    )

    # 计算性能指标
    pred_freq = training_result['predictions'] * result['freq_std'][:, np.newaxis, np.newaxis] + \
                result['freq_mean'][:, np.newaxis, np.newaxis]

    targets = training_result['Y_tensor'].cpu().numpy() * result['freq_std'][:, np.newaxis, np.newaxis] + \
              result['freq_mean'][:, np.newaxis, np.newaxis]

    error = pred_freq - targets
    rmse = np.sqrt(np.mean(error ** 2))
    mae = np.mean(np.abs(error))

    all_results[scenario_name] = {
        'data': result,
        'training': training_result,
        'rmse': rmse,
        'mae': mae,
        'ref_corr': ref_corr
    }

    print(f"  ✓ Training completed")
    print(f"    - RMSE: {rmse:.6f} Hz")
    print(f"    - MAE: {mae:.6f} Hz")

    scenario_comparison.append({
        'Scenario': scenario_name,
        'GFM_%': 'N/A',
        'RMSE': f'{rmse:.6f}',
        'MAE': f'{mae:.6f}',
        'Ref_Corr': f'{ref_corr:.6f}'
    })

# 处理GFM渗透率场景
print("\n" + "=" * 80)
print("PROCESSING GFM PENETRATION SCENARIOS")
print("=" * 80)

gfm_results = {}

for gfm_pen, filepath in gfm_penetrations.items():
    print(f"\nProcessing GFM {gfm_pen}%...")

    result = load_and_preprocess(filepath)

    if not result['success']:
        print(f"  ✗ Failed to load: {result['error']}")
        continue

    print(f"  ✓ Loaded successfully")

    # 计算参考TLR
    ref_corr, _ = compute_ref_tlr(result['freq_data'], result['t_graph'], eta=5)
    print(f"    - Reference correlation: {ref_corr:.6f}")

    # 训练模型
    training_result = train_koopman_tlr(
        result['freq_normalized'], ref_corr, f'GFM_{gfm_pen}pct',
        epochs=50, lambda_tlr=1e-4
    )

    # 计算性能指标
    pred_freq = training_result['predictions'] * result['freq_std'][:, np.newaxis, np.newaxis] + \
                result['freq_mean'][:, np.newaxis, np.newaxis]

    targets = training_result['Y_tensor'].cpu().numpy() * result['freq_std'][:, np.newaxis, np.newaxis] + \
              result['freq_mean'][:, np.newaxis, np.newaxis]

    error = pred_freq - targets
    rmse = np.sqrt(np.mean(error ** 2))
    mae = np.mean(np.abs(error))

    gfm_results[gfm_pen] = {
        'data': result,
        'training': training_result,
        'rmse': rmse,
        'mae': mae,
        'ref_corr': ref_corr
    }

    print(f"  ✓ Training completed")
    print(f"    - RMSE: {rmse:.6f} Hz")
    print(f"    - MAE: {mae:.6f} Hz")

    scenario_comparison.append({
        'Scenario': f'case4_GFM_{gfm_pen}',
        'GFM_%': gfm_pen,
        'RMSE': f'{rmse:.6f}',
        'MAE': f'{mae:.6f}',
        'Ref_Corr': f'{ref_corr:.6f}'
    })

# ==================== Save Models ====================
print("\n" + "=" * 80)
print("SAVING TRAINED MODELS")
print("=" * 80)

checkpoint_dir = Path('./tlr_checkpoints')
checkpoint_dir.mkdir(parents=True, exist_ok=True)

# 保存基础场景模型
for scenario_name, result in all_results.items():
    model = result['training']['model']

    # 将模型移到CPU进行保存
    model.cpu()

    checkpoint_path = checkpoint_dir / f'koopman_tlr_{scenario_name}.pth'
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'metadata': {
            'scenario': scenario_name,
            'lambda_tlr': 1e-4,
            'eta_tlr': 5,
            'epochs': 50,
            'ref_corr': result['ref_corr'],
            'rmse': result['rmse'],
            'mae': result['mae']
        }
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"✓ Saved: {checkpoint_path}")

# 保存GFM渗透率场景模型
for gfm_pen, result in gfm_results.items():
    model = result['training']['model']

    model.cpu()

    checkpoint_path = checkpoint_dir / f'koopman_tlr_case4_gfm_{gfm_pen}pct.pth'
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'metadata': {
            'scenario': f'case4_GFM_{gfm_pen}',
            'gfm_penetration': gfm_pen,
            'lambda_tlr': 1e-4,
            'eta_tlr': 5,
            'epochs': 50,
            'ref_corr': result['ref_corr'],
            'rmse': result['rmse'],
            'mae': result['mae']
        }
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"✓ Saved: {checkpoint_path}")

print(f"\n✓✓✓ All models saved in: {checkpoint_dir}")

# ==================== Generate Comparison Table ====================

print("\n" + "=" * 80)
print("MULTI-SCENARIO PERFORMANCE COMPARISON")
print("=" * 80)

df_comparison = pd.DataFrame(scenario_comparison)
print("\n" + df_comparison.to_string(index=False))

# 保存表格
df_comparison.to_csv('multi_scenario_tlr_comparison.csv', index=False)
print("\n✓ Saved: multi_scenario_tlr_comparison.csv")

# ==================== Visualization ====================

print("\n" + "=" * 80)
print("GENERATING VISUALIZATION")
print("=" * 80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. RMSE对比
ax = axes[0, 0]
scenarios_list = df_comparison['Scenario'].tolist()
rmse_vals = [float(x) for x in df_comparison['RMSE'].tolist()]
colors = ['#1f77b4' if 'case' in s and 'GFM' not in s else '#ff7f0e' if 'GFM_0' in s or 'GFM_20' in s or 'GFM_40' in s
else '#2ca02c' if 'GFM_60' in s or 'GFM_80' in s else '#d62728' for s in scenarios_list]
ax.bar(range(len(scenarios_list)), rmse_vals, color=colors, alpha=0.7, edgecolor='black')
ax.set_ylabel('RMSE (Hz)', fontsize=11, fontweight='bold')
ax.set_title('RMSE Comparison Across Scenarios', fontsize=12, fontweight='bold')
ax.set_xticks(range(len(scenarios_list)))
ax.set_xticklabels(scenarios_list, rotation=45, ha='right', fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

# 2. MAE对比
ax = axes[0, 1]
mae_vals = [float(x) for x in df_comparison['MAE'].tolist()]
ax.bar(range(len(scenarios_list)), mae_vals, color=colors, alpha=0.7, edgecolor='black')
ax.set_ylabel('MAE (Hz)', fontsize=11, fontweight='bold')
ax.set_title('MAE Comparison Across Scenarios', fontsize=12, fontweight='bold')
ax.set_xticks(range(len(scenarios_list)))
ax.set_xticklabels(scenarios_list, rotation=45, ha='right', fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

# 3. GFM渗透率vs RMSE
ax = axes[1, 0]
gfm_pens = sorted([p for p in gfm_results.keys()])
gfm_rmses = [gfm_results[p]['rmse'] for p in gfm_pens]
ax.plot(gfm_pens, gfm_rmses, 'o-', linewidth=2.5, markersize=8, color='#2ca02c')
ax.fill_between(gfm_pens, gfm_rmses, alpha=0.2, color='green')
ax.set_xlabel('GFM Penetration (%)', fontsize=11, fontweight='bold')
ax.set_ylabel('RMSE (Hz)', fontsize=11, fontweight='bold')
ax.set_title('KON+TLR Performance vs GFM Penetration', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

# 4. 参考相关系数
ax = axes[1, 1]
all_corrs = [float(x) for x in df_comparison['Ref_Corr'].tolist()]
ax.bar(range(len(scenarios_list)), all_corrs, color=colors, alpha=0.7, edgecolor='black')
ax.set_ylabel('Reference Correlation', fontsize=11, fontweight='bold')
ax.set_title('GFM-GFL Reference Correlation', fontsize=12, fontweight='bold')
ax.set_xticks(range(len(scenarios_list)))
ax.set_xticklabels(scenarios_list, rotation=45, ha='right', fontsize=9)
ax.grid(True, alpha=0.3, axis='y')
ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)

plt.tight_layout()
plt.savefig('multi_scenario_comparison.png', dpi=200, bbox_inches='tight')
print("✓ Saved: multi_scenario_comparison.png")
plt.close()

# ==================== Summary ====================

print("\n" + "=" * 80)
print("✓✓✓ ANALYSIS COMPLETE!")
print("=" * 80)
print("\nGenerated Files:")
print("  1. multi_scenario_tlr_comparison.csv     (对比表)")
print("  2. multi_scenario_comparison.png         (对比图)")
print("  3. tlr_checkpoints/                      (保存的8个模型)")
print(f"     ├── koopman_tlr_case1.pth")
print(f"     ├── koopman_tlr_case4.pth")
print(f"     ├── koopman_tlr_case4_gfm_0pct.pth")
print(f"     ├── koopman_tlr_case4_gfm_20pct.pth")
print(f"     ├── koopman_tlr_case4_gfm_40pct.pth")
print(f"     ├── koopman_tlr_case4_gfm_60pct.pth")
print(f"     ├── koopman_tlr_case4_gfm_80pct.pth")
print(f"     └── koopman_tlr_case4_gfm_100pct.pth")
print("\nKey Statistics:")
print(f"  - Base cases analyzed: {len(all_results)}")
print(f"  - GFM penetration levels: {len(gfm_results)}")
print(f"  - Total scenarios: {len(scenario_comparison)}")
print("\nNext Step:")
print("  运行 python extract_koopman_eigenvalues.py 进行特征值分析")
print("=" * 80)