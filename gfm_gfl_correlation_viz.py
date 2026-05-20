#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GFM-GFL Correlation Analysis (FIXED VERSION)
修复：预测数据维度问题导致相关性为0
"""

import warnings

warnings.filterwarnings('ignore')

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# ==================== Data Loading ====================
print("=" * 70)
print("GFM-GFL Correlation Analysis (FIXED)")
print("=" * 70)

# data_path = r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_0.mat"
# data_path = r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_20.mat"
# data_path = r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_40.mat"
# data_path = r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_60.mat"
data_path = r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_80.mat"
# data_path = r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case1.mat"
# data_path = r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4.mat"
data = sio.loadmat(data_path)

t_graph = data['t_graph'].squeeze()
w_out = data['w_out']
wcoi_out = data['wcoi_out'].squeeze()

f_coi_hz = wcoi_out / (2 * np.pi)
f_gfm_node1_hz = w_out[0, :] / (2 * np.pi)
f_gfl_node11_hz = w_out[10, :] / (2 * np.pi)

freq_data = np.array([f_coi_hz, f_gfm_node1_hz, f_gfl_node11_hz])
freq_mean = freq_data.mean(axis=1, keepdims=True)
freq_std = freq_data.std(axis=1, keepdims=True) + 1e-8
freq_normalized = (freq_data - freq_mean) / freq_std


# ==================== Reference TLR ====================
def compute_pearson_corr(x, y):
    """计算皮尔逊相关系数，处理1D/2D数组"""
    x = np.atleast_1d(x)
    y = np.atleast_1d(y)

    # 确保是1D
    if x.ndim > 1:
        x = x.flatten()
    if y.ndim > 1:
        y = y.flatten()

    x = x - np.mean(x)
    y = y - np.mean(y)
    numerator = np.sum(x * y)
    denominator = np.sqrt(np.sum(x ** 2) * np.sum(y ** 2)) + 1e-8
    return numerator / denominator


eta_tlr = 5
idx_tr = np.where((t_graph >= 10.0) & (t_graph <= 11.5))[0]
df_gfm_ref = freq_data[1, idx_tr[:-eta_tlr]] - freq_data[1, idx_tr[eta_tlr:]]
df_gfl_ref = freq_data[2, idx_tr[:-eta_tlr]] - freq_data[2, idx_tr[eta_tlr:]]
ref_corr = compute_pearson_corr(df_gfm_ref, df_gfl_ref)

print(f"✓ Reference correlation (EMT): {ref_corr:.6f}")

# ==================== Model Setup ====================
T_in, T_out = 50, 10


def create_sequences(data, t_in, t_out):
    X, Y = [], []
    for i in range(data.shape[1] - t_in - t_out + 1):
        X.append(data[:, i:i + t_in])
        Y.append(data[:, i + t_in:i + t_in + t_out])
    return np.array(X), np.array(Y)


X, Y = create_sequences(freq_normalized, T_in, T_out)
X_tensor = torch.FloatTensor(X)
Y_tensor = torch.FloatTensor(Y)

train_size = int(0.8 * len(X_tensor))
X_train, X_val = X_tensor[:train_size], X_tensor[train_size:]
Y_train, Y_val = Y_tensor[:train_size], Y_tensor[train_size:]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X_train = X_train.to(device)
X_val = X_val.to(device)
Y_train = Y_train.to(device)
Y_val = Y_val.to(device)

batch_size = 32
train_loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=batch_size, shuffle=True)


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
    """计算TLR损失"""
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


criterion = nn.MSELoss()

# ==================== Training ====================
print("\nTraining models...")

# KON+TLR
print("  Training KON+TLR (λ=1e-3)...")
model_tlr = SimpleKoopmanNet(T_in, T_out, hidden_dim=64).to(device)
optimizer = torch.optim.Adam(model_tlr.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

lambda_tlr = 1e-3
epochs = 50

for epoch in range(epochs):
    model_tlr.train()
    for x, y in train_loader:
        optimizer.zero_grad()
        y_pred = model_tlr(x)
        mse = criterion(y_pred, y)
        tlr = tlr_loss(y_pred, ref_corr, eta=eta_tlr)
        loss = mse + lambda_tlr * tlr
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_tlr.parameters(), 1.0)
        optimizer.step()
    scheduler.step()

print("  ✓ KON+TLR completed")

# Baseline KON
print("  Training Baseline KON (λ=0)...")
model_baseline = SimpleKoopmanNet(T_in, T_out, hidden_dim=64).to(device)
optimizer = torch.optim.Adam(model_baseline.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

for epoch in range(epochs):
    model_baseline.train()
    for x, y in train_loader:
        optimizer.zero_grad()
        y_pred = model_baseline(x)
        loss = criterion(y_pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_baseline.parameters(), 1.0)
        optimizer.step()
    scheduler.step()

print("  ✓ Baseline completed")

# ==================== Extract Transient Predictions ====================
print("\n" + "=" * 70)
print("Extracting transient window predictions...")
print("=" * 70)

# 关键修复：直接从完整时间序列中提取暂态窗口的预测
transient_mask = (t_graph >= 10.0) & (t_graph <= 11.5)
t_transient = t_graph[transient_mask]
idx_transient = np.where(transient_mask)[0]

# EMT真值
f_gfm_emt = freq_data[1, idx_transient]
f_gfl_emt = freq_data[2, idx_transient]

print(f"Transient window: {len(idx_transient)} samples")
print(f"Time range: [{t_transient[0]:.2f}, {t_transient[-1]:.2f}]s")


# 使用滑动预测生成完整时间序列预测
def full_timeline_prediction(model, freq_normalized, T_in, T_out, device):
    """为整个时间序列生成预测"""
    full_pred = np.zeros_like(freq_normalized)
    full_pred[:, :T_in] = freq_normalized[:, :T_in]

    model.eval()
    with torch.no_grad():
        for i in range(0, freq_normalized.shape[1] - T_in - T_out, T_out):
            if i + T_in + T_out > freq_normalized.shape[1]:
                break

            x_window = freq_normalized[:, i:i + T_in]
            x_tensor = torch.FloatTensor(x_window).unsqueeze(0).to(device)
            y_pred = model(x_tensor).cpu().numpy().squeeze(0)

            end_idx = min(i + T_in + T_out, freq_normalized.shape[1])
            pred_len = end_idx - (i + T_in)
            full_pred[:, i + T_in:end_idx] = y_pred[:, :pred_len]

    return full_pred


print("\nGenerating full timeline predictions...")
pred_norm_tlr = full_timeline_prediction(model_tlr, freq_normalized, T_in, T_out, device)
pred_norm_baseline = full_timeline_prediction(model_baseline, freq_normalized, T_in, T_out, device)

print("✓ Full timeline predictions completed")

# 反归一化
pred_tlr_freq = pred_norm_tlr * freq_std + freq_mean
pred_baseline_freq = pred_norm_baseline * freq_std + freq_mean

# 提取暂态窗口的预测
f_gfm_pred_tlr = pred_tlr_freq[1, idx_transient]
f_gfl_pred_tlr = pred_tlr_freq[2, idx_transient]
f_gfm_pred_baseline = pred_baseline_freq[1, idx_transient]
f_gfl_pred_baseline = pred_baseline_freq[2, idx_transient]

print(f"\nPrediction stats (transient window):")
print(f"  GFM (EMT):       {f_gfm_emt.min():.6f} - {f_gfm_emt.max():.6f} Hz")
print(f"  GFM (KON+TLR):   {f_gfm_pred_tlr.min():.6f} - {f_gfm_pred_tlr.max():.6f} Hz")
print(f"  GFM (Baseline):  {f_gfm_pred_baseline.min():.6f} - {f_gfm_pred_baseline.max():.6f} Hz")

# ==================== Compute Correlations ====================
print("\n" + "=" * 70)
print("Computing correlations...")
print("=" * 70)

# 计算差分
delta_f_gfm_emt = f_gfm_emt[:-eta_tlr] - f_gfm_emt[eta_tlr:]
delta_f_gfl_emt = f_gfl_emt[:-eta_tlr] - f_gfl_emt[eta_tlr:]
delta_f_gfm_tlr = f_gfm_pred_tlr[:-eta_tlr] - f_gfm_pred_tlr[eta_tlr:]
delta_f_gfl_tlr = f_gfl_pred_tlr[:-eta_tlr] - f_gfl_pred_tlr[eta_tlr:]
delta_f_gfm_baseline = f_gfm_pred_baseline[:-eta_tlr] - f_gfm_pred_baseline[eta_tlr:]
delta_f_gfl_baseline = f_gfl_pred_baseline[:-eta_tlr] - f_gfl_pred_baseline[eta_tlr:]

print(f"\nDifference stats (η={eta_tlr}):")
print(f"  ΔfGFM (EMT):       {delta_f_gfm_emt.min():.6f} - {delta_f_gfm_emt.max():.6f}")
print(f"  ΔfGFL (EMT):       {delta_f_gfl_emt.min():.6f} - {delta_f_gfl_emt.max():.6f}")
print(f"  ΔfGFM (KON+TLR):   {delta_f_gfm_tlr.min():.6f} - {delta_f_gfm_tlr.max():.6f}")
print(f"  ΔfGFL (KON+TLR):   {delta_f_gfl_tlr.min():.6f} - {delta_f_gfl_tlr.max():.6f}")

# 计算相关系数
corr_emt = compute_pearson_corr(delta_f_gfm_emt, delta_f_gfl_emt)
corr_tlr = compute_pearson_corr(delta_f_gfm_tlr, delta_f_gfl_tlr)
corr_baseline = compute_pearson_corr(delta_f_gfm_baseline, delta_f_gfl_baseline)

print(f"\n✓ Correlation Results:")
print(f"  EMT reference:      {corr_emt:.6f}")
print(f"  KON+TLR (λ=1e-3):   {corr_tlr:.6f}")
print(f"  Baseline KON (λ=0): {corr_baseline:.6f}")
print(f"\n✓ Error reduction:")
print(f"  Baseline error:      {abs(corr_baseline - corr_emt):.6f}")
print(f"  KON+TLR error:       {abs(corr_tlr - corr_emt):.6f}")
print(f"  Improvement:         {abs(corr_baseline - corr_emt) - abs(corr_tlr - corr_emt):.6f}")

# ==================== Visualization ====================
print("\n" + "=" * 70)
print("Generating visualization plots...")
print("=" * 70)

fig = plt.figure(figsize=(16, 10))
gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

# ---- Row 1: Scatter plots ----
ax1 = fig.add_subplot(gs[0, 0])
scatter1 = ax1.scatter(delta_f_gfm_emt, delta_f_gfl_emt, c=np.arange(len(delta_f_gfm_emt)),
                       cmap='cool', s=50, alpha=0.7, edgecolor='black', linewidth=0.5)
z_emt = np.polyfit(delta_f_gfm_emt, delta_f_gfl_emt, 1)
p_emt = np.poly1d(z_emt)
x_line = np.linspace(delta_f_gfm_emt.min(), delta_f_gfm_emt.max(), 100)
ax1.plot(x_line, p_emt(x_line), 'r-', linewidth=3, label=f'Linear: r={corr_emt:.4f}')
ax1.set_xlabel('ΔfGFM (Hz)', fontsize=11, fontweight='bold')
ax1.set_ylabel('ΔfGFL (Hz)', fontsize=11, fontweight='bold')
ax1.set_title('EMT Simulation (Reference)', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.legend(fontsize=10, loc='best')
cbar1 = plt.colorbar(scatter1, ax=ax1, label='Sample Index')

ax2 = fig.add_subplot(gs[0, 1])
scatter2 = ax2.scatter(delta_f_gfm_tlr, delta_f_gfl_tlr, c=np.arange(len(delta_f_gfm_tlr)),
                       cmap='cool', s=50, alpha=0.7, edgecolor='darkgreen', linewidth=0.5)
z_tlr = np.polyfit(delta_f_gfm_tlr, delta_f_gfl_tlr, 1)
p_tlr = np.poly1d(z_tlr)
ax2.plot(x_line, p_tlr(x_line), 'g-', linewidth=3, label=f'Linear: r={corr_tlr:.4f}')
ax2.set_xlabel('ΔfGFM (Hz)', fontsize=11, fontweight='bold')
ax2.set_ylabel('ΔfGFL (Hz)', fontsize=11, fontweight='bold')
ax2.set_title('KON+TLR (λ=1e-3)', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.legend(fontsize=10, loc='best')
cbar2 = plt.colorbar(scatter2, ax=ax2, label='Sample Index')

ax3 = fig.add_subplot(gs[0, 2])
scatter3 = ax3.scatter(delta_f_gfm_baseline, delta_f_gfl_baseline, c=np.arange(len(delta_f_gfm_baseline)),
                       cmap='cool', s=50, alpha=0.7, edgecolor='red', linewidth=0.5)
z_baseline = np.polyfit(delta_f_gfm_baseline, delta_f_gfl_baseline, 1)
p_baseline = np.poly1d(z_baseline)
ax3.plot(x_line, p_baseline(x_line), 'r-', linewidth=3, label=f'Linear: r={corr_baseline:.4f}')
ax3.set_xlabel('ΔfGFM (Hz)', fontsize=11, fontweight='bold')
ax3.set_ylabel('ΔfGFL (Hz)', fontsize=11, fontweight='bold')
ax3.set_title('Baseline KON (λ=0)', fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3, linestyle='--')
ax3.legend(fontsize=10, loc='best')
cbar3 = plt.colorbar(scatter3, ax=ax3, label='Sample Index')

# ---- Row 2: Analysis ----
ax4 = fig.add_subplot(gs[1, 0])
models = ['EMT\n(Ref)', 'KON+TLR\n(λ=1e-3)', 'Baseline\n(λ=0)']
correlations = [corr_emt, corr_tlr, corr_baseline]
colors_bar = ['#1f77b4', '#2ca02c', '#d62728']
bars = ax4.bar(models, correlations, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
ax4.axhline(y=corr_emt, color='blue', linestyle='--', linewidth=2, alpha=0.5)
ax4.set_ylabel('Pearson Correlation', fontsize=11, fontweight='bold')
ax4.set_title('GFM-GFL Correlation', fontsize=12, fontweight='bold')
ax4.grid(True, alpha=0.3, axis='y')
for i, (bar, corr) in enumerate(zip(bars, correlations)):
    ax4.text(i, corr - 0.02, f'{corr:.4f}', ha='center', fontsize=10, fontweight='bold')

ax5 = fig.add_subplot(gs[1, 1])
errors = [0, abs(corr_tlr - corr_emt), abs(corr_baseline - corr_emt)]
bars2 = ax5.bar(models, errors, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
ax5.set_ylabel('|Δr| from EMT', fontsize=11, fontweight='bold')
ax5.set_title('Correlation Error', fontsize=12, fontweight='bold')
ax5.grid(True, alpha=0.3, axis='y')
for bar, err in zip(bars2, errors):
    height = bar.get_height()
    if height > 0:
        ax5.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                 f'{err:.4f}', ha='center', fontsize=10, fontweight='bold')

ax6 = fig.add_subplot(gs[1, 2])
slopes = [z_emt[0], z_tlr[0], z_baseline[0]]
bars3 = ax6.bar(models, slopes, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
ax6.set_ylabel('Regression Slope', fontsize=11, fontweight='bold')
ax6.set_title('GFM-GFL Relationship', fontsize=12, fontweight='bold')
ax6.grid(True, alpha=0.3, axis='y')
for bar, slope in zip(bars3, slopes):
    height = bar.get_height()
    ax6.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
             f'{slope:.4f}', ha='center', fontsize=9, fontweight='bold')

fig.suptitle('GFM-GFL Transient Correlation Analysis (10-11.5s)', fontsize=16, fontweight='bold')
plt.savefig('gfm_gfl_correlation_analysis.png', dpi=200, bbox_inches='tight')
print("✓ Saved: gfm_gfl_correlation_analysis.png")
plt.close()

# ==================== Time Series Comparison ====================
print("\nGenerating time series comparison...")

fig, axes = plt.subplots(3, 1, figsize=(14, 10))

# GFM
ax = axes[0]
ax.plot(t_transient, f_gfm_emt, 'b-o', linewidth=2.5, markersize=2, label='EMT (Ref)', markevery=50, alpha=0.8)
ax.plot(t_transient, f_gfm_pred_tlr, 'g--s', linewidth=2.5, markersize=2, label='KON+TLR', markevery=50, alpha=0.8)
ax.plot(t_transient, f_gfm_pred_baseline, 'r:^', linewidth=2.5, markersize=2, label='Baseline', markevery=50, alpha=0.8)
ax.set_ylabel('Frequency (Hz)', fontsize=11, fontweight='bold')
ax.set_title('GFM (Node 1) Frequency', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim([t_transient[0], t_transient[-1]])

# GFL
ax = axes[1]
ax.plot(t_transient, f_gfl_emt, 'b-o', linewidth=2.5, markersize=2, label='EMT (Ref)', markevery=50, alpha=0.8)
ax.plot(t_transient, f_gfl_pred_tlr, 'g--s', linewidth=2.5, markersize=2, label='KON+TLR', markevery=50, alpha=0.8)
ax.plot(t_transient, f_gfl_pred_baseline, 'r:^', linewidth=2.5, markersize=2, label='Baseline', markevery=50, alpha=0.8)
ax.set_ylabel('Frequency (Hz)', fontsize=11, fontweight='bold')
ax.set_title('GFL (Node 11) Frequency', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim([t_transient[0], t_transient[-1]])

# Phase space
ax = axes[2]
ax.plot(f_gfm_emt, f_gfl_emt, 'b-o', linewidth=2.5, markersize=3, label='EMT (Ref)', alpha=0.8)
ax.plot(f_gfm_pred_tlr, f_gfl_pred_tlr, 'g--s', linewidth=2.5, markersize=3, label='KON+TLR', alpha=0.8)
ax.plot(f_gfm_pred_baseline, f_gfl_pred_baseline, 'r:^', linewidth=2.5, markersize=3, label='Baseline', alpha=0.8)
ax.set_xlabel('fGFM (Hz)', fontsize=11, fontweight='bold')
ax.set_ylabel('fGFL (Hz)', fontsize=11, fontweight='bold')
ax.set_title('GFM-GFL Phase Trajectory', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('gfm_gfl_timeseries_comparison.png', dpi=200, bbox_inches='tight')
print("✓ Saved: gfm_gfl_timeseries_comparison.png")
plt.close()

# ==================== Summary ====================
print("\n" + "=" * 70)
print("CORRELATION ANALYSIS SUMMARY")
print("=" * 70)
print(f"\n{'Model':<25} {'Correlation':<15} {'Error vs EMT':<15}")
print("-" * 55)
print(f"{'EMT (Reference)':<25} {corr_emt:<15.6f} {'0.000000':<15}")
print(f"{'KON+TLR (λ=1e-3)':<25} {corr_tlr:<15.6f} {abs(corr_tlr - corr_emt):<15.6f}")
print(f"{'Baseline KON (λ=0)':<25} {corr_baseline:<15.6f} {abs(corr_baseline - corr_emt):<15.6f}")
print("-" * 55)

if abs(corr_baseline - corr_emt) > 0:
    improvement_pct = (abs(corr_baseline - corr_emt) - abs(corr_tlr - corr_emt)) / abs(corr_baseline - corr_emt) * 100
    print(f"\n✓ KON+TLR improves correlation matching by {improvement_pct:.1f}%")

print("\n" + "=" * 70)
print("✓✓✓ Analysis completed!")
print("=" * 70)