#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KON+TLR λ_CFR (Lambda_CFR) Sensitivity Analysis
扫描λ_CFR∈{0, 1e-4, 1e-3, 1e-2, 1e-1}，评估性能曲线
生成SVG格式图片 + MATLAB兼容数据文件
【改进版】所有λ改为$\lambda_{\mathrm{CFR}}$，字体放大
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
import matplotlib.backends.backend_svg as svg_backend

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
# 【改进】全局字体大小增大
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 15
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12

# ==================== Setup ====================
print("=" * 70)
print("KON+TLR λ_CFR Sensitivity Analysis (case4.mat)")
print("=" * 70)

# Load data from case4.mat
data_path = r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4.mat"
try:
    data = sio.loadmat(data_path)
    print(f"✓ Data loaded from: {data_path}")
    print(f"  Available keys: {list(data.keys())}")
except Exception as e:
    print(f"✗ Error loading data: {e}")
    exit(1)

# Extract data from case4.mat
try:
    t_graph = data['t_graph'].squeeze() if 't_graph' in data else np.arange(0, 100, 0.01)
    w_out = data['w_out'] if 'w_out' in data else data.get('w', None)
    wcoi_out = data['wcoi_out'].squeeze() if 'wcoi_out' in data else data.get('wcoi', None)

    if w_out is None or wcoi_out is None:
        raise ValueError("Required fields 'w_out' or 'wcoi_out' not found in case4.mat")

    f_coi_hz = wcoi_out / (2 * np.pi)
    f_gfm_node1_hz = w_out[0, :] / (2 * np.pi)
    f_gfl_node11_hz = w_out[10, :] / (2 * np.pi) if w_out.shape[0] > 10 else w_out[-1, :] / (2 * np.pi)

    print(f"✓ Data extracted successfully")
    print(f"  - t_graph shape: {t_graph.shape}")
    print(f"  - w_out shape: {w_out.shape}")
    print(f"  - COI frequency range: [{f_coi_hz.min():.3f}, {f_coi_hz.max():.3f}] Hz")

except Exception as e:
    print(f"✗ Error extracting data: {e}")
    exit(1)

freq_data = np.array([f_coi_hz, f_gfm_node1_hz, f_gfl_node11_hz])
freq_mean = freq_data.mean(axis=1, keepdims=True)
freq_std = freq_data.std(axis=1, keepdims=True) + 1e-8
freq_normalized = (freq_data - freq_mean) / freq_std


# Compute reference TLR
def compute_pearson_corr(x, y):
    x = x - np.mean(x)
    y = y - np.mean(y)
    return np.sum(x * y) / (np.sqrt(np.sum(x ** 2)) * np.sqrt(np.sum(y ** 2)) + 1e-8)


eta_tlr = 5
idx_tr = np.where((t_graph >= 10.0) & (t_graph <= 11.5))[0]
if len(idx_tr) > eta_tlr:
    df_gfm = freq_data[1, idx_tr[:-eta_tlr]] - freq_data[1, idx_tr[eta_tlr:]]
    df_gfl = freq_data[2, idx_tr[:-eta_tlr]] - freq_data[2, idx_tr[eta_tlr:]]
    ref_corr = compute_pearson_corr(df_gfm, df_gfl)
else:
    ref_corr = 0.8
    print(f"⚠ Warning: Not enough data points, using default ref_corr = {ref_corr}")

print(f"Reference correlation: {ref_corr:.6f}")

# Sequence creation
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
print(f"✓ Using device: {device}")

X_train = X_train.to(device)
X_val = X_val.to(device)
Y_train = Y_train.to(device)
Y_val = Y_val.to(device)

batch_size = 32
train_loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=batch_size, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val, Y_val), batch_size=batch_size, shuffle=False)


# ==================== Model & Loss ====================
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
    loss = torch.mean((corr - ref_corr) ** 2)
    return loss


# ==================== Sensitivity Scan ====================
lambda_candidates = [0, 1e-4, 1e-3, 1e-2, 1e-1]
epochs = 50
results = {
    'lambda': [],
    'final_rmse': [],
    'final_mae': [],
    'rmse_coi': [],
    'rmse_gfm': [],
    'rmse_gfl': [],
    'train_loss_curve': [],
    'val_loss_curve': [],
    'best_epoch': [],
    'val_overfitting': []
}

print("\n" + "=" * 70)
print(f"Starting sensitivity scan over λ_CFR = {lambda_candidates}")
print("=" * 70)

for lambda_tlr in lambda_candidates:
    print(f"\n{'=' * 70}")
    print(f"λ_CFR = {lambda_tlr:.0e}" if lambda_tlr > 0 else f"λ_CFR = 0")
    print(f"{'=' * 70}")

    model = SimpleKoopmanNet(T_in, T_out, hidden_dim=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    criterion = nn.MSELoss()
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            y_pred = model(x)
            mse = criterion(y_pred, y)
            if lambda_tlr > 0:
                tlr = tlr_loss(y_pred, ref_corr, eta=eta_tlr)
                loss = mse + lambda_tlr * tlr
            else:
                loss = mse
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= len(X_train)
        train_losses.append(train_loss)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                y_pred = model(x)
                mse = criterion(y_pred, y)
                if lambda_tlr > 0:
                    tlr = tlr_loss(y_pred, ref_corr, eta=eta_tlr)
                    loss = mse + lambda_tlr * tlr
                else:
                    loss = mse
                val_loss += loss.item() * x.size(0)
        val_loss /= len(X_val)
        val_losses.append(val_loss)
        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1:3d}/{epochs} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")

    # Evaluation
    model.eval()
    all_predictions = []
    all_targets = []
    with torch.no_grad():
        for x, y in DataLoader(TensorDataset(X_tensor.to(device), Y_tensor.to(device)), batch_size=32):
            y_pred = model(x)
            all_predictions.append(y_pred.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    predictions = np.concatenate(all_predictions, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    pred_freq = predictions * freq_std[:, np.newaxis, np.newaxis] + freq_mean[:, np.newaxis, np.newaxis]
    true_freq = targets * freq_std[:, np.newaxis, np.newaxis] + freq_mean[:, np.newaxis, np.newaxis]

    error = pred_freq - true_freq
    rmse = np.sqrt(np.mean(error ** 2))
    mae = np.mean(np.abs(error))
    rmse_coi = np.sqrt(np.mean(error[0] ** 2))
    rmse_gfm = np.sqrt(np.mean(error[1] ** 2))
    rmse_gfl = np.sqrt(np.mean(error[2] ** 2))

    overfitting = max(val_losses) - min(val_losses)
    best_epoch = np.argmin(val_losses) + 1

    results['lambda'].append(lambda_tlr)
    results['final_rmse'].append(rmse)
    results['final_mae'].append(mae)
    results['rmse_coi'].append(rmse_coi)
    results['rmse_gfm'].append(rmse_gfm)
    results['rmse_gfl'].append(rmse_gfl)
    results['train_loss_curve'].append(train_losses)
    results['val_loss_curve'].append(val_losses)
    results['best_epoch'].append(best_epoch)
    results['val_overfitting'].append(overfitting)

    print(f"\n✓ Results for λ_CFR={lambda_tlr:.0e}" if lambda_tlr > 0 else f"\n✓ Results for λ_CFR=0")
    print(f"  - RMSE: {rmse:.6f} Hz")
    print(f"  - MAE:  {mae:.6f} Hz")
    print(f"  - RMSE (COI): {rmse_coi:.6f} Hz")
    print(f"  - RMSE (GFM): {rmse_gfm:.6f} Hz")
    print(f"  - RMSE (GFL): {rmse_gfl:.6f} Hz")
    print(f"  - Best epoch: {best_epoch}")
    print(f"  - Val overfitting: {overfitting:.6f}")

# ==================== Visualization (PNG + SVG) ====================
print("\n" + "=" * 70)
print("Generating sensitivity analysis plots...")
print("=" * 70)

# 【改进】图表尺寸更大
fig = plt.figure(figsize=(18, 14))
gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.35)

# 【改进】统一的标签格式化函数
def format_lambda_label(lam):
    """将λ值转为$\lambda_{\mathrm{CFR}}$格式"""
    if lam == 0:
        return r'$\lambda_{\mathrm{CFR}}=0$'
    elif lam == 1e-4:
        return r'$\lambda_{\mathrm{CFR}}=10^{-4}$'
    elif lam == 1e-3:
        return r'$\lambda_{\mathrm{CFR}}=10^{-3}$'
    elif lam == 1e-2:
        return r'$\lambda_{\mathrm{CFR}}=10^{-2}$'
    elif lam == 1e-1:
        return r'$\lambda_{\mathrm{CFR}}=10^{-1}$'
    else:
        return f'λ={lam:.0e}'

# ---- Row 1: Overall metrics ----
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(range(len(lambda_candidates)), results['final_rmse'], 'o-', linewidth=3, markersize=10, color='#1f77b4')
ax1.set_xlabel(r'$\lambda_{\mathrm{CFR}}$', fontsize=15, fontweight='bold')
ax1.set_ylabel('RMSE (Hz)', fontsize=15, fontweight='bold')
ax1.set_title('Overall RMSE vs $\lambda_{\mathrm{CFR}}$', fontsize=16, fontweight='bold')
ax1.set_xticks(range(len(lambda_candidates)))
ax1.set_xticklabels([f'{l:.0e}' if l > 0 else '0' for l in lambda_candidates], rotation=45, fontsize=13)
ax1.grid(True, alpha=0.3, linestyle='--', linewidth=1.2)
ax1.axhline(y=min(results['final_rmse']), color='red', linestyle='--', alpha=0.5, label='Optimal', linewidth=2)
for i, rmse in enumerate(results['final_rmse']):
    ax1.text(i, rmse + 0.0005, f'{rmse:.4f}', ha='center', fontsize=11, fontweight='bold')
ax1.legend(fontsize=12, loc='upper right')
ax1.tick_params(labelsize=12)

ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(range(len(lambda_candidates)), results['final_mae'], 's-', linewidth=3, markersize=10, color='#ff7f0e')
ax2.set_xlabel(r'$\lambda_{\mathrm{CFR}}$', fontsize=15, fontweight='bold')
ax2.set_ylabel('MAE (Hz)', fontsize=15, fontweight='bold')
ax2.set_title('Overall MAE vs $\lambda_{\mathrm{CFR}}$', fontsize=16, fontweight='bold')
ax2.set_xticks(range(len(lambda_candidates)))
ax2.set_xticklabels([f'{l:.0e}' if l > 0 else '0' for l in lambda_candidates], rotation=45, fontsize=13)
ax2.grid(True, alpha=0.3, linestyle='--', linewidth=1.2)
for i, mae in enumerate(results['final_mae']):
    ax2.text(i, mae + 0.0003, f'{mae:.4f}', ha='center', fontsize=11, fontweight='bold')
ax2.tick_params(labelsize=12)

ax3 = fig.add_subplot(gs[0, 2])
ax3.plot(range(len(lambda_candidates)), results['val_overfitting'], '^-', linewidth=3, markersize=10, color='#2ca02c')
ax3.set_xlabel(r'$\lambda_{\mathrm{CFR}}$', fontsize=15, fontweight='bold')
ax3.set_ylabel('Val Loss Variance', fontsize=15, fontweight='bold')
ax3.set_title('Overfitting Metric vs $\lambda_{\mathrm{CFR}}$', fontsize=16, fontweight='bold')
ax3.set_xticks(range(len(lambda_candidates)))
ax3.set_xticklabels([f'{l:.0e}' if l > 0 else '0' for l in lambda_candidates], rotation=45, fontsize=13)
ax3.grid(True, alpha=0.3, linestyle='--', linewidth=1.2)
for i, over in enumerate(results['val_overfitting']):
    ax3.text(i, over + 0.00005, f'{over:.4f}', ha='center', fontsize=11, fontweight='bold')
ax3.tick_params(labelsize=12)

# ---- Row 2: Component RMSE ----
ax4 = fig.add_subplot(gs[1, :])
x_pos = np.arange(len(lambda_candidates))
width = 0.25
bars1 = ax4.bar(x_pos - width, results['rmse_coi'], width, label='COI', alpha=0.8, linewidth=1.5)
bars2 = ax4.bar(x_pos, results['rmse_gfm'], width, label='GFM (Node 1)', alpha=0.8, linewidth=1.5)
bars3 = ax4.bar(x_pos + width, results['rmse_gfl'], width, label='GFL (Node 11)', alpha=0.8, linewidth=1.5)
ax4.set_xlabel(r'$\lambda_{\mathrm{CFR}}$', fontsize=15, fontweight='bold')
ax4.set_ylabel('RMSE (Hz)', fontsize=15, fontweight='bold')
ax4.set_title('Component-wise RMSE vs $\lambda_{\mathrm{CFR}}$', fontsize=16, fontweight='bold')
ax4.set_xticks(x_pos)
ax4.set_xticklabels([f'{l:.0e}' if l > 0 else '0' for l in lambda_candidates], fontsize=13)
ax4.legend(fontsize=13, loc='upper right', framealpha=0.95)
ax4.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=1.2)
ax4.tick_params(labelsize=12)
# 添加数值标签在柱子上
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width() / 2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# ---- Row 3: Training curves ----
colors = plt.cm.viridis(np.linspace(0, 1, len(lambda_candidates)))
ax5 = fig.add_subplot(gs[2, 0])
for i, lam in enumerate(lambda_candidates):
    lam_label = format_lambda_label(lam)
    ax5.plot(range(1, epochs + 1), results['train_loss_curve'][i], linewidth=2, color=colors[i],
             label=lam_label, alpha=0.85)
ax5.set_xlabel('Epoch', fontsize=15, fontweight='bold')
ax5.set_ylabel('Train Loss', fontsize=15, fontweight='bold')
ax5.set_title('Training Loss Curves', fontsize=16, fontweight='bold')
ax5.legend(fontsize=11, loc='upper right', framealpha=0.95)
ax5.grid(True, alpha=0.3, linestyle='--', linewidth=1.2)
ax5.set_yscale('log')
ax5.tick_params(labelsize=12)

ax6 = fig.add_subplot(gs[2, 1])
for i, lam in enumerate(lambda_candidates):
    lam_label = format_lambda_label(lam)
    ax6.plot(range(1, epochs + 1), results['val_loss_curve'][i], linewidth=2, color=colors[i],
             label=lam_label, alpha=0.85)
ax6.set_xlabel('Epoch', fontsize=15, fontweight='bold')
ax6.set_ylabel('Val Loss', fontsize=15, fontweight='bold')
ax6.set_title('Validation Loss Curves', fontsize=16, fontweight='bold')
ax6.legend(fontsize=11, loc='upper right', framealpha=0.95)
ax6.grid(True, alpha=0.3, linestyle='--', linewidth=1.2)
ax6.set_yscale('log')
ax6.tick_params(labelsize=12)

# Improvement percentage
ax7 = fig.add_subplot(gs[2, 2])
baseline_rmse = results['final_rmse'][0]
improvement_pct = [(baseline_rmse - rmse) / baseline_rmse * 100 for rmse in results['final_rmse']]
bars = ax7.bar(range(len(lambda_candidates)), improvement_pct, color=colors, alpha=0.8, linewidth=1.5, edgecolor='black')
ax7.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax7.set_xlabel(r'$\lambda_{\mathrm{CFR}}$', fontsize=15, fontweight='bold')
ax7.set_ylabel('Improvement (%)', fontsize=15, fontweight='bold')
ax7.set_title('RMSE Improvement vs Baseline ($\lambda_{\mathrm{CFR}}=0$)', fontsize=16, fontweight='bold')
ax7.set_xticks(range(len(lambda_candidates)))
ax7.set_xticklabels([f'{l:.0e}' if l > 0 else '0' for l in lambda_candidates], rotation=45, fontsize=13)
ax7.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=1.2)
ax7.tick_params(labelsize=12)
for i, pct in enumerate(improvement_pct):
    ax7.text(i, pct + 0.5, f'{pct:.1f}%', ha='center', fontsize=11, fontweight='bold')

# 【改进】更大的总标题
fig.suptitle(r'KON+TLR $\lambda_{\mathrm{CFR}}$ Sensitivity Analysis (Case 4: Low PLL Bandwidth)',
             fontsize=18, fontweight='bold', y=0.995)

# Save as PNG (高DPI)
plt.savefig('lambda_sensitivity_analysis.png', dpi=300, bbox_inches='tight', format='png')
print("✓ Saved: lambda_sensitivity_analysis.png (300 DPI)")

# Save as SVG
plt.savefig('lambda_sensitivity_analysis.svg', dpi=300, bbox_inches='tight', format='svg')
print("✓ Saved: lambda_sensitivity_analysis.svg (300 DPI)")

plt.close()

# ==================== Export to MATLAB ====================
print("\n" + "=" * 70)
print("Exporting results to MATLAB format...")
print("=" * 70)

matlab_results = {
    'lambda_CFR': np.array(results['lambda']),
    'final_rmse': np.array(results['final_rmse']),
    'final_mae': np.array(results['final_mae']),
    'rmse_coi': np.array(results['rmse_coi']),
    'rmse_gfm': np.array(results['rmse_gfm']),
    'rmse_gfl': np.array(results['rmse_gfl']),
    'best_epoch': np.array(results['best_epoch']),
    'val_overfitting': np.array(results['val_overfitting']),
    'train_loss_curves': np.array(results['train_loss_curve'], dtype=object),
    'val_loss_curves': np.array(results['val_loss_curve'], dtype=object)
}

sio.savemat('lambda_CFR_sensitivity_results.mat', matlab_results)
print("✓ Saved: lambda_CFR_sensitivity_results.mat")

# ==================== Summary Table ====================
print("\n" + "=" * 70)
print("SENSITIVITY ANALYSIS SUMMARY TABLE")
print("=" * 70)
print(
    f"\n{'λ_CFR':<12} {'RMSE (Hz)':<12} {'MAE (Hz)':<12} {'COI':<10} {'GFM':<10} {'GFL':<10} {'Best Ep':<8} {'Overfit':<10}")
print("-" * 94)
for i, lam in enumerate(lambda_candidates):
    rmse_fmt = f"{results['final_rmse'][i]:.6f}"
    mae_fmt = f"{results['final_mae'][i]:.6f}"
    coi_fmt = f"{results['rmse_coi'][i]:.6f}"
    gfm_fmt = f"{results['rmse_gfm'][i]:.6f}"
    gfl_fmt = f"{results['rmse_gfl'][i]:.6f}"
    best_ep = results['best_epoch'][i]
    overfit = results['val_overfitting'][i]
    lam_str = f"{lam:.0e}" if lam > 0 else "0"
    print(
        f"{lam_str:<12} {rmse_fmt:<12} {mae_fmt:<12} {coi_fmt:<10} {gfm_fmt:<10} {gfl_fmt:<10} {best_ep:<8} {overfit:.6f}")

best_idx = np.argmin(results['final_rmse'])
best_lambda = lambda_candidates[best_idx]
print("-" * 94)
print(f"\n✓ Optimal λ_CFR: {best_lambda:.0e}" if best_lambda > 0 else f"\n✓ Optimal λ_CFR: 0")
print(f"  RMSE: {results['final_rmse'][best_idx]:.6f} Hz")
print(f"✓ Baseline (λ_CFR=0) RMSE: {baseline_rmse:.6f} Hz")
print(f"✓ Best improvement: {(baseline_rmse - results['final_rmse'][best_idx]) / baseline_rmse * 100:.1f}%")

print("\n" + "=" * 70)
print("✓✓✓ Sensitivity analysis completed! ✓✓✓")
print("=" * 70)
print("\nOutput files:")
print("  1. lambda_sensitivity_analysis.png  (PNG format, 300 DPI)")
print("  2. lambda_sensitivity_analysis.svg  (SVG format, 300 DPI)")
print("  3. lambda_CFR_sensitivity_results.mat   (MATLAB format)")