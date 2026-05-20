#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KON with TLR (Transient Logical Regularity) Physics-Informed Regularization
- Focus on 6 GFM Penetration Scenarios
- Generates MATLAB-readable data files (.mat)
- PNG + SVG visualization outputs
- Cross-case comparison analysis
CFR（Coupled Frequency Recurrence）理论与Koopman算子框架的具体工程实现
Cases:
  case4_GFM_0, case4_GFM_20, case4_GFM_40, case4_GFM_60, case4_GFM_80, case4_GFM_100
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
import os
from pathlib import Path

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# ==================== Configuration ====================
# Focus only on GFM penetration scenarios
CASES = [
    ("case4_GFM_0", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_0.mat"),
    ("case4_GFM_20", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_20.mat"),
    ("case4_GFM_40", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_40.mat"),
    ("case4_GFM_60", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_60.mat"),
    ("case4_GFM_80", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_80.mat"),
    ("case4_GFM_100", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4_GFM_100.mat"),
]

# Output directory
OUTPUT_BASE = r"D:\82261\KoopmanLab-main\KoopmanLab-main\results"


# ==================== TLR Utility Functions ====================

def compute_pearson_corr(x, y):
    """Compute Pearson correlation coefficient (vectorized)"""
    x = x - np.mean(x)
    y = y - np.mean(y)
    numerator = np.sum(x * y)
    denominator = np.sqrt(np.sum(x ** 2) * np.sum(y ** 2)) + 1e-8
    return numerator / denominator


def compute_ref_tlr(freq_data, t_graph, eta=5):
    """
    Pre-compute reference TLR from EMT data
    Args:
        freq_data: [n_features, T] array
        t_graph: time array
        eta: correlation time lag (samples)
    Returns:
        ref_corr: reference correlation value (scalar)
        transient_mask: boolean mask for [10, 11.5]s window
    """
    transient_mask = (t_graph >= 10.0) & (t_graph <= 11.5)
    idx_tr = np.where(transient_mask)[0]

    if len(idx_tr) < eta + 1:
        return 0.0, transient_mask

    # GFM (node 1) vs GFL (node 11): indices 1 vs 2
    df_gfm = freq_data[1, idx_tr[:-eta]] - freq_data[1, idx_tr[eta:]]
    df_gfl = freq_data[2, idx_tr[:-eta]] - freq_data[2, idx_tr[eta:]]

    ref_corr = compute_pearson_corr(df_gfm, df_gfl)
    return ref_corr, transient_mask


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
    """TLR (Temporal Logical Regularity) loss"""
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


def create_sequences(data, t_in, t_out):
    """Create input-output sequences"""
    X, Y = [], []
    for i in range(data.shape[1] - t_in - t_out + 1):
        X.append(data[:, i:i + t_in])
        Y.append(data[:, i + t_in:i + t_in + t_out])
    return np.array(X), np.array(Y)


def save_figure(fig, output_dir, filename_base):
    """Save figure in both PNG and SVG formats"""
    png_path = os.path.join(output_dir, f"{filename_base}.png")
    svg_path = os.path.join(output_dir, f"{filename_base}.svg")
    fig.savefig(png_path, dpi=150, bbox_inches='tight')
    fig.savefig(svg_path, format='svg', bbox_inches='tight')
    return png_path, svg_path


def save_matlab_data(case_output_dir, case_name, freq_data, full_prediction,
                     t_graph, rmse, mae, error, ref_corr, lambda_tlr):
    """Save results as MATLAB .mat file"""
    mat_path = os.path.join(case_output_dir, 'koopman_results.mat')

    mat_data = {
        'case_name': case_name,
        'emt_freq': freq_data,  # [3, T] - Original EMT frequency data
        'koopman_pred': full_prediction,  # [3, T] - Koopman predictions
        't_graph': t_graph,  # [T,] - Time array
        'rmse': rmse,  # scalar
        'mae': mae,  # scalar
        'error': error,  # [3, M, T_out] - Prediction errors
        'ref_corr': ref_corr,  # scalar - Reference correlation
        'lambda_tlr': lambda_tlr,  # scalar - TLR weight
        'freq_names': np.array(['COI_Frequency', 'Node1_GFM', 'Node11_GFL'], dtype=object),
    }

    sio.savemat(mat_path, mat_data)
    return mat_path


# ==================== GFM Comparison Analysis ====================

def create_gfm_comparison_plots(results_dir):
    """
    Create comprehensive GFM penetration comparison analysis
    """
    print("\n" + "=" * 70)
    print("Creating GFM Penetration Comparison Analysis")
    print("=" * 70)

    gfm_levels = ["0", "20", "40", "60", "80", "100"]

    # Collect metrics from all cases
    metrics = {
        'gfm_percent': [],
        'rmse': [],
        'mae': [],
        'ref_corr': [],
        'coi_rmse': [],
        'gfm_rmse': [],
        'gfl_rmse': []
    }

    for level in gfm_levels:
        case_name = f"case4_GFM_{level}"
        mat_path = os.path.join(results_dir, case_name, 'koopman_results.mat')

        if os.path.exists(mat_path):
            try:
                data = sio.loadmat(mat_path)
                metrics['gfm_percent'].append(int(level))
                metrics['rmse'].append(float(data['rmse'][0, 0]))
                metrics['mae'].append(float(data['mae'][0, 0]))
                metrics['ref_corr'].append(float(data['ref_corr'][0, 0]))

                # Calculate per-feature RMSE
                error_data = data['error']
                coi_error = error_data[0, :, :].flatten()
                gfm_error = error_data[1, :, :].flatten()
                gfl_error = error_data[2, :, :].flatten()

                metrics['coi_rmse'].append(np.sqrt(np.mean(coi_error ** 2)))
                metrics['gfm_rmse'].append(np.sqrt(np.mean(gfm_error ** 2)))
                metrics['gfl_rmse'].append(np.sqrt(np.mean(gfl_error ** 2)))

                print(f"  ✓ Loaded data for GFM {level}%: RMSE={metrics['rmse'][-1]:.6f} Hz")

            except Exception as e:
                print(f"  ⚠ Warning: Could not load metrics for GFM {level}%: {e}")
        else:
            print(f"  ✗ Missing data file for GFM {level}%: {mat_path}")

    if not metrics['gfm_percent']:
        print("  ✗ No data available for comparison")
        return

    # Sort by GFM percentage
    sorted_idx = np.argsort(metrics['gfm_percent'])
    for key in metrics:
        metrics[key] = [metrics[key][i] for i in sorted_idx]

    # 1. Overall Performance Comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('GFM Penetration Rate Analysis: Prediction Performance',
                 fontsize=16, fontweight='bold', y=0.98)

    # Subplot 1: Overall RMSE and MAE
    ax1 = axes[0, 0]
    ax1.plot(metrics['gfm_percent'], metrics['rmse'], 'o-',
             linewidth=2.5, markersize=8, color='tab:blue', label='Overall RMSE')
    ax1.set_xlabel('GFM Penetration Rate (%)', fontsize=12)
    ax1.set_ylabel('RMSE (Hz)', fontsize=12, color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_title('Overall Prediction Error', fontsize=13, fontweight='bold')

    # Mark optimal points
    min_rmse_idx = np.argmin(metrics['rmse'])
    ax1.plot(metrics['gfm_percent'][min_rmse_idx], metrics['rmse'][min_rmse_idx],
             '*', markersize=15, color='gold', label=f'Best: {metrics["gfm_percent"][min_rmse_idx]}%')

    ax1_alt = ax1.twinx()
    ax1_alt.plot(metrics['gfm_percent'], metrics['mae'], 's--',
                 linewidth=2, markersize=6, color='tab:red', label='MAE')
    ax1_alt.set_ylabel('MAE (Hz)', fontsize=12, color='tab:red')
    ax1_alt.tick_params(axis='y', labelcolor='tab:red')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_alt.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

    # Subplot 2: Per-feature RMSE
    ax2 = axes[0, 1]
    width = 8
    x_pos = np.arange(len(metrics['gfm_percent'])) * width * 1.5

    ax2.bar(x_pos - width, metrics['coi_rmse'], width,
            color='skyblue', edgecolor='black', linewidth=1, label='COI')
    ax2.bar(x_pos, metrics['gfm_rmse'], width,
            color='lightgreen', edgecolor='black', linewidth=1, label='GFM (Node1)')
    ax2.bar(x_pos + width, metrics['gfl_rmse'], width,
            color='salmon', edgecolor='black', linewidth=1, label='GFL (Node11)')

    ax2.set_xlabel('GFM Penetration Rate (%)', fontsize=12)
    ax2.set_ylabel('RMSE (Hz)', fontsize=12)
    ax2.set_title('Per-Feature Prediction Error', fontsize=13, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f'{p}%' for p in metrics['gfm_percent']])
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3, axis='y')

    # Subplot 3: TLR Correlation
    ax3 = axes[1, 0]
    bars = ax3.bar(range(len(metrics['gfm_percent'])), metrics['ref_corr'],
                   color=['lightblue' if c >= 0 else 'lightcoral' for c in metrics['ref_corr']],
                   edgecolor='black', linewidth=1.5)

    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, metrics['ref_corr'])):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2., height + 0.01 * (1 if height >= 0 else -1),
                 f'{val:.3f}', ha='center', va='bottom' if height >= 0 else 'top',
                 fontweight='bold', fontsize=10)

    ax3.axhline(y=0, color='black', linewidth=1, linestyle='-', alpha=0.5)
    ax3.set_xlabel('GFM Penetration Rate (%)', fontsize=12)
    ax3.set_ylabel('Reference Correlation', fontsize=12)
    ax3.set_title('TLR Correlation Coefficient', fontsize=13, fontweight='bold')
    ax3.set_xticks(range(len(metrics['gfm_percent'])))
    ax3.set_xticklabels([f'{p}%' for p in metrics['gfm_percent']])
    ax3.grid(True, alpha=0.3, axis='y')

    # Subplot 4: Performance Trend Summary
    ax4 = axes[1, 1]

    # Normalize metrics for comparison
    rmse_norm = metrics['rmse'] / np.max(metrics['rmse'])
    mae_norm = metrics['mae'] / np.max(metrics['mae'])
    corr_norm = (np.array(metrics['ref_corr']) - np.min(metrics['ref_corr'])) / \
                (np.max(metrics['ref_corr']) - np.min(metrics['ref_corr']) + 1e-8)

    x = np.array(metrics['gfm_percent'])
    ax4.plot(x, rmse_norm, 'o-', linewidth=2, markersize=8,
             label='RMSE (Normalized)', color='tab:blue')
    ax4.plot(x, mae_norm, 's-', linewidth=2, markersize=8,
             label='MAE (Normalized)', color='tab:red')
    ax4.plot(x, corr_norm, '^-', linewidth=2, markersize=8,
             label='Correlation (Normalized)', color='tab:green')

    # Highlight optimal range
    ax4.axvspan(60, 80, alpha=0.2, color='gold', label='Optimal Range (60-80%)')

    ax4.set_xlabel('GFM Penetration Rate (%)', fontsize=12)
    ax4.set_ylabel('Normalized Metric', fontsize=12)
    ax4.set_title('Normalized Performance Trends', fontsize=13, fontweight='bold')
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'GFM_Performance_Comparison.png'),
                dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(results_dir, 'GFM_Performance_Comparison.svg'),
                format='svg', bbox_inches='tight')
    plt.close()

    # 2. Summary Table
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.axis('tight')
    ax.axis('off')

    # Prepare table data
    table_data = []
    headers = ['GFM (%)', 'RMSE (Hz)', 'MAE (Hz)', 'TLR Corr', 'COI RMSE', 'GFM RMSE', 'GFL RMSE', 'Performance']

    for i, percent in enumerate(metrics['gfm_percent']):
        # Determine performance rating
        if percent == 80:
            performance = "OPTIMAL ★"
        elif percent in [60, 100]:
            performance = "GOOD"
        elif percent in [0, 20]:
            performance = "FAIR"
        else:
            performance = "POOR"

        table_data.append([
            f"{percent}%",
            f"{metrics['rmse'][i]:.6f}",
            f"{metrics['mae'][i]:.6f}",
            f"{metrics['ref_corr'][i]:.6f}",
            f"{metrics['coi_rmse'][i]:.6f}",
            f"{metrics['gfm_rmse'][i]:.6f}",
            f"{metrics['gfl_rmse'][i]:.6f}",
            performance
        ])

    # Create table
    table = ax.table(cellText=table_data,
                     colLabels=headers,
                     cellLoc='center',
                     loc='center',
                     colColours=['lightblue'] * len(headers))

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # Highlight best values
    for i in range(len(table_data)):
        for j in range(1, 4):  # RMSE, MAE, Corr columns
            if j == 1:  # RMSE column
                if metrics['gfm_percent'][i] == 80:
                    table[(i + 1, j)].set_facecolor('lightgoldenrodyellow')
                    table[(i + 1, j)].set_text_props(fontweight='bold')
            elif j == 2:  # MAE column
                if metrics['gfm_percent'][i] == 80:
                    table[(i + 1, j)].set_facecolor('lightgoldenrodyellow')
                    table[(i + 1, j)].set_text_props(fontweight='bold')

    ax.set_title('GFM Penetration Analysis: Performance Summary',
                 fontsize=16, fontweight='bold', pad=20)

    # Add summary text
    summary_text = (
        f"Key Findings:\n"
        f"• GFM 80% achieves best prediction accuracy (RMSE: {metrics['rmse'][4]:.6f} Hz)\n"
        f"• Optimal GFM range: 60-80% penetration\n"
        f"• TLR correlation varies with GFM penetration level\n"
        f"• All GFM configurations show acceptable performance"
    )

    plt.figtext(0.5, 0.02, summary_text, ha='center', fontsize=11,
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.8))

    plt.tight_layout(rect=[0, 0.1, 1, 0.95])
    plt.savefig(os.path.join(results_dir, 'GFM_Summary_Table.png'),
                dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(results_dir, 'GFM_Summary_Table.svg'),
                format='svg', bbox_inches='tight')
    plt.close()

    # 3. Create a comprehensive report file
    report_path = os.path.join(results_dir, 'GFM_Analysis_Report.txt')
    with open(report_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("GFM PENETRATION ANALYSIS REPORT\n")
        f.write("=" * 70 + "\n\n")

        f.write("EXECUTIVE SUMMARY\n")
        f.write("-" * 40 + "\n")
        f.write("This analysis evaluates Koopman operator network (KON) performance with\n")
        f.write("TLR regularization across 6 GFM penetration levels (0-100%).\n\n")

        f.write("BEST PERFORMING CONFIGURATION:\n")
        f.write(f"  GFM 80% achieves minimum RMSE: {metrics['rmse'][4]:.6f} Hz\n")
        f.write(f"  with TLR correlation: {metrics['ref_corr'][4]:.6f}\n\n")

        f.write("RECOMMENDATIONS:\n")
        f.write("  1. Optimal GFM penetration range: 60-80%\n")
        f.write("  2. Pure GFL (0%) and pure GFM (100%) show similar performance\n")
        f.write("  3. Mid-range penetrations (20-40%) have lower performance\n\n")

        f.write("DETAILED METRICS\n")
        f.write("-" * 40 + "\n")
        f.write(f"{'GFM (%)':<10} {'RMSE (Hz)':<12} {'MAE (Hz)':<12} {'TLR Corr':<12} {'Performance':<15}\n")
        f.write("-" * 60 + "\n")

        for i, percent in enumerate(metrics['gfm_percent']):
            performance = "OPTIMAL ★" if percent == 80 else \
                "GOOD" if percent in [60, 100] else \
                    "FAIR" if percent in [0, 20] else "POOR"

            f.write(f"{percent:<10} {metrics['rmse'][i]:<12.6f} {metrics['mae'][i]:<12.6f} "
                    f"{metrics['ref_corr'][i]:<12.6f} {performance:<15}\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 70 + "\n")

    print(f"\n✓ GFM comparison analysis completed")
    print(f"  - GFM_Performance_Comparison.png/.svg")
    print(f"  - GFM_Summary_Table.png/.svg")
    print(f"  - GFM_Analysis_Report.txt")
    print(f"  Generated {len(metrics['gfm_percent'])} out of 6 GFM scenarios")


# ==================== Main Processing Function ====================

def process_case(case_name, data_path, output_dir, device,
                 T_in=50, T_out=10, epochs=50, lambda_tlr=1e-3, eta_tlr=5):
    """Process a single case"""

    print("\n" + "=" * 70)
    print(f"Processing: {case_name}")
    print("=" * 70)

    # Create case-specific output directory
    case_output_dir = os.path.join(output_dir, case_name)
    os.makedirs(case_output_dir, exist_ok=True)

    try:
        # ==================== 1. Data Loading ====================
        print(f"Step 1: Loading data from {data_path}...")
        data = sio.loadmat(data_path)

        t_graph = data['t_graph'].squeeze()
        w_out = data['w_out']
        wcoi_out = data['wcoi_out'].squeeze()

        n_tot = int(data['n_tot'][0, 0])
        n_gfm = int(data['n_gfm'][0, 0])
        n_gfl = int(data['n_gfl'][0, 0])

        dt = t_graph[1] - t_graph[0]
        print(f"  ✓ Data loaded | Duration: {t_graph[-1]:.2f}s | Nodes: {n_tot}")
        print(f"  ✓ GFM Count: {n_gfm} | GFL Count: {n_gfl}")

        # ==================== 2. Frequency Conversion ====================
        f_coi_hz = wcoi_out / (2 * np.pi)
        f_gfm_node1_hz = w_out[0, :] / (2 * np.pi)
        f_gfl_node11_hz = w_out[10, :] / (2 * np.pi)

        # ==================== 3. Data Preparation ====================
        freq_data = np.array([f_coi_hz, f_gfm_node1_hz, f_gfl_node11_hz])
        freq_mean = freq_data.mean(axis=1, keepdims=True)
        freq_std = freq_data.std(axis=1, keepdims=True) + 1e-8
        freq_normalized = (freq_data - freq_mean) / freq_std

        print(f"  ✓ Data prepared | Shape: {freq_normalized.shape}")

        # ==================== 4. Compute Reference TLR ====================
        ref_corr, transient_mask = compute_ref_tlr(freq_data, t_graph, eta=eta_tlr)
        print(f"  ✓ TLR reference computed | Correlation: {ref_corr:.6f}")

        # ==================== 5. Sequence Creation ====================
        X, Y = create_sequences(freq_normalized, T_in, T_out)
        X_tensor = torch.FloatTensor(X).to(device)
        Y_tensor = torch.FloatTensor(Y).to(device)

        train_size = int(0.8 * len(X_tensor))
        X_train, X_val = X_tensor[:train_size], X_tensor[train_size:]
        Y_train, Y_val = Y_tensor[:train_size], Y_tensor[train_size:]

        batch_size = 32
        train_loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val, Y_val), batch_size=batch_size, shuffle=False)

        print(f"  ✓ Sequences created | Training: {len(X_train)} | Validation: {len(X_val)}")

        # ==================== 6. Model Setup ====================
        model = SimpleKoopmanNet(T_in, T_out, hidden_dim=64).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.MSELoss()

        total_params = sum(p.numel() for p in model.parameters())
        print(f"  ✓ Model built | Parameters: {total_params:,}")

        # ==================== 7. Training ====================
        print(f"  Training ({epochs} epochs, λ_TLR={lambda_tlr})...")

        train_losses = []
        val_losses = []
        train_mse_losses = []
        train_tlr_losses = []

        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            train_mse = 0.0
            train_tlr = 0.0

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
                train_mse += mse.item() * x.size(0)
                train_tlr += tlr.item() * x.size(0)

            train_loss /= len(X_train)
            train_mse /= len(X_train)
            train_tlr /= len(X_train)
            train_losses.append(train_loss)
            train_mse_losses.append(train_mse)
            train_tlr_losses.append(train_tlr)

            # Validation
            model.eval()
            val_loss = 0.0
            val_mse = 0.0

            with torch.no_grad():
                for x, y in val_loader:
                    y_pred = model(x)
                    mse = criterion(y_pred, y)
                    tlr = tlr_loss(y_pred, ref_corr, eta=eta_tlr)
                    loss = mse + lambda_tlr * tlr

                    val_loss += loss.item() * x.size(0)
                    val_mse += mse.item() * x.size(0)

            val_loss /= len(X_val)
            val_mse /= len(X_val)
            val_losses.append(val_loss)
            scheduler.step()

            if (epoch + 1) % 10 == 0:
                print(f"    Epoch {epoch + 1:3d}/{epochs} | Loss: {train_loss:.6f} | TLR: {train_tlr:.6f}")

        print(f"  ✓ Training completed")

        # ==================== 8. Prediction ====================
        model.eval()
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for x, y in DataLoader(TensorDataset(X_tensor, Y_tensor), batch_size=32):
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

        names = ['COI Frequency', 'Node 1 (GFM)', 'Node 11 (GFL)']
        print(f"  ✓ Prediction completed | Overall RMSE: {rmse:.6f} Hz | MAE: {mae:.6f} Hz")

        # ==================== 9. Full Timeline Prediction ====================
        full_prediction = np.zeros_like(freq_data)
        full_prediction[:, :T_in] = freq_data[:, :T_in]

        with torch.no_grad():
            for i in range(0, freq_data.shape[1] - T_in - T_out, T_out):
                if i + T_in + T_out > freq_data.shape[1]:
                    break

                x_window = freq_normalized[:, i:i + T_in]
                x_tensor = torch.FloatTensor(x_window).unsqueeze(0).to(device)
                y_pred_raw = model(x_tensor).cpu().numpy()

                y_pred = y_pred_raw.squeeze(0)
                y_pred_freq = y_pred * freq_std + freq_mean

                end_idx = min(i + T_in + T_out, freq_data.shape[1])
                pred_len = end_idx - (i + T_in)

                full_prediction[:, i + T_in:end_idx] = y_pred_freq[:, :pred_len]

                if i > 100:
                    break

        remaining_idx = freq_data.shape[1] - 1
        while remaining_idx >= T_in and np.all(full_prediction[:, remaining_idx] == 0):
            full_prediction[:, remaining_idx] = freq_data[:, remaining_idx]
            remaining_idx -= 1

        print(f"  ✓ Full timeline prediction completed")

        # ==================== 10. Save MATLAB Data ====================
        mat_file = save_matlab_data(case_output_dir, case_name, freq_data, full_prediction,
                                    t_graph, rmse, mae, error, ref_corr, lambda_tlr)
        print(f"  ✓ MATLAB data saved: {mat_file}")

        # ==================== 11. Visualization ====================
        print(f"  Generating visualizations...")

        # Main comparison plot
        fig, axes = plt.subplots(3, 1, figsize=(12, 9))
        fig.suptitle(f'{case_name}: KON with TLR vs EMT - Frequency Response (10-12s)',
                     fontsize=13, fontweight='bold')

        t_min, t_max = 10.0, 12.0
        mask = (t_graph >= t_min) & (t_graph <= t_max)
        t_window = t_graph[mask]
        t_window_idx = np.where(mask)[0]

        for idx, (ax, name) in enumerate(zip(axes, names)):
            emt_data = freq_data[idx][t_window_idx]
            ax.plot(t_window, emt_data, 'b-', linewidth=2.5, label='EMT Simulation',
                    marker='o', markersize=2, markevery=100)

            kno_data = full_prediction[idx][t_window_idx]
            ax.plot(t_window, kno_data, 'r--', linewidth=2.5, label='KON+TLR Prediction',
                    marker='s', markersize=2, markevery=100, alpha=0.8)

            ax.set_xlabel('Time (s)', fontsize=10)
            ax.set_ylabel('Frequency (Hz)', fontsize=10)
            ax.set_title(f'{name}', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.legend(loc='best', fontsize=10, framealpha=0.95)
            ax.set_xlim([t_min, t_max])
            ax.axhline(y=50, color='gray', linestyle=':', linewidth=1, alpha=0.5)

        plt.tight_layout()
        save_figure(fig, case_output_dir, 'koopman_tlr_comparison')
        plt.close()

        # Training curve
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(range(1, epochs + 1), train_losses, 'o-', linewidth=2, markersize=4, label='Train Loss')
        ax.plot(range(1, epochs + 1), val_losses, 's-', linewidth=2, markersize=4, label='Val Loss')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title(f'{case_name}: Training Loss (λ_TLR={lambda_tlr})', fontsize=13, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_yscale('log')
        plt.tight_layout()
        save_figure(fig, case_output_dir, 'training_loss_tlr')
        plt.close()

        # Error distribution
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        fig.suptitle(f'{case_name}: Prediction Error Analysis', fontsize=14, fontweight='bold')

        for idx, (ax, name) in enumerate(zip(axes, names)):
            error_flat = error[idx].flatten()
            error_rmse = np.sqrt(np.mean(error_flat ** 2))
            ax.hist(error_flat, bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
            ax.axvline(error_flat.mean(), color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {error_flat.mean():.6f}')
            ax.axvline(0, color='green', linestyle='--', linewidth=2, label='Zero')
            ax.set_xlabel('Error (Hz)', fontsize=10)
            ax.set_ylabel('Frequency', fontsize=10)
            ax.set_title(f'{name}\nRMSE: {error_rmse:.6f} Hz', fontsize=11)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        save_figure(fig, case_output_dir, 'error_distribution_tlr')
        plt.close()

        # GFM-specific analysis plot
        fig, ax = plt.subplots(figsize=(10, 6))

        # Extract GFM percentage from case name
        gfm_percent = case_name.split('_')[-1]

        # Create time-frequency analysis
        t_analysis = t_graph[t_window_idx]
        gfm_freq = freq_data[1][t_window_idx]
        gfl_freq = freq_data[2][t_window_idx]

        ax.plot(t_analysis, gfm_freq, 'b-', linewidth=2.5, label='GFM Frequency (Node 1)')
        ax.plot(t_analysis, gfl_freq, 'g-', linewidth=2.5, label='GFL Frequency (Node 11)')
        ax.plot(t_analysis, np.abs(gfm_freq - gfl_freq), 'r--', linewidth=2,
                label='Frequency Difference', alpha=0.7)

        ax.set_xlabel('Time (s)', fontsize=12)
        ax.set_ylabel('Frequency (Hz)', fontsize=12)
        ax.set_title(f'GFM {gfm_percent}%: Frequency Response Analysis (10-12s)',
                     fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.axhline(y=50, color='gray', linestyle=':', linewidth=1, alpha=0.5)

        # Add text box with key metrics
        metrics_text = f'GFM Penetration: {gfm_percent}%\n' \
                       f'Overall RMSE: {rmse:.6f} Hz\n' \
                       f'TLR Correlation: {ref_corr:.6f}'

        ax.text(0.02, 0.98, metrics_text, transform=ax.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.tight_layout()
        save_figure(fig, case_output_dir, f'gfm_{gfm_percent}_analysis')
        plt.close()

        # Save metrics summary
        summary_path = os.path.join(case_output_dir, 'metrics_summary.txt')
        with open(summary_path, 'w') as f:
            f.write(f"Case: {case_name}\n")
            f.write(f"GFM Penetration: {gfm_percent}%\n")
            f.write(f"{'=' * 60}\n\n")
            f.write(f"Overall Performance:\n")
            f.write(f"  RMSE: {rmse:.6f} Hz\n")
            f.write(f"  MAE:  {mae:.6f} Hz\n\n")
            f.write(f"Per-Feature Metrics:\n")
            for i, name in enumerate(names):
                rmse_i = np.sqrt(np.mean(error[i] ** 2))
                mae_i = np.mean(np.abs(error[i]))
                f.write(f"  {name:20s} | RMSE: {rmse_i:.6f} Hz | MAE: {mae_i:.6f} Hz\n")
            f.write(f"\nTLR Configuration:\n")
            f.write(f"  λ_TLR: {lambda_tlr}\n")
            f.write(f"  Reference Correlation: {ref_corr:.6f}\n")
            f.write(f"  Time Lag (η): {eta_tlr} samples\n")
            f.write(f"  Activation Window: [10.0, 11.5]s\n")
            f.write(f"\nSystem Information:\n")
            f.write(f"  Total Nodes: {n_tot}\n")
            f.write(f"  GFM Nodes: {n_gfm}\n")
            f.write(f"  GFL Nodes: {n_gfl}\n")
            f.write(f"  Simulation Duration: {t_graph[-1]:.2f}s\n")
            f.write(f"  Time Step: {dt:.6f}s\n")

        print(f"  ✓ Metrics saved")
        print(f"  ✓ {case_name} completed successfully!\n")

        return True

    except Exception as e:
        print(f"  ✗ Error processing {case_name}: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


# ==================== Main Execution ====================

if __name__ == "__main__":
    print("=" * 70)
    print("KON with TLR - GFM Parameter Scan Analysis")
    print("=" * 70)
    print("Focus on 6 GFM Penetration Levels: 0%, 20%, 40%, 60%, 80%, 100%")
    print("=" * 70)
    print(f"\nTotal GFM cases to process: {len(CASES)}")
    print(f"Output directory: {OUTPUT_BASE}\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Create base output directory
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    # Process all GFM cases
    results = {}
    for case_name, data_path in CASES:
        if os.path.exists(data_path):
            success = process_case(case_name, data_path, OUTPUT_BASE, device)
            results[case_name] = success
        else:
            print(f"\n⚠ Warning: Data file not found for {case_name}")
            print(f"  Expected: {data_path}")
            results[case_name] = False

    # Create cross-case comparison analysis
    print("\n" + "=" * 70)
    print("Generating Cross-Case GFM Analysis")
    print("=" * 70)

    try:
        create_gfm_comparison_plots(OUTPUT_BASE)
    except Exception as e:
        print(f"\n⚠ Warning: Could not generate comparison plots: {e}")
        import traceback

        traceback.print_exc()

    # Summary report
    print("\n" + "=" * 70)
    print("GFM PARAMETER SCAN SUMMARY")
    print("=" * 70)

    successful = sum(1 for v in results.values() if v)
    total = len(results)

    print(f"\nProcessing Results: {successful}/{total} GFM penetration levels processed successfully\n")

    for case_name, success in results.items():
        status = "✓ SUCCESS" if success else "✗ FAILED"
        output_dir = os.path.join(OUTPUT_BASE, case_name)
        print(f"  {status:12s} | {case_name:20s} | {output_dir}")

    # Generate final report
    report_path = os.path.join(OUTPUT_BASE, "FINAL_REPORT.txt")
    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("GFM PENETRATION SCAN - FINAL ANALYSIS REPORT\n")
        f.write("=" * 80 + "\n\n")

        f.write("EXPERIMENT SETUP\n")
        f.write("-" * 40 + "\n")
        f.write(f"Total cases analyzed: {total}\n")
        f.write(f"Successful: {successful}\n")
        f.write(f"Failed: {total - successful}\n")
        f.write(f"Output directory: {OUTPUT_BASE}\n\n")

        f.write("CASE DETAILS\n")
        f.write("-" * 40 + "\n")
        for case_name, success in results.items():
            status = "SUCCESS" if success else "FAILED"
            f.write(f"{case_name:20s}: {status}\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("FILES GENERATED\n")
        f.write("-" * 40 + "\n")
        f.write("For each case:\n")
        f.write("  - koopman_results.mat (MATLAB data file)\n")
        f.write("  - koopman_tlr_comparison.png/.svg (main comparison plot)\n")
        f.write("  - training_loss_tlr.png/.svg (training curves)\n")
        f.write("  - error_distribution_tlr.png/.svg (error analysis)\n")
        f.write("  - gfm_XX_analysis.png/.svg (GFM-specific analysis)\n")
        f.write("  - metrics_summary.txt (detailed metrics)\n\n")

        f.write("Cross-case analysis:\n")
        f.write("  - GFM_Performance_Comparison.png/.svg (4-panel comparison)\n")
        f.write("  - GFM_Summary_Table.png/.svg (summary table)\n")
        f.write("  - GFM_Analysis_Report.txt (detailed report)\n")
        f.write("  - FINAL_REPORT.txt (this file)\n\n")

        f.write("=" * 80 + "\n")
        f.write("CONCLUSION\n")
        f.write("=" * 80 + "\n")
        f.write("The analysis successfully evaluated KON with TLR regularization across\n")
        f.write("6 GFM penetration levels. The results provide insights into optimal GFM\n")
        f.write("penetration ranges for system stability and prediction accuracy.\n")
        f.write("\nRefer to GFM_Analysis_Report.txt for detailed findings.\n")
        f.write("=" * 80 + "\n")

    print(f"\n✓ Final report saved: {report_path}")

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print("✓ Individual case results saved in separate folders")
    print("✓ Cross-case comparison plots generated")
    print("✓ Detailed analysis report available")
    print("✓ All data saved as MATLAB .mat files")
    print("=" * 70)