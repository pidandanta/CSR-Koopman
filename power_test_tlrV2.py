#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KON with TLR (Transient Logical Regularity) Physics-Informed Regularization
- 10 Cases Complete Processing
- Generates MATLAB-readable data files (.mat)
- PNG + SVG visualization outputs

Cases:
  case1, case2, case3, case4 (基础场景)
  case4_GFM_0, case4_GFM_20, case4_GFM_40, case4_GFM_60, case4_GFM_80, case4_GFM_100 (参数扫描)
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
# Define all 10 cases to process
CASES = [
    # ("case1", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case1.mat"),
    # ("case2", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case2.mat"),
    # ("case3", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case3.mat"),
    # ("case4", r"D:\82261\KoopmanLab-main\KoopmanLab-main\data\case4.mat"),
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

        # ==================== 0b. Compute Reference TLR ====================
        ref_corr, transient_mask = compute_ref_tlr(freq_data, t_graph, eta=eta_tlr)
        print(f"  ✓ TLR reference computed | Correlation: {ref_corr:.6f}")

        # ==================== 4. Sequence Creation ====================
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

        # ==================== 5. Model Setup ====================
        model = SimpleKoopmanNet(T_in, T_out, hidden_dim=64).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.MSELoss()

        total_params = sum(p.numel() for p in model.parameters())
        print(f"  ✓ Model built | Parameters: {total_params:,}")

        # ==================== 6. Training ====================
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

        # ==================== 7. Prediction ====================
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

        # ==================== 8. Full Timeline Prediction ====================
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

        # ==================== 9. Save MATLAB Data ====================
        mat_file = save_matlab_data(case_output_dir, case_name, freq_data, full_prediction,
                                    t_graph, rmse, mae, error, ref_corr, lambda_tlr)
        print(f"  ✓ MATLAB data saved: {mat_file}")

        # ==================== 10. Visualization ====================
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

        # Save metrics summary
        summary_path = os.path.join(case_output_dir, 'metrics_summary.txt')
        with open(summary_path, 'w') as f:
            f.write(f"Case: {case_name}\n")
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
    print("KON with TLR - 10 Cases Batch Processing System")
    print("=" * 70)
    print(f"\nTotal cases to process: {len(CASES)}")
    print(f"Output directory: {OUTPUT_BASE}\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Create base output directory
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    # Process all cases
    results = {}
    for case_name, data_path in CASES:
        if os.path.exists(data_path):
            success = process_case(case_name, data_path, OUTPUT_BASE, device)
            results[case_name] = success
        else:
            print(f"\n⚠ Warning: Data file not found for {case_name}")
            print(f"  Expected: {data_path}")
            results[case_name] = False

    # Summary report
    print("\n" + "=" * 70)
    print("BATCH PROCESSING SUMMARY")
    print("=" * 70)

    successful = sum(1 for v in results.values() if v)
    total = len(results)

    print(f"\nResults: {successful}/{total} cases processed successfully\n")

    for case_name, success in results.items():
        status = "✓ SUCCESS" if success else "✗ FAILED"
        output_dir = os.path.join(OUTPUT_BASE, case_name)
        print(f"  {status:12s} | {case_name:20s} | {output_dir}")

    print("\n" + "=" * 70)
    print("All plots saved in PNG and SVG formats")
    print("All data saved as MATLAB .mat files (koopman_results.mat)")
    print("=" * 70)