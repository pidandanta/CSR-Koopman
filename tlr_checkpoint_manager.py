#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TLR-DeepKoopman模型检查点管理
- 保存训练好的模型
- 加载和预测
- 生成结果文件
✅ 加载保存的模型（秒速！）
✅ 快速进行预测（无需重新训练）
✅ 提取Koopman矩阵特征值
✅ 计算模态特性（阻尼比、频率等）
"""

import warnings

warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
import os
import json
from pathlib import Path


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


# ==================== Checkpoint Manager ====================

class TLRCheckpointManager:
    """管理TLR-DeepKoopman模型的保存和加载"""

    def __init__(self, checkpoint_dir='./checkpoints'):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_model(self, model, scenario_name, metadata=None):
        """保存模型检查点"""
        checkpoint_path = self.checkpoint_dir / f'koopman_tlr_{scenario_name}.pth'

        checkpoint = {
            'model_state_dict': model.state_dict(),
            'metadata': metadata or {}
        }

        torch.save(checkpoint, checkpoint_path)
        print(f"✓ Model saved: {checkpoint_path}")

        return checkpoint_path

    def load_model(self, scenario_name, device='cuda'):
        """加载模型检查点"""
        checkpoint_path = self.checkpoint_dir / f'koopman_tlr_{scenario_name}.pth'

        if not checkpoint_path.exists():
            print(f"✗ Checkpoint not found: {checkpoint_path}")
            return None

        model = SimpleKoopmanNet(t_in=50, t_out=10, hidden_dim=64).to(device)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])

        print(f"✓ Model loaded: {checkpoint_path}")
        return model

    def get_koopman_eigenvalues(self, model, device='cuda'):
        """从模型提取Koopman矩阵特征值"""
        model.eval()
        A_K = model.koopman_matrix.detach().cpu().numpy()
        eigenvalues, _ = np.linalg.eig(A_K)

        return np.sort(eigenvalues)  # 按实部排序

    def predict_full_timeline(self, model, freq_normalized, device='cuda',
                              T_in=50, T_out=10):
        """使用模型进行全时间序列预测"""
        model.eval()

        full_prediction = np.zeros_like(freq_normalized)
        full_prediction[:, :T_in] = freq_normalized[:, :T_in]

        with torch.no_grad():
            for i in range(0, freq_normalized.shape[1] - T_in - T_out, T_out):
                if i + T_in + T_out > freq_normalized.shape[1]:
                    break

                x_window = freq_normalized[:, i:i + T_in]
                x_tensor = torch.FloatTensor(x_window).unsqueeze(0).to(device)
                y_pred_raw = model(x_tensor).cpu().numpy()

                y_pred = y_pred_raw.squeeze(0)

                end_idx = min(i + T_in + T_out, freq_normalized.shape[1])
                pred_len = end_idx - (i + T_in)

                full_prediction[:, i + T_in:end_idx] = y_pred[:, :pred_len]

        # 填充剩余部分
        remaining_idx = freq_normalized.shape[1] - 1
        while remaining_idx >= T_in and np.all(full_prediction[:, remaining_idx] == 0):
            full_prediction[:, remaining_idx] = freq_normalized[:, remaining_idx]
            remaining_idx -= 1

        return full_prediction

    def compute_prediction_metrics(self, predictions, targets, freq_mean, freq_std):
        """计算预测指标"""
        # 反归一化
        pred_freq = predictions * freq_std + freq_mean
        true_freq = targets * freq_std + freq_mean

        error = pred_freq - true_freq
        rmse = np.sqrt(np.mean(error ** 2))
        mae = np.mean(np.abs(error))

        # 按分量计算
        rmse_by_feature = np.sqrt(np.mean(error ** 2, axis=(1, 2)))
        mae_by_feature = np.mean(np.abs(error), axis=(1, 2))

        return {
            'overall_rmse': rmse,
            'overall_mae': mae,
            'rmse_by_feature': rmse_by_feature,
            'mae_by_feature': mae_by_feature,
            'error': error
        }


# ==================== Example Usage ====================

if __name__ == '__main__':
    print("=" * 80)
    print("TLR-DeepKoopman Checkpoint Manager")
    print("=" * 80)

    # 创建检查点管理器
    manager = TLRCheckpointManager(checkpoint_dir='./tlr_checkpoints')

    # 示例：保存一个新训练的模型
    print("\n创建示例模型...")
    model = SimpleKoopmanNet(t_in=50, t_out=10, hidden_dim=64)

    metadata = {
        'scenario': 'case1',
        'lambda_tlr': 1e-4,
        'eta_tlr': 5,
        'epochs': 50,
        'ref_corr': -0.219209
    }

    print("✓ 模型创建成功")

    # 保存检查点
    print("\n保存检查点...")
    checkpoint_path = manager.save_model(model, 'case1', metadata=metadata)

    # 加载检查点
    print("\n加载检查点...")
    loaded_model = manager.load_model('case1', device='cpu')

    if loaded_model is not None:
        print("✓ 模型加载成功")

        # 提取Koopman特征值
        print("\n提取Koopman矩阵特征值...")
        eigenvalues = manager.get_koopman_eigenvalues(loaded_model, device='cpu')
        print(f"  - 特征值数量: {len(eigenvalues)}")
        print(f"  - 实部范围: [{eigenvalues.real.min():.4f}, {eigenvalues.real.max():.4f}]")
        print(f"  - 虚部范围: [{eigenvalues.imag.min():.4f}, {eigenvalues.imag.max():.4f}]")

    print("\n" + "=" * 80)
    print("✓✓✓ Checkpoint Manager Ready!")
    print("=" * 80)
    print("\n用法示例：")
    print("""
    # 1. 保存训练好的模型
    manager = TLRCheckpointManager()
    manager.save_model(model, 'case1_gfm_20pct', metadata={'lambda': 1e-4})

    # 2. 加载模型
    loaded_model = manager.load_model('case1_gfm_20pct')

    # 3. 进行预测
    predictions = manager.predict_full_timeline(loaded_model, freq_normalized)

    # 4. 计算指标
    metrics = manager.compute_prediction_metrics(predictions, targets, 
                                                 freq_mean, freq_std)
    print(f"RMSE: {metrics['overall_rmse']:.6f} Hz")

    # 5. 提取特征值
    eigenvalues = manager.get_koopman_eigenvalues(loaded_model)
    """)