# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CFR Analysis with Pure Matplotlib 3D Visualization - MATLAB Data Export
纯Matplotlib实现的超酷3D协调质量分析 - MATLAB数据导出版
"""

import warnings

warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from pathlib import Path
import scipy.io as sio

print("=" * 120)
print("SUPER COOL 3D CFR VISUALIZATION: MATLAB DATA EXPORT")
print("超酷3D可视化：MATLAB数据导出版")
print("=" * 120)


# ==================== Model Classes ====================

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


# ==================== Super Cool 3D CFR Analysis ====================

class SuperCool3DCFR:
    """超酷的3D CFR可视化分析"""

    def __init__(self, dt=0.5e-3):
        self.dt = dt
        # 时间延迟尺度到500ms
        self.eta_array_continuous = np.logspace(np.log10(1), np.log10(500), 80)  # 1ms到500ms
        self.results = {}
        print("🚀 Super Cool 3D Visualization Initialized for MATLAB Export")

    def analyze_eigenvalue_dynamics(self, eigenvalues, gfm_penetration):
        """分析特征值动态特性"""
        eigenvalues = np.array(eigenvalues)
        real_parts = eigenvalues.real
        imag_parts = eigenvalues.imag
        stable_mask = real_parts < 0
        time_constants = np.full_like(real_parts, np.inf)
        time_constants[stable_mask] = -self.dt / real_parts[stable_mask]
        gfl_mask = (time_constants < 0.1) & stable_mask
        gfm_mask = (time_constants >= 0.1) & (time_constants < 1) & stable_mask
        system_mask = (time_constants >= 1) | (~stable_mask)

        return {
            'eigenvalues': eigenvalues,
            'real_parts': real_parts,
            'imag_parts': imag_parts,
            'time_constants': time_constants,
            'stable_mask': stable_mask,
            'gfl_mask': gfl_mask,
            'gfm_mask': gfm_mask,
            'system_mask': system_mask,
            'gfl_count': np.sum(gfl_mask),
            'gfm_count': np.sum(gfm_mask),
            'system_count': np.sum(system_mask),
            'stable_count': np.sum(stable_mask)
        }

    def classify_modes_power_system_based(self, eigenvalues, gfm_penetration):
        """基于电力系统知识的模态分类"""
        eigenvalue_analysis = self.analyze_eigenvalue_dynamics(eigenvalues, gfm_penetration)
        gfm_ratio = gfm_penetration / 100.0

        if gfm_ratio < 0.3:
            gfl_threshold = 0.05
            gfm_threshold = 0.2
        elif gfm_ratio > 0.7:
            gfl_threshold = 0.02
            gfm_threshold = 0.5
        else:
            gfl_threshold = 0.03
            gfm_threshold = 0.3

        time_constants = eigenvalue_analysis['time_constants']
        stable_mask = eigenvalue_analysis['stable_mask']
        gfl_mask = (time_constants < gfl_threshold) & stable_mask
        gfm_mask = (time_constants >= gfl_threshold) & (time_constants < gfm_threshold) & stable_mask
        system_mask = (time_constants >= gfm_threshold) | (~stable_mask)

        return {
            'time_constants': time_constants,
            'gfl_mask': gfl_mask,
            'gfm_mask': gfm_mask,
            'system_mask': system_mask,
            'gfl_count': np.sum(gfl_mask),
            'gfm_count': np.sum(gfm_mask),
            'system_count': np.sum(system_mask),
            'stable_count': np.sum(stable_mask),
            'gfl_threshold': gfl_threshold,
            'gfm_threshold': gfm_threshold
        }

    def compute_gamma_eta_continuous(self, eigenvalues, classification, observable_energy, gfm_penetration):
        """计算Γ_η随η的连续变化曲线"""
        time_constants = classification['time_constants']
        eta_seconds = self.eta_array_continuous / 1000.0
        cfr_eta = np.zeros(len(eta_seconds))
        tlr_gfm_eta = np.zeros(len(eta_seconds))
        tlr_gfl_eta = np.zeros(len(eta_seconds))
        gamma_eta = np.zeros(len(eta_seconds))

        for i, eta in enumerate(eta_seconds):
            stable_mask = classification['gfl_mask'] | classification['gfm_mask']
            if np.any(stable_mask):
                decay_gfl = np.exp(-eta / np.maximum(time_constants[classification['gfl_mask']], 1e-6))
                decay_gfm = np.exp(-eta / np.maximum(time_constants[classification['gfm_mask']], 1e-6))
                decay_all = np.exp(-eta / np.maximum(time_constants[stable_mask], 1e-6))

                weights_gfl = observable_energy[classification['gfl_mask']] / np.sum(
                    observable_energy[classification['gfl_mask']]) if np.any(classification['gfl_mask']) else 0
                weights_gfm = observable_energy[classification['gfm_mask']] / np.sum(
                    observable_energy[classification['gfm_mask']]) if np.any(classification['gfm_mask']) else 0
                weights_all = observable_energy[stable_mask] / np.sum(observable_energy[stable_mask])

                if np.any(classification['gfl_mask']):
                    tlr_gfl_eta[i] = np.sum(weights_gfl * decay_gfl)
                if np.any(classification['gfm_mask']):
                    tlr_gfm_eta[i] = np.sum(weights_gfm * decay_gfm)
                cfr_eta[i] = np.sum(weights_all * decay_all)

                product = tlr_gfm_eta[i] * tlr_gfl_eta[i]
                if product > 1e-6:
                    gamma_eta[i] = cfr_eta[i] / product
                else:
                    gamma_eta[i] = 1.0

        return {
            'eta_ms': self.eta_array_continuous,
            'cfr_eta': cfr_eta,
            'tlr_gfm_eta': tlr_gfm_eta,
            'tlr_gfl_eta': tlr_gfl_eta,
            'gamma_eta': gamma_eta
        }

    def export_for_matlab(self):
        """导出MATLAB格式数据"""
        if len(self.results) < 2:
            print("❌ Need at least 2 scenarios for export")
            return

        print("\n📤 Exporting data for MATLAB visualization...")

        # 准备数据
        scenarios = sorted(self.results.keys(), key=lambda x: self.results[x]['gfm_penetration'])
        gfm_percents = np.array([self.results[name]['gfm_penetration'] for name in scenarios])
        eta_points = self.eta_array_continuous
        X, Y = np.meshgrid(eta_points, gfm_percents)
        Z = np.zeros_like(X)

        for i, scenario in enumerate(scenarios):
            result = self.results[scenario]
            gamma_curves = result['gamma_curves']
            Z[i, :] = gamma_curves['gamma_eta']

        # 为MATLAB准备轨迹数据
        trajectory_data = {}
        for i, (scenario, color_idx) in enumerate(zip(scenarios, range(len(scenarios)))):
            result = self.results[scenario]
            gamma_curves = result['gamma_curves']
            gfm_percent = result['gfm_penetration']

            trajectory_data[f'traj_{color_idx + 1}'] = {
                'eta': gamma_curves['eta_ms'],
                'gamma': gamma_curves['gamma_eta'],
                'gfm_percent': gfm_percent,
                'description': result['description']
            }

        # 导出到.mat文件
        matlab_data = {
            'X': X,
            'Y': Y,
            'Z': Z,
            'eta_points': eta_points,
            'gfm_percents': gfm_percents,
            'num_scenarios': len(scenarios),
            'num_eta_points': len(eta_points),
            'trajectory_data': trajectory_data
        }

        sio.savemat('cfr_3d_data.mat', matlab_data)

        print(f"✅ Exported data to cfr_3d_data.mat")
        print(f"   Grid size: {X.shape}")
        print(f"   Scenarios: {len(scenarios)} (GFM: {gfm_percents.tolist()}%)")
        print(f"   Time points: {len(eta_points)} (1ms to 500ms)")

        # 同时生成简化的CSV文件便于调试
        csv_data = []
        csv_data.append(['eta_ms'] + [f'GFM_{gp}%' for gp in gfm_percents])
        for i, eta in enumerate(eta_points):
            row = [eta] + [Z[j, i] for j in range(len(gfm_percents))]
            csv_data.append(row)

        import csv
        with open('cfr_3d_data.csv', 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerows(csv_data)

        print("✅ Exported data to cfr_3d_data.csv (for debugging)")

    def analyze_model_enhanced(self, checkpoint_path, scenario_name, description, gfm_pen):
        """增强模型分析"""
        try:
            model = SimpleKoopmanNet(t_in=50, t_out=10, hidden_dim=64).to('cpu')
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'])
            metadata = checkpoint.get('metadata', {})

            model.eval()
            A_K = model.koopman_matrix.detach().cpu().numpy()
            eigenvalues = np.linalg.eigvals(A_K)

            print(f"\n{description} (GFM {gfm_pen}%)")
            print("-" * 60)

            eigenvalue_analysis = self.analyze_eigenvalue_dynamics(eigenvalues, gfm_pen)
            classification = self.classify_modes_power_system_based(eigenvalues, gfm_pen)

            print(f"  Stable modes: {eigenvalue_analysis['stable_count']}")
            print(f"  GFL modes: {classification['gfl_count']}")
            print(f"  GFM modes: {classification['gfm_count']}")

            observable_energy = np.ones(len(eigenvalues)) / len(eigenvalues)
            gamma_curves = self.compute_gamma_eta_continuous(eigenvalues, classification, observable_energy, gfm_pen)

            print(f"  Γ_η range: [{np.min(gamma_curves['gamma_eta']):.3f}, {np.max(gamma_curves['gamma_eta']):.3f}]")

            self.results[scenario_name] = {
                'description': description,
                'gfm_penetration': gfm_pen,
                'eigenvalues': eigenvalues,
                'eigenvalue_analysis': eigenvalue_analysis,
                'classification': classification,
                'gamma_curves': gamma_curves,
                'metadata': metadata
            }

            return True

        except Exception as e:
            print(f"  Error: {str(e)}")
            import traceback
            traceback.print_exc()
            return False


# ==================== Main Execution ====================

def main():
    """主函数"""
    checkpoint_dir = Path('./tlr_checkpoints')

    print(f"Looking for checkpoints in: {checkpoint_dir.absolute()}")

    scenarios = [
        ('case4_gfm_0pct', 'GFM 0%', 0),
        ('case4_gfm_20pct', 'GFM 20%', 20),
        ('case4_gfm_40pct', 'GFM 40%', 40),
        ('case4_gfm_60pct', 'GFM 60%', 60),
        ('case4_gfm_80pct', 'GFM 80%', 80),
        ('case4_gfm_100pct', 'GFM 100%', 100),
    ]

    analyzer = SuperCool3DCFR(dt=0.5e-3)

    print("\n[STAGE 1] DATA ANALYSIS")
    print("-" * 60)

    analysis_count = 0
    for scenario_name, description, gfm_pen in scenarios:
        checkpoint_path = checkpoint_dir / f'koopman_tlr_{scenario_name}.pth'
        print(f"\nChecking: {checkpoint_path}")

        if not checkpoint_path.exists():
            print(f"❌ {description}: Checkpoint not found at {checkpoint_path}")
            continue

        try:
            print(f"✅ Found checkpoint for {description}")
            success = analyzer.analyze_model_enhanced(checkpoint_path, scenario_name, description, gfm_pen)
            if success:
                print("  ✅ Analysis completed")
                analysis_count += 1
        except Exception as e:
            print(f"❌ Error analyzing {description}: {str(e)}")
            import traceback
            traceback.print_exc()

    print(f"\nAnalyzed {analysis_count} scenarios successfully")

    if len(analyzer.results) < 2:
        print(f"\n❌ Need at least 2 scenarios for export, got {len(analyzer.results)}")
        return

    print("\n[STAGE 2] EXPORTING FOR MATLAB")
    print("-" * 60)
    analyzer.export_for_matlab()

    print(f"\n{'=' * 120}")
    print("🎉 MATLAB DATA EXPORT COMPLETE! 🎉")
    print("=" * 120)
    print("\n📊 Generated Files:")
    print("  📁 cfr_3d_data.mat - MATLAB数据文件")
    print("  📁 cfr_3d_data.csv - CSV数据文件 (用于调试)")
    print("\n🔧 MATLAB Usage:")
    print("  1. 将cfr_3d_data.mat复制到MATLAB工作目录")
    print("  2. 运行下方的MATLAB代码")


if __name__ == "__main__":
    main()