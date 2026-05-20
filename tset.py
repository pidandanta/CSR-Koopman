import koopmanlab as kp
import torch

# 设置设备为 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 初始化 KNO2d 模型并加载到 GPU
MLP_KNO_2D = kp.model.koopman(
    backbone="KNO2d",
    autoencoder="MLP",
    o=128, m=10, r=6, t_in=10,
    device=device
)
MLP_KNO_2D.compile()

# 检查模型参数是否在 GPU 上
for name, param in MLP_KNO_2D.kernel.named_parameters():
    print(f"参数 {name} 所在设备: {param.device}")
    break  # 仅打印第一个参数验证