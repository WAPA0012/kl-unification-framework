"""
信涌编码器 v1.0 - WaveEncoder
同一个 Fourier 坐标网络同时编码图片和声音
"""

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import scipy.io.wavfile as wavfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# ============================================================
# 核心模型
# ============================================================

class FourierFeatures(nn.Module):
    """Fourier 特征映射：坐标 → 高维正弦/余弦波（多尺度）"""
    def __init__(self, coord_dim, num_features=256, scales=None):
        super().__init__()
        if scales is None:
            scales = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
        per_scale = num_features // len(scales)
        B_list = []
        for s in scales:
            B_list.append(torch.randn(per_scale, coord_dim) * s)
        self.register_buffer('B', torch.cat(B_list, dim=0))
        self.num_features = self.B.shape[0]

    def forward(self, p):
        # p: (batch, coord_dim)
        proj = 2 * torch.pi * p @ self.B.T  # (batch, num_features)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class WaveEncoder(nn.Module):
    """
    信涌编码器：统一多模态波编码

    所有模态（图片、声音、文字）用同一个网络，
    只是输入坐标的含义不同：
      图片: p = (x, y)    → 输出 RGB
      声音: p = (t,)      → 输出 振幅
    """
    def __init__(self, coord_dim, fourier_features=256, hidden=256, out_dim=3, num_layers=4, scales=None):
        super().__init__()
        self.fourier = FourierFeatures(coord_dim, fourier_features, scales=scales)
        layers = []
        in_dim = self.fourier.num_features * 2
        for _ in range(num_layers):
            layers.extend([nn.Linear(in_dim, hidden), nn.SiLU()])
            in_dim = hidden
        layers.append(nn.Linear(hidden, out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, p):
        return self.mlp(self.fourier(p))

    def encode(self, p):
        """返回倒数第二层的嵌入（用于跨模态）"""
        x = self.fourier(p)
        for layer in self.mlp[:-1]:
            x = layer(x)
        return x


# ============================================================
# 实验一：编码图片
# ============================================================

def create_test_image(size=64):
    """生成一张测试图片：彩色同心圆"""
    img = np.zeros((size, size, 3), dtype=np.float32)
    cx, cy = size // 2, size // 2
    for i in range(size):
        for j in range(size):
            r = np.sqrt((i - cx)**2 + (j - cy)**2)
            img[i, j, 0] = np.sin(r * 0.3) * 0.5 + 0.5  # R
            img[i, j, 1] = np.sin(r * 0.3 + 2.094) * 0.5 + 0.5  # G
            img[i, j, 2] = np.sin(r * 0.3 + 4.189) * 0.5 + 0.5  # B
    return img


def test_image_encoding():
    """用同一个 WaveEncoder 编码并重建图片"""
    print("=" * 60)
    print("实验一：WaveEncoder 编码图片")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 生成测试图片
    size = 64
    img = create_test_image(size)

    # 准备坐标和颜色数据
    coords = []
    colors = []
    for i in range(size):
        for j in range(size):
            coords.append([j / (size - 1), i / (size - 1)])
            colors.append(img[i, j])

    coords = torch.tensor(coords, dtype=torch.float32).to(device)
    colors = torch.tensor(colors, dtype=torch.float32).to(device)

    # 创建 WaveEncoder：输入2D坐标，输出3维RGB
    model = WaveEncoder(coord_dim=2, fourier_features=256, hidden=256, out_dim=3, num_layers=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2000)

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"设备: {device}")
    print(f"图片大小: {size}x{size} = {size*size} 个像素点")
    print()

    # 训练
    best_psnr = 0
    for step in range(1, 2001):
        optimizer.zero_grad()
        pred = model(coords)
        loss = ((pred - colors) ** 2).mean()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % 500 == 0:
            with torch.no_grad():
                mse = loss.item()
                psnr = 10 * np.log10(1.0 / max(mse, 1e-10))
                best_psnr = max(best_psnr, psnr)
                print(f"  Step {step:4d} | MSE: {mse:.6f} | PSNR: {psnr:.1f} dB")

    # 重建图片
    with torch.no_grad():
        pred_img = model(coords).cpu().numpy().reshape(size, size, 3)
        pred_img = np.clip(pred_img, 0, 1)

    # 保存结果
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    axes[1].imshow(pred_img)
    axes[1].set_title(f'WaveEncoder Reconstructed\nPSNR: {best_psnr:.1f} dB')
    axes[1].axis('off')
    plt.tight_layout()

    save_path = os.path.join(os.path.dirname(__file__), 'result_image.png')
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"\n图片已保存: {save_path}")
    print(f"最终 PSNR: {best_psnr:.1f} dB")

    return model, best_psnr


# ============================================================
# 实验二：用同一个 WaveEncoder 编码声音
# ============================================================

def create_test_audio(duration=1.0, sr=16000):
    """生成测试声音：C大调和弦 C-E-G"""
    t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    # C4=261.63Hz, E4=329.63Hz, G4=392.00Hz
    signal = (
        0.4 * np.sin(2 * np.pi * 261.63 * t) +
        0.3 * np.sin(2 * np.pi * 329.63 * t) +
        0.3 * np.sin(2 * np.pi * 392.00 * t)
    )
    # 归一化到 [-1, 1]
    signal = signal / np.max(np.abs(signal))
    return t, signal, sr


def test_audio_encoding():
    """用同一个 WaveEncoder 编码并重建声音"""
    print("\n" + "=" * 60)
    print("实验二：WaveEncoder 编码声音")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 生成测试声音
    t, signal, sr = create_test_audio(duration=1.0, sr=16000)
    signal_norm = (signal + 1) / 2  # 归一化到 [0, 1] 便于网络学习

    # 准备坐标和信号值
    t_norm = t / t[-1]  # 归一化时间到 [0, 1]
    coords = torch.tensor(t_norm, dtype=torch.float32).unsqueeze(1).to(device)
    values = torch.tensor(signal_norm, dtype=torch.float32).unsqueeze(1).to(device)

    # 创建 WaveEncoder：输入1D时间坐标，输出1维振幅
    # 注意：和图片用的是同一个类！只是 coord_dim 不同
    # 声音频率高，需要更大的 scale 范围
    audio_scales = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0]
    model = WaveEncoder(coord_dim=1, fourier_features=512, hidden=256, out_dim=1, num_layers=4, scales=audio_scales).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5000)

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"设备: {device}")
    print(f"声音长度: {len(t)} 个采样点 ({t[-1]:.1f}s, {sr}Hz)")
    print()

    # 训练
    best_snr = 0
    for step in range(1, 5001):
        optimizer.zero_grad()
        pred = model(coords)
        loss = ((pred - values) ** 2).mean()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % 1000 == 0:
            with torch.no_grad():
                mse = loss.item()
                signal_power = values.var().item()
                snr = 10 * np.log10(signal_power / max(mse, 1e-10))
                best_snr = max(best_snr, snr)
                print(f"  Step {step:4d} | MSE: {mse:.6f} | SNR: {snr:.1f} dB")

    # 重建声音
    with torch.no_grad():
        pred_signal = model(coords).cpu().numpy().flatten()
        pred_signal = pred_signal * 2 - 1  # 反归一化到 [-1, 1]

    # 保存结果图
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))

    # 原始波形
    axes[0].plot(t[:1000], signal[:1000])
    axes[0].set_title('Original Audio (C-E-G Chord)')
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Amplitude')

    # 重建波形
    axes[1].plot(t[:1000], pred_signal[:1000])
    axes[1].set_title(f'WaveEncoder Reconstructed (SNR: {best_snr:.1f} dB)')
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('Amplitude')

    # 频谱对比
    n = len(signal)
    freq_orig = np.abs(np.fft.rfft(signal))[:n//2]
    freq_pred = np.abs(np.fft.rfft(pred_signal))[:n//2]
    freq_axis = np.fft.rfftfreq(n, 1/sr)[:n//2]
    axes[2].plot(freq_axis[:2000], freq_orig[:2000], label='Original', alpha=0.8)
    axes[2].plot(freq_axis[:2000], freq_pred[:2000], label='Reconstructed', alpha=0.8, linestyle='--')
    axes[2].set_title('Frequency Spectrum Comparison')
    axes[2].set_xlabel('Frequency (Hz)')
    axes[2].set_ylabel('Magnitude')
    axes[2].legend()

    plt.tight_layout()
    save_path = os.path.join(os.path.dirname(__file__), 'result_audio.png')
    plt.savefig(save_path, dpi=150)
    plt.close()

    # 保存重建的音频文件
    wav_path = os.path.join(os.path.dirname(__file__), 'result_audio.wav')
    wavfile.write(wav_path, sr, (pred_signal * 32767).astype(np.int16))

    print(f"\n图表已保存: {save_path}")
    print(f"音频已保存: {wav_path}")
    print(f"最终 SNR: {best_snr:.1f} dB")

    return model, best_snr


# ============================================================
# 实验三：同一个网络参数量对比
# ============================================================

def test_parameter_efficiency():
    """对比统一编码 vs 分离编码的参数效率"""
    print("\n" + "=" * 60)
    print("实验三：参数效率对比")
    print("=" * 60)

    # 方案A：统一编码器（可处理任意模态）
    unified_2d = WaveEncoder(coord_dim=2, fourier_features=256, hidden=256, out_dim=3)
    unified_1d = WaveEncoder(coord_dim=1, fourier_features=256, hidden=256, out_dim=1)

    # 参数量
    params_2d = sum(p.numel() for p in unified_2d.parameters())
    params_1d = sum(p.numel() for p in unified_1d.parameters())

    print(f"\n图片编码器 (2D→3): {params_2d:,} 参数")
    print(f"声音编码器 (1D→1): {params_1d:,} 参数")
    print(f"统一编码器总计:     {params_2d + params_1d:,} 参数")

    # 对比：如果用标准 Transformer
    # ViT-tiny 图片: ~5.7M, 音频 Transformer: ~5.7M
    transformer_total = 11_400_000
    wave_total = params_2d + params_1d

    print(f"\n标准 Transformer 方案: ~{transformer_total:,} 参数")
    print(f"WaveEncoder 方案:      ~{wave_total:,} 参数")
    print(f"参数节省:              ~{transformer_total / wave_total:.0f}x")

    return params_2d, params_1d


# ============================================================
# 主程序
# ============================================================

if __name__ == '__main__':
    print("=" * 60)
    print("信涌编码器 WaveEncoder v1.0")
    print("同一个 Fourier 坐标网络编码图片和声音")
    print("=" * 60)

    # 实验一：编码图片
    img_model, img_psnr = test_image_encoding()

    # 实验二：编码声音
    aud_model, aud_snr = test_audio_encoding()

    # 实验三：参数效率
    test_parameter_efficiency()

    # 总结
    print("\n" + "=" * 60)
    print("实验总结")
    print("=" * 60)
    print(f"图片重建 PSNR:  {img_psnr:.1f} dB  (目标 > 30 dB)")
    print(f"声音重建 SNR:   {aud_snr:.1f} dB  (目标 > 20 dB)")
    print(f"同一个 WaveEncoder 类，不同坐标维度")
    print(f"图片: p=(x,y) → RGB")
    print(f"声音: p=(t,) → 振幅")
    print(f"波的统一编码: Fourier 基函数 sin/cos(2πB·p)")
