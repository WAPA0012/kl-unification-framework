"""
信涌概念编码器 v2.0 - ConceptWaveEncoder
图片 → 概念 → 发音 + 声音

链路：鼓的图片 → "鼓"这个概念 → 能说出"鼓" → 能联想到鼓声
关键：所有模态共享同一个概念嵌入空间
"""

import torch
import torch.nn as nn
import numpy as np
import scipy.io.wavfile as wavfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os


# ============================================================
# 模型
# ============================================================

class FourierFeatures(nn.Module):
    def __init__(self, coord_dim, num_features=128, scales=None):
        super().__init__()
        if scales is None:
            scales = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
        per_scale = num_features // len(scales)
        B_list = [torch.randn(per_scale, coord_dim) * s for s in scales]
        self.register_buffer('B', torch.cat(B_list, dim=0))
        self.num_features = self.B.shape[0]

    def forward(self, p):
        proj = 2 * torch.pi * p @ self.B.T
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class ConceptWaveEncoder(nn.Module):
    """坐标 + 概念嵌入 → 信号值"""
    def __init__(self, coord_dim, concept_dim=64, fourier_features=128,
                 hidden=256, out_dim=3, scales=None):
        super().__init__()
        self.fourier = FourierFeatures(coord_dim, fourier_features, scales=scales)
        fourier_dim = self.fourier.num_features * 2

        layers = []
        in_dim = fourier_dim + concept_dim
        for _ in range(4):
            layers.extend([nn.Linear(in_dim, hidden), nn.SiLU()])
            in_dim = hidden
        layers.append(nn.Linear(hidden, out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, coords, concept_embed):
        fourier = self.fourier(coords)
        x = torch.cat([fourier, concept_embed], dim=-1)
        return self.mlp(x)


class ConceptSpace(nn.Module):
    """N 个概念的可学习嵌入"""
    def __init__(self, num_concepts, concept_dim=64):
        super().__init__()
        self.embeddings = nn.Parameter(torch.randn(num_concepts, concept_dim) * 0.1)

    def forward(self, concept_id):
        return self.embeddings[concept_id]


# ============================================================
# 数据生成：5个概念 × 3种模态
# ============================================================

CONCEPTS = {
    0: {'name': '鼓', 'en': 'drum',    'color': (0.85, 0.15, 0.1),  'pron_freq': 150, 'sound_freq': 80},
    1: {'name': '铃', 'en': 'bell',    'color': (0.9, 0.82, 0.1),   'pron_freq': 300, 'sound_freq': 800},
    2: {'name': '鸟', 'en': 'bird',    'color': (0.1, 0.55, 0.92),  'pron_freq': 420, 'sound_freq': 2200},
    3: {'name': '笛', 'en': 'flute',   'color': (0.18, 0.78, 0.28), 'pron_freq': 260, 'sound_freq': 620},
    4: {'name': '雷', 'en': 'thunder', 'color': (0.55, 0.12, 0.58), 'pron_freq': 110, 'sound_freq': 45},
}


def generate_image(cid, size=32):
    """为每个概念生成一个几何图形"""
    img = np.zeros((size, size, 3), dtype=np.float32)
    cx, cy = size // 2, size // 2
    c = np.array(CONCEPTS[cid]['color'])

    for i in range(size):
        for j in range(size):
            if cid == 0:  # 鼓：实心圆
                r = np.sqrt((i - cx)**2 + (j - cy)**2)
                if r < size * 0.4:
                    img[i, j] = c * (1 - r / (size * 0.4) * 0.3)
            elif cid == 1:  # 铃：菱形
                d = abs(i - cx) + abs(j - cy)
                if d < size * 0.38:
                    img[i, j] = c * (1 - d / (size * 0.38) * 0.3)
            elif cid == 2:  # 鸟：向上三角
                if i > cy - size * 0.4 and abs(j - cx) < (i - cy + size * 0.4) * 0.7:
                    img[i, j] = c * (0.6 + 0.4 * i / size)
            elif cid == 3:  # 笛：横条
                if abs(i - cx) < size * 0.1 and abs(j - cy) < size * 0.45:
                    img[i, j] = c
            elif cid == 4:  # 雷：锯齿
                if abs(j - (cx + 8 * np.sin(i * 0.6))) < 2.5 and 4 < i < size - 4:
                    img[i, j] = c
    return np.clip(img, 0, 1)


def generate_pronunciation(cid, duration=0.4, sr=8000):
    """合成发音波形（模拟说这个字的声音）"""
    t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    f = CONCEPTS[cid]['pron_freq']
    envelope = np.exp(-t * 5) * np.minimum(t * 80, 1.0)
    signal = (0.6 * np.sin(2 * np.pi * f * t) +
              0.25 * np.sin(2 * np.pi * f * 2.5 * t) +
              0.15 * np.sin(2 * np.pi * f * 4.2 * t))
    signal = signal * envelope
    signal /= np.max(np.abs(signal)) + 1e-8
    return t, signal, sr


def generate_sound(cid, duration=0.4, sr=8000):
    """合成物体声音"""
    t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    f = CONCEPTS[cid]['sound_freq']

    if cid == 0:  # 鼓：低频衰减
        sweep = f * np.exp(-t * 8)
        phase = 2 * np.pi * np.cumsum(sweep) / sr
        signal = np.sin(phase) * np.exp(-t * 5)
    elif cid == 1:  # 铃：泛音衰减
        signal = (0.5 * np.sin(2 * np.pi * f * t) +
                  0.3 * np.sin(2 * np.pi * f * 2.2 * t) +
                  0.2 * np.sin(2 * np.pi * f * 3.1 * t)) * np.exp(-t * 4)
    elif cid == 2:  # 鸟：啾啾（频率扫描）
        chirp = np.linspace(f * 0.7, f * 1.3, len(t))
        phase = 2 * np.pi * np.cumsum(chirp) / sr
        signal = np.sin(phase) * (1 + 0.5 * np.sin(2 * np.pi * 10 * t)) * 0.6
    elif cid == 3:  # 笛：纯音+颤音
        vibrato = f + 6 * np.sin(2 * np.pi * 5 * t)
        phase = 2 * np.pi * np.cumsum(vibrato) / sr
        signal = np.sin(phase) * 0.8
    elif cid == 4:  # 雷：噪声脉冲
        rng = np.random.RandomState(42)
        signal = rng.randn(len(t)) * np.exp(-t * 4) * 0.5
        signal = signal.astype(np.float32)

    signal /= np.max(np.abs(signal)) + 1e-8
    return t, signal, sr


# ============================================================
# 主实验
# ============================================================

def run():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_concepts = len(CONCEPTS)
    concept_dim = 64
    img_size = 32

    print("=" * 60)
    print("信涌概念编码器 v2.0")
    print("图片 → 概念 → 发音 + 声音")
    print("=" * 60)
    print(f"设备: {device}")
    print(f"概念数: {num_concepts}")
    print()

    # --- 模型 ---
    concept_space = ConceptSpace(num_concepts, concept_dim).to(device)
    img_scales = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    aud_scales = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0]

    img_enc = ConceptWaveEncoder(2, concept_dim, 128, 256, 3, scales=img_scales).to(device)
    pron_enc = ConceptWaveEncoder(1, concept_dim, 256, 256, 1, scales=aud_scales).to(device)
    snd_enc = ConceptWaveEncoder(1, concept_dim, 256, 256, 1, scales=aud_scales).to(device)

    all_params = list(concept_space.parameters()) + list(img_enc.parameters()) + \
                 list(pron_enc.parameters()) + list(snd_enc.parameters())
    print(f"总参数量: {sum(p.numel() for p in all_params):,}")

    # --- 数据 ---
    img_data, pron_data, snd_data = {}, {}, {}
    for cid in range(num_concepts):
        # 图片
        img = generate_image(cid, img_size)
        coords_i = np.array([[j / (img_size - 1), i / (img_size - 1)]
                             for i in range(img_size) for j in range(img_size)])
        img_data[cid] = {
            'coords': torch.tensor(coords_i, dtype=torch.float32).to(device),
            'colors': torch.tensor(img.reshape(-1, 3), dtype=torch.float32).to(device),
            'img': img,
        }
        # 发音
        t_p, sig_p, sr_p = generate_pronunciation(cid)
        pron_data[cid] = {
            'coords': torch.tensor(t_p / t_p[-1], dtype=torch.float32).unsqueeze(1).to(device),
            'values': torch.tensor((sig_p + 1) / 2, dtype=torch.float32).unsqueeze(1).to(device),
            't': t_p, 'signal': sig_p, 'sr': sr_p,
        }
        # 声音
        t_s, sig_s, sr_s = generate_sound(cid)
        snd_data[cid] = {
            'coords': torch.tensor(t_s / t_s[-1], dtype=torch.float32).unsqueeze(1).to(device),
            'values': torch.tensor((sig_s + 1) / 2, dtype=torch.float32).unsqueeze(1).to(device),
            't': t_s, 'signal': sig_s, 'sr': sr_s,
        }

    # --- 训练 ---
    optimizer = torch.optim.Adam(all_params, lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3000)

    print("\n训练中...")
    for step in range(1, 3001):
        loss = torch.tensor(0.0, device=device)
        for cid in range(num_concepts):
            ce = concept_space(cid).unsqueeze(0)

            # 图片
            n = img_data[cid]['coords'].shape[0]
            pred = img_enc(img_data[cid]['coords'], ce.expand(n, -1))
            loss = loss + ((pred - img_data[cid]['colors']) ** 2).mean()

            # 发音
            n = pron_data[cid]['coords'].shape[0]
            pred = pron_enc(pron_data[cid]['coords'], ce.expand(n, -1))
            loss = loss + ((pred - pron_data[cid]['values']) ** 2).mean()

            # 声音
            n = snd_data[cid]['coords'].shape[0]
            pred = snd_enc(snd_data[cid]['coords'], ce.expand(n, -1))
            loss = loss + ((pred - snd_data[cid]['values']) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % 500 == 0:
            print(f"  Step {step:4d} | Loss: {loss.item():.6f}")

    print("训练完成。\n")

    # ============================================================
    # 跨模态测试 1：图片 → 概念识别 → 发音
    # ============================================================
    print("=" * 60)
    print("跨模态测试：图片 → 概念 → 发音")
    print("=" * 60)

    save_dir = os.path.dirname(os.path.abspath(__file__))

    with torch.no_grad():
        fig, axes = plt.subplots(num_concepts, 5, figsize=(20, 4 * num_concepts))

        pron_snrs = []
        for cid in range(num_concepts):
            name = CONCEPTS[cid]['name']
            ce = concept_space(cid).unsqueeze(0)

            # --- 识别：遍历所有概念，找重建损失最低的 ---
            best_match = 0
            best_loss = float('inf')
            for try_id in range(num_concepts):
                ce_try = concept_space(try_id).unsqueeze(0)
                n = img_data[cid]['coords'].shape[0]
                pred = img_enc(img_data[cid]['coords'], ce_try.expand(n, -1))
                l = ((pred - img_data[cid]['colors']) ** 2).mean().item()
                if l < best_loss:
                    best_loss = l
                    best_match = try_id

            matched_name = CONCEPTS[best_match]['name']
            matched_ce = concept_space(best_match).unsqueeze(0)

            # 用匹配到的概念生成发音
            n = pron_data[cid]['coords'].shape[0]
            cross_pron = pron_enc(pron_data[cid]['coords'], matched_ce.expand(n, -1))
            cross_pron = cross_pron.cpu().numpy().flatten() * 2 - 1

            orig_pron = pron_data[cid]['signal']
            mse = np.mean((orig_pron - cross_pron) ** 2)
            snr = 10 * np.log10(np.var(orig_pron) / max(mse, 1e-10))
            pron_snrs.append(snr)

            # 用匹配到的概念生成声音
            n = snd_data[cid]['coords'].shape[0]
            cross_snd = snd_enc(snd_data[cid]['coords'], matched_ce.expand(n, -1))
            cross_snd = cross_snd.cpu().numpy().flatten() * 2 - 1

            # 重建图片（用匹配的概念）
            n = img_data[cid]['coords'].shape[0]
            rec_img = img_enc(img_data[cid]['coords'], matched_ce.expand(n, -1))
            rec_img = np.clip(rec_img.cpu().numpy().reshape(img_size, img_size, 3), 0, 1)

            correct = "✓" if best_match == cid else "✗"
            print(f"  {name} → 识别为 [{matched_name}] {correct} | 发音 SNR: {snr:.1f} dB")

            # 可视化
            axes[cid, 0].imshow(img_data[cid]['img'])
            axes[cid, 0].set_title(f'{name}\n原图')
            axes[cid, 0].axis('off')

            axes[cid, 1].imshow(rec_img)
            axes[cid, 1].set_title(f'识别→{matched_name}\n重建图')
            axes[cid, 1].axis('off')

            axes[cid, 2].plot(pron_data[cid]['t'], orig_pron)
            axes[cid, 2].set_title('原始发音')
            axes[cid, 2].set_ylim(-1.2, 1.2)

            axes[cid, 3].plot(pron_data[cid]['t'], cross_pron)
            axes[cid, 3].set_title(f'跨模态发音\nSNR: {snr:.1f} dB')
            axes[cid, 3].set_ylim(-1.2, 1.2)

            axes[cid, 4].plot(snd_data[cid]['t'], cross_snd)
            axes[cid, 4].set_title('联想到声音')
            axes[cid, 4].set_ylim(-1.2, 1.2)

            # 保存跨模态生成的音频
            wav_path = os.path.join(save_dir, f'cross_{CONCEPTS[cid]["en"]}_pron.wav')
            wavfile.write(wav_path, pron_data[cid]['sr'],
                          (cross_pron * 32767).astype(np.int16))
            wav_path2 = os.path.join(save_dir, f'cross_{CONCEPTS[cid]["en"]}_sound.wav')
            wavfile.write(wav_path2, snd_data[cid]['sr'],
                          (cross_snd * 32767).astype(np.int16))

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'result_crossmodal.png'), dpi=150)
        plt.close()

    # ============================================================
    # 跨模态测试 2：加噪图片 → 识别
    # ============================================================
    print("\n" + "=" * 60)
    print("鲁棒性测试：加噪图片 → 概念识别")
    print("=" * 60)

    with torch.no_grad():
        noise_levels = [0.0, 0.05, 0.1, 0.2]
        for noise_std in noise_levels:
            correct = 0
            for cid in range(num_concepts):
                # 给图片加噪声
                noisy_colors = img_data[cid]['colors'] + torch.randn_like(img_data[cid]['colors']) * noise_std
                noisy_colors = noisy_colors.clamp(0, 1)

                best_match = 0
                best_loss = float('inf')
                for try_id in range(num_concepts):
                    ce_try = concept_space(try_id).unsqueeze(0)
                    n = img_data[cid]['coords'].shape[0]
                    pred = img_enc(img_data[cid]['coords'], ce_try.expand(n, -1))
                    l = ((pred - noisy_colors) ** 2).mean().item()
                    if l < best_loss:
                        best_loss = l
                        best_match = try_id

                if best_match == cid:
                    correct += 1

            print(f"  噪声 σ={noise_std:.2f} | 识别准确率: {correct}/{num_concepts} = {correct/num_concepts*100:.0f}%")

    # ============================================================
    # 概念空间可视化
    # ============================================================
    with torch.no_grad():
        emb = concept_space.embeddings.detach().cpu().numpy()
        # 用嵌入的前两个维度 + 距离矩阵
        fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # 距离矩阵
        dist = np.zeros((num_concepts, num_concepts))
        for i in range(num_concepts):
            for j in range(num_concepts):
                dist[i, j] = np.linalg.norm(emb[i] - emb[j])
        im = ax1.imshow(dist, cmap='YlOrRd')
        ax1.set_xticks(range(num_concepts))
        ax1.set_yticks(range(num_concepts))
        ax1.set_xticklabels([CONCEPTS[i]['name'] for i in range(num_concepts)])
        ax1.set_yticklabels([CONCEPTS[i]['name'] for i in range(num_concepts)])
        ax1.set_title('概念间距离矩阵')
        for i in range(num_concepts):
            for j in range(num_concepts):
                ax1.text(j, i, f'{dist[i,j]:.2f}', ha='center', va='center', fontsize=9)
        plt.colorbar(im, ax=ax1)

        # 散点图（前两个主成分）
        # 简单 PCA：用 SVD
        emb_centered = emb - emb.mean(0)
        U, S, Vt = np.linalg.svd(emb_centered, full_matrices=False)
        emb_2d = U[:, :2] * S[:2]
        for cid in range(num_concepts):
            c = CONCEPTS[cid]['color']
            ax2.scatter(emb_2d[cid, 0], emb_2d[cid, 1], s=250, c=[c],
                       edgecolors='black', linewidth=1.5, zorder=5)
            ax2.annotate(CONCEPTS[cid]['name'], (emb_2d[cid, 0], emb_2d[cid, 1]),
                        fontsize=13, ha='center', va='bottom',
                        xytext=(0, 12), textcoords='offset points')
        ax2.set_title('概念嵌入空间')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlabel('PC1')
        ax2.set_ylabel('PC2')

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'result_concept_space.png'), dpi=150)
        plt.close()

    # ============================================================
    # 总结
    # ============================================================
    print("\n" + "=" * 60)
    print("实验总结")
    print("=" * 60)
    print(f"概念数: {num_concepts}")
    print(f"模态: 图片 + 发音 + 声音")
    print(f"跨模态发音平均 SNR: {np.mean(pron_snrs):.1f} dB")
    print(f"链路: 图片 → 概念识别 → 发音(说出名字) + 声音(联想到声音)")
    print(f"所有模态共享 {concept_dim} 维概念嵌入")
    print(f"\n生成文件:")
    print(f"  result_crossmodal.png   - 跨模态结果图")
    print(f"  result_concept_space.png - 概念空间图")
    for cid in range(num_concepts):
        en = CONCEPTS[cid]['en']
        print(f"  cross_{en}_pron.wav  - 跨模态生成发音")
        print(f"  cross_{en}_sound.wav - 跨模态联想声音")


if __name__ == '__main__':
    run()
