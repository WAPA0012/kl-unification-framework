"""
信涌概念编码器 v3.0 - 真实数据版
CIFAR-10 真实图片 → 概念 → 发音 + 声音

5个概念：猫、狗、鸟、汽车、船
每个概念 20 张真实 32x32 图片
图片 → 概念识别 → 发音 + 联想声音
"""

import torch
import torch.nn as nn
import numpy as np
import pickle
import os
import scipy.io.wavfile as wavfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ============================================================
# 模型（同 v2.0）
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
    def __init__(self, num_concepts, concept_dim=64):
        super().__init__()
        self.embeddings = nn.Parameter(torch.randn(num_concepts, concept_dim) * 0.1)
    def forward(self, concept_id):
        return self.embeddings[concept_id]


# ============================================================
# CIFAR-10 数据加载
# ============================================================

CIFAR_CLASSES = {
    1: 'car', 3: 'cat', 5: 'dog', 8: 'ship', 9: 'truck'
}

# 概念元信息（发音频率和联想声音频率）
CONCEPT_META = {
    'car':   {'cn': 'che',  'pron_freq': 200, 'sound_freq': 120},
    'cat':   {'cn': 'mao',  'pron_freq': 280, 'sound_freq': 700},
    'dog':   {'cn': 'gou',  'pron_freq': 220, 'sound_freq': 500},
    'ship':  {'cn': 'chuan','pron_freq': 350, 'sound_freq': 90},
    'truck': {'cn': 'ka',   'pron_freq': 180, 'sound_freq': 60},
}


def load_cifar_images(data_dir, num_per_class=20, img_size=32):
    """加载 CIFAR-10 真实图片，每个概念取 num_per_class 张"""
    result = {}
    for cifar_label, concept_name in CIFAR_CLASSES.items():
        images = []
        for batch_file in ['data_batch_1', 'data_batch_2', 'data_batch_3',
                           'data_batch_4', 'data_batch_5']:
            path = os.path.join(data_dir, 'cifar-10-batches-py', batch_file)
            with open(path, 'rb') as f:
                batch = pickle.load(f, encoding='bytes')
            for i, label in enumerate(batch[b'labels']):
                if label == cifar_label and len(images) < num_per_class:
                    img = batch[b'data'][i].reshape(3, 32, 32).transpose(1, 2, 0).astype(np.float32) / 255.0
                    images.append(img)
            if len(images) >= num_per_class:
                break
        result[concept_name] = images
        print(f"  {concept_name}: {len(images)} images loaded")
    return result


# ============================================================
# 声音合成
# ============================================================

def make_pronunciation(concept_name, duration=0.3, sr=8000):
    t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    f = CONCEPT_META[concept_name]['pron_freq']
    envelope = np.exp(-t * 6) * np.minimum(t * 100, 1.0)
    signal = (0.6 * np.sin(2 * np.pi * f * t) +
              0.25 * np.sin(2 * np.pi * f * 2.3 * t) +
              0.15 * np.sin(2 * np.pi * f * 4.1 * t)) * envelope
    signal /= np.max(np.abs(signal)) + 1e-8
    return t, signal, sr


def make_sound(concept_name, duration=0.3, sr=8000):
    t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    f = CONCEPT_META[concept_name]['sound_freq']
    if concept_name == 'car':
        sweep = np.linspace(f, f * 1.5, len(t))
        phase = 2 * np.pi * np.cumsum(sweep) / sr
        signal = np.sin(phase) * np.exp(-t * 3) * 0.8
    elif concept_name == 'cat':
        chirp = np.linspace(f * 0.8, f * 1.2, len(t))
        phase = 2 * np.pi * np.cumsum(chirp) / sr
        signal = np.sin(phase) * (1 + 0.4 * np.sin(2 * np.pi * 8 * t)) * np.exp(-t * 5)
    elif concept_name == 'dog':
        signal = (0.5 * np.sin(2 * np.pi * f * t) +
                  0.3 * np.sin(2 * np.pi * f * 1.5 * t) +
                  0.2 * np.sin(2 * np.pi * f * 2.8 * t)) * np.exp(-t * 6)
    elif concept_name == 'ship':
        signal = np.sin(2 * np.pi * f * t) * (1 + 0.3 * np.sin(2 * np.pi * 2 * t)) * np.exp(-t * 3)
    elif concept_name == 'truck':
        rng = np.random.RandomState(42)
        signal = (0.4 * np.sin(2 * np.pi * f * t) +
                  0.3 * rng.randn(len(t)).astype(np.float32) +
                  0.3 * np.sin(2 * np.pi * f * 0.5 * t)) * np.exp(-t * 3)
    else:
        signal = np.sin(2 * np.pi * f * t)
    signal /= np.max(np.abs(signal)) + 1e-8
    return t, signal, sr


# ============================================================
# 主实验
# ============================================================

def run():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(save_dir, 'cifar10')
    img_size = 32
    num_per_class = 20
    concept_dim = 64

    concept_names = list(CIFAR_CLASSES.values())
    num_concepts = len(concept_names)

    print("=" * 60)
    print("信涌概念编码器 v3.0 - CIFAR-10 真实数据")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Concepts: {concept_names}")
    print(f"Images per concept: {num_per_class}")
    print()

    # --- 加载数据 ---
    print("Loading CIFAR-10...")
    all_images = load_cifar_images(data_dir, num_per_class, img_size)

    # --- 准备坐标 ---
    coords_2d = np.array([[j / (img_size - 1), i / (img_size - 1)]
                          for i in range(img_size) for j in range(img_size)])
    coords_2d = torch.tensor(coords_2d, dtype=torch.float32)

    # --- 模型 ---
    concept_space = ConceptSpace(num_concepts, concept_dim).to(device)
    img_scales = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    aud_scales = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0]

    img_enc = ConceptWaveEncoder(2, concept_dim, 128, 256, 3, scales=img_scales).to(device)
    pron_enc = ConceptWaveEncoder(1, concept_dim, 256, 256, 1, scales=aud_scales).to(device)
    snd_enc = ConceptWaveEncoder(1, concept_dim, 256, 256, 1, scales=aud_scales).to(device)

    all_params = (list(concept_space.parameters()) + list(img_enc.parameters()) +
                  list(pron_enc.parameters()) + list(snd_enc.parameters()))
    print(f"Total params: {sum(p.numel() for p in all_params):,}")
    print()

    # --- 准备音频数据 ---
    audio_data = {}
    for cid, cname in enumerate(concept_names):
        t_p, sig_p, sr_p = make_pronunciation(cname)
        t_s, sig_s, sr_s = make_sound(cname)
        audio_data[cname] = {
            'pron': {
                'coords': torch.tensor(t_p / t_p[-1], dtype=torch.float32).unsqueeze(1).to(device),
                'values': torch.tensor((sig_p + 1) / 2, dtype=torch.float32).unsqueeze(1).to(device),
                'signal': sig_p, 't': t_p, 'sr': sr_p,
            },
            'sound': {
                'coords': torch.tensor(t_s / t_s[-1], dtype=torch.float32).unsqueeze(1).to(device),
                'values': torch.tensor((sig_s + 1) / 2, dtype=torch.float32).unsqueeze(1).to(device),
                'signal': sig_s, 't': t_s, 'sr': sr_s,
            }
        }

    # --- 训练 ---
    optimizer = torch.optim.Adam(all_params, lr=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2000)

    print("Training...")
    for step in range(1, 2001):
        loss = torch.tensor(0.0, device=device)

        for cid, cname in enumerate(concept_names):
            ce = concept_space(cid).unsqueeze(0)

            # 图片：随机取 5 张训练（加速）
            idxs = np.random.choice(len(all_images[cname]), 5, replace=False)
            for idx in idxs:
                img_t = torch.tensor(all_images[cname][idx].reshape(-1, 3),
                                     dtype=torch.float32).to(device)
                n = coords_2d.shape[0]
                pred = img_enc(coords_2d.to(device), ce.expand(n, -1))
                loss = loss + ((pred - img_t) ** 2).mean()

            # 发音
            n = audio_data[cname]['pron']['coords'].shape[0]
            pred = pron_enc(audio_data[cname]['pron']['coords'], ce.expand(n, -1))
            loss = loss + ((pred - audio_data[cname]['pron']['values']) ** 2).mean()

            # 声音
            n = audio_data[cname]['sound']['coords'].shape[0]
            pred = snd_enc(audio_data[cname]['sound']['coords'], ce.expand(n, -1))
            loss = loss + ((pred - audio_data[cname]['sound']['values']) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % 400 == 0:
            print(f"  Step {step:4d} | Loss: {loss.item():.6f}")

    print("Training done.\n")

    # ============================================================
    # 测试 1：跨模态 - 图片识别
    # ============================================================
    print("=" * 60)
    print("Test 1: Image -> Concept Recognition")
    print("=" * 60)

    with torch.no_grad():
        correct = 0
        total = 0
        per_class_correct = {}

        for cid, cname in enumerate(concept_names):
            cls_correct = 0
            # 测试所有图片
            for img_idx in range(len(all_images[cname])):
                img_t = torch.tensor(all_images[cname][img_idx].reshape(-1, 3),
                                     dtype=torch.float32).to(device)

                best_match = 0
                best_loss = float('inf')
                for try_id in range(num_concepts):
                    ce_try = concept_space(try_id).unsqueeze(0)
                    n = coords_2d.shape[0]
                    pred = img_enc(coords_2d.to(device), ce_try.expand(n, -1))
                    l = ((pred - img_t) ** 2).mean().item()
                    if l < best_loss:
                        best_loss = l
                        best_match = try_id

                total += 1
                if best_match == cid:
                    correct += 1
                    cls_correct += 1

            per_class_correct[cname] = cls_correct

        for cid, cname in enumerate(concept_names):
            cc = per_class_correct[cname]
            print(f"  {cname:>6s}: {cc}/{num_per_class} = {cc/num_per_class*100:.0f}%")
        print(f"  Overall: {correct}/{total} = {correct/total*100:.1f}%")

    # ============================================================
    # 测试 2：跨模态生成 - 图片 → 发音 + 声音
    # ============================================================
    print("\n" + "=" * 60)
    print("Test 2: Image -> Concept -> Pronunciation + Sound")
    print("=" * 60)

    with torch.no_grad():
        fig, axes = plt.subplots(num_concepts, 5, figsize=(20, 4 * num_concepts))

        for cid, cname in enumerate(concept_names):
            ce = concept_space(cid).unsqueeze(0)
            # 取第一张图做展示
            img_orig = all_images[cname][0]
            img_t = torch.tensor(img_orig.reshape(-1, 3), dtype=torch.float32).to(device)

            # 重建图片
            n = coords_2d.shape[0]
            rec_img = img_enc(coords_2d.to(device), ce.expand(n, -1))
            rec_img = np.clip(rec_img.cpu().numpy().reshape(img_size, img_size, 3), 0, 1)

            # 图片 PSNR
            mse_img = np.mean((img_orig - rec_img) ** 2)
            psnr_img = 10 * np.log10(1.0 / max(mse_img, 1e-10))

            # 生成发音
            n = audio_data[cname]['pron']['coords'].shape[0]
            cross_pron = pron_enc(audio_data[cname]['pron']['coords'], ce.expand(n, -1))
            cross_pron = cross_pron.cpu().numpy().flatten() * 2 - 1
            orig_pron = audio_data[cname]['pron']['signal']
            mse_pron = np.mean((orig_pron - cross_pron) ** 2)
            snr_pron = 10 * np.log10(np.var(orig_pron) / max(mse_pron, 1e-10))

            # 生成声音
            n = audio_data[cname]['sound']['coords'].shape[0]
            cross_snd = snd_enc(audio_data[cname]['sound']['coords'], ce.expand(n, -1))
            cross_snd = cross_snd.cpu().numpy().flatten() * 2 - 1

            print(f"  {cname:>6s}: img PSNR={psnr_img:.1f}dB, pron SNR={snr_pron:.1f}dB")

            # 可视化
            axes[cid, 0].imshow(img_orig)
            axes[cid, 0].set_title(f'{cname}\nCIFAR-10 Original')
            axes[cid, 0].axis('off')

            axes[cid, 1].imshow(rec_img)
            axes[cid, 1].set_title(f'Reconstructed\nPSNR: {psnr_img:.1f}dB')
            axes[cid, 1].axis('off')

            t_p = audio_data[cname]['pron']['t']
            axes[cid, 2].plot(t_p, orig_pron)
            axes[cid, 2].set_title(f'Pronunciation\n(original)')
            axes[cid, 2].set_ylim(-1.2, 1.2)

            axes[cid, 3].plot(t_p, cross_pron)
            axes[cid, 3].set_title(f'Generated Pron.\nSNR: {snr_pron:.1f}dB')
            axes[cid, 3].set_ylim(-1.2, 1.2)

            t_s = audio_data[cname]['sound']['t']
            axes[cid, 4].plot(t_s, cross_snd)
            axes[cid, 4].set_title(f'Associated Sound\n({cname} sound)')
            axes[cid, 4].set_ylim(-1.2, 1.2)

            # 保存音频
            sr_p = audio_data[cname]['pron']['sr']
            sr_s = audio_data[cname]['sound']['sr']
            wavfile.write(os.path.join(save_dir, f'real_{cname}_pron.wav'),
                          sr_p, (cross_pron * 32767).astype(np.int16))
            wavfile.write(os.path.join(save_dir, f'real_{cname}_sound.wav'),
                          sr_s, (cross_snd * 32767).astype(np.int16))

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'result_real_crossmodal.png'), dpi=150)
        plt.close()

    # ============================================================
    # 测试 3：概念空间可视化
    # ============================================================
    with torch.no_grad():
        emb = concept_space.embeddings.detach().cpu().numpy()
        fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # 距离矩阵
        dist = np.zeros((num_concepts, num_concepts))
        for i in range(num_concepts):
            for j in range(num_concepts):
                dist[i, j] = np.linalg.norm(emb[i] - emb[j])
        im = ax1.imshow(dist, cmap='YlOrRd')
        ax1.set_xticks(range(num_concepts))
        ax1.set_yticks(range(num_concepts))
        ax1.set_xticklabels(concept_names, fontsize=11)
        ax1.set_yticklabels(concept_names, fontsize=11)
        ax1.set_title('Concept Distance Matrix')
        for i in range(num_concepts):
            for j in range(num_concepts):
                ax1.text(j, i, f'{dist[i,j]:.2f}', ha='center', va='center', fontsize=9)
        plt.colorbar(im, ax=ax1)

        # PCA
        emb_c = emb - emb.mean(0)
        U, S, Vt = np.linalg.svd(emb_c, full_matrices=False)
        emb_2d = U[:, :2] * S[:2]
        colors_plot = ['red', 'orange', 'blue', 'cyan', 'green']
        for cid in range(num_concepts):
            ax2.scatter(emb_2d[cid, 0], emb_2d[cid, 1], s=300,
                       c=colors_plot[cid], edgecolors='black', linewidth=1.5, zorder=5)
            ax2.annotate(concept_names[cid], (emb_2d[cid, 0], emb_2d[cid, 1]),
                        fontsize=13, ha='center', va='bottom',
                        xytext=(0, 14), textcoords='offset points')
        ax2.set_title('Concept Embedding Space (PCA)')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'result_real_concept_space.png'), dpi=150)
        plt.close()

    # ============================================================
    # 总结
    # ============================================================
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Data: CIFAR-10 real images ({img_size}x{img_size})")
    print(f"Concepts: {num_concepts} ({', '.join(concept_names)})")
    print(f"Images per concept: {num_per_class}")
    print(f"Recognition accuracy: {correct}/{total} = {correct/total*100:.1f}%")
    print(f"Modality chain: Real Image -> Concept -> Pronunciation + Sound")
    print(f"\nOutput files:")
    print(f"  result_real_crossmodal.png")
    print(f"  result_real_concept_space.png")
    for cname in concept_names:
        print(f"  real_{cname}_pron.wav  - Generated pronunciation")
        print(f"  real_{cname}_sound.wav - Associated sound")


if __name__ == '__main__':
    run()
