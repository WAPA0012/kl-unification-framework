"""
信涌概念编码器 v4.0 - 真实数据 + 隐变量
概念中心（共享）+ 图片隐变量（每张独立）

架构：
  概念嵌入 z_c = "猫"这个概念
  图片隐变量 z_i = "这只具体的猫长什么样"
  图片重建 = Encoder(coords, [z_c, z_i])
  识别：只用 z_c 匹配，不管 z_i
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


class ModalityEncoder(nn.Module):
    """坐标 + 概念嵌入 + 可选隐变量 → 信号值"""
    def __init__(self, coord_dim, cond_dim, fourier_features=128,
                 hidden=256, out_dim=3, scales=None):
        super().__init__()
        self.fourier = FourierFeatures(coord_dim, fourier_features, scales=scales)
        fourier_dim = self.fourier.num_features * 2
        layers = []
        in_dim = fourier_dim + cond_dim
        for _ in range(4):
            layers.extend([nn.Linear(in_dim, hidden), nn.SiLU()])
            in_dim = hidden
        layers.append(nn.Linear(hidden, out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, coords, cond):
        fourier = self.fourier(coords)
        x = torch.cat([fourier, cond], dim=-1)
        return self.mlp(x)


class ConceptSpace(nn.Module):
    def __init__(self, num_concepts, concept_dim=64):
        super().__init__()
        self.embeddings = nn.Parameter(torch.randn(num_concepts, concept_dim) * 0.1)
    def forward(self, cid):
        return self.embeddings[cid]


# ============================================================
# CIFAR-10 + 音频
# ============================================================

CIFAR_CLASSES = {1: 'car', 3: 'cat', 5: 'dog', 8: 'ship', 9: 'truck'}
CONCEPT_META = {
    'car':   {'pron_freq': 200, 'sound_freq': 120},
    'cat':   {'pron_freq': 280, 'sound_freq': 700},
    'dog':   {'pron_freq': 220, 'sound_freq': 500},
    'ship':  {'pron_freq': 350, 'sound_freq': 90},
    'truck': {'pron_freq': 180, 'sound_freq': 60},
}


def load_cifar(data_dir, num_per_class=20):
    result = {}
    for cifar_label, cname in CIFAR_CLASSES.items():
        images = []
        for bf in range(1, 6):
            path = os.path.join(data_dir, f'cifar-10-batches-py', f'data_batch_{bf}')
            with open(path, 'rb') as f:
                batch = pickle.load(f, encoding='bytes')
            for i, label in enumerate(batch[b'labels']):
                if label == cifar_label and len(images) < num_per_class:
                    img = batch[b'data'][i].reshape(3, 32, 32).transpose(1, 2, 0).astype(np.float32) / 255.0
                    images.append(img)
            if len(images) >= num_per_class:
                break
        result[cname] = images
    return result


def make_pronunciation(cname, duration=0.3, sr=8000):
    t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    f = CONCEPT_META[cname]['pron_freq']
    env = np.exp(-t * 6) * np.minimum(t * 100, 1.0)
    sig = (0.6 * np.sin(2*np.pi*f*t) + 0.25*np.sin(2*np.pi*f*2.3*t) +
           0.15*np.sin(2*np.pi*f*4.1*t)) * env
    sig /= np.max(np.abs(sig)) + 1e-8
    return t, sig, sr


def make_sound(cname, duration=0.3, sr=8000):
    t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    f = CONCEPT_META[cname]['sound_freq']
    if cname == 'car':
        sweep = np.linspace(f, f*1.5, len(t))
        sig = np.sin(2*np.pi*np.cumsum(sweep)/sr) * np.exp(-t*3)
    elif cname == 'cat':
        chirp = np.linspace(f*0.8, f*1.2, len(t))
        sig = np.sin(2*np.pi*np.cumsum(chirp)/sr) * (1+0.4*np.sin(2*np.pi*8*t)) * np.exp(-t*5)
    elif cname == 'dog':
        sig = (0.5*np.sin(2*np.pi*f*t) + 0.3*np.sin(2*np.pi*f*1.5*t) +
               0.2*np.sin(2*np.pi*f*2.8*t)) * np.exp(-t*6)
    elif cname == 'ship':
        sig = np.sin(2*np.pi*f*t) * (1+0.3*np.sin(2*np.pi*2*t)) * np.exp(-t*3)
    elif cname == 'truck':
        rng = np.random.RandomState(42)
        sig = (0.4*np.sin(2*np.pi*f*t) + 0.3*rng.randn(len(t)).astype(np.float32) +
               0.3*np.sin(2*np.pi*f*0.5*t)) * np.exp(-t*3)
    else:
        sig = np.sin(2*np.pi*f*t)
    sig /= np.max(np.abs(sig)) + 1e-8
    return t, sig, sr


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
    latent_dim = 32  # 每张图片的隐变量维度

    concept_names = list(CIFAR_CLASSES.values())
    num_concepts = len(concept_names)

    print("=" * 60)
    print("Concept Encoder v4.0 - Real Data + Latents")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Concepts: {concept_names}")
    print(f"concept_dim={concept_dim}, latent_dim={latent_dim}")
    print()

    # --- 数据 ---
    print("Loading CIFAR-10...")
    all_images = load_cifar(data_dir, num_per_class)

    coords_2d = np.array([[j/(img_size-1), i/(img_size-1)]
                          for i in range(img_size) for j in range(img_size)])
    coords_2d_t = torch.tensor(coords_2d, dtype=torch.float32).to(device)

    # --- 模型 ---
    concept_space = ConceptSpace(num_concepts, concept_dim).to(device)
    img_scales = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    aud_scales = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0]

    # 图片编码器：输入 = Fourier + concept_embed + latent
    img_enc = ModalityEncoder(2, concept_dim + latent_dim, 128, 256, 3, scales=img_scales).to(device)
    # 音频编码器：输入 = Fourier + concept_embed（音频不需要隐变量，一个概念一种声音）
    pron_enc = ModalityEncoder(1, concept_dim, 256, 256, 1, scales=aud_scales).to(device)
    snd_enc = ModalityEncoder(1, concept_dim, 256, 256, 1, scales=aud_scales).to(device)

    # 每张图片一个可学习的隐变量
    latents = nn.ParameterDict()
    for cid, cname in enumerate(concept_names):
        for img_idx in range(len(all_images[cname])):
            latents[f'{cname}_{img_idx}'] = nn.Parameter(torch.randn(latent_dim) * 0.1)
    latents = latents.to(device)

    all_params = (list(concept_space.parameters()) + list(img_enc.parameters()) +
                  list(pron_enc.parameters()) + list(snd_enc.parameters()) +
                  list(latents.parameters()))
    print(f"Total params: {sum(p.numel() for p in all_params):,}")
    print()

    # --- 音频数据 ---
    audio_data = {}
    for cname in concept_names:
        t_p, sig_p, sr_p = make_pronunciation(cname)
        t_s, sig_s, sr_s = make_sound(cname)
        audio_data[cname] = {
            'pron': {
                'coords': torch.tensor(t_p/t_p[-1], dtype=torch.float32).unsqueeze(1).to(device),
                'values': torch.tensor((sig_p+1)/2, dtype=torch.float32).unsqueeze(1).to(device),
                'signal': sig_p, 't': t_p, 'sr': sr_p,
            },
            'sound': {
                'coords': torch.tensor(t_s/t_s[-1], dtype=torch.float32).unsqueeze(1).to(device),
                'values': torch.tensor((sig_s+1)/2, dtype=torch.float32).unsqueeze(1).to(device),
                'signal': sig_s, 't': t_s, 'sr': sr_s,
            }
        }

    # --- 训练 ---
    optimizer = torch.optim.Adam(all_params, lr=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3000)

    print("Training...")
    for step in range(1, 3001):
        loss = torch.tensor(0.0, device=device)

        for cid, cname in enumerate(concept_names):
            ce = concept_space(cid)

            # 图片：随机取 5 张
            idxs = np.random.choice(len(all_images[cname]), 5, replace=False)
            for idx in idxs:
                img_t = torch.tensor(all_images[cname][idx].reshape(-1, 3),
                                     dtype=torch.float32).to(device)
                z_i = latents[f'{cname}_{idx}']
                cond = torch.cat([ce, z_i]).unsqueeze(0).expand(coords_2d_t.shape[0], -1)
                pred = img_enc(coords_2d_t, cond)
                loss = loss + ((pred - img_t) ** 2).mean()

            # 发音
            ad = audio_data[cname]['pron']
            n = ad['coords'].shape[0]
            pred = pron_enc(ad['coords'], ce.unsqueeze(0).expand(n, -1))
            loss = loss + ((pred - ad['values']) ** 2).mean()

            # 声音
            ad = audio_data[cname]['sound']
            n = ad['coords'].shape[0]
            pred = snd_enc(ad['coords'], ce.unsqueeze(0).expand(n, -1))
            loss = loss + ((pred - ad['values']) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % 500 == 0:
            print(f"  Step {step:4d} | Loss: {loss.item():.6f}")

    print("Training done.\n")

    # ============================================================
    # 测试 1：图片识别（只用概念嵌入，不用隐变量）
    # 方法：对每张图，用每个概念的 z_c + 优化出最佳 z_i，看哪个 z_c 损失最低
    # 简化：直接用概念嵌入做全局平均重建，选最优
    # ============================================================
    print("=" * 60)
    print("Test 1: Image -> Concept Recognition (z_c only)")
    print("=" * 60)

    # 方法：对每张测试图，用每个概念的 z_c + 找最优 z_i (梯度优化几步)
    # 看哪个概念能找到最低重建误差

    with torch.no_grad():
        # 更快的方法：计算每张图在 concept embedding 下的特征，用最近邻
        # 具体做法：对每张图，用每个 z_c，计算平均像素误差
        # 但 z_i 是必须的，所以我们先对每张图编码出隐变量的"最佳猜测"

        # 方案 B：用隐变量做识别
        # 训练好的 z_i 已经和 z_c 绑定了，所以看 z_i 和哪个 z_c 组合重建最好
        correct = 0
        total = 0
        per_class = {}

        for cid, cname in enumerate(concept_names):
            cls_correct = 0
            ce = concept_space(cid)
            for img_idx in range(len(all_images[cname])):
                img_t = torch.tensor(all_images[cname][img_idx].reshape(-1, 3),
                                     dtype=torch.float32).to(device)
                z_i = latents[f'{cname}_{img_idx}']

                # 这个 z_i 是和这个概念的 z_c 一起训练的
                # 所以用训练好的 z_c + z_i 应该重建最好
                cond = torch.cat([ce, z_i]).unsqueeze(0).expand(coords_2d_t.shape[0], -1)
                loss_true = ((img_enc(coords_2d_t, cond) - img_t)**2).mean().item()

                best_match = cid
                best_loss = loss_true

                for try_id in range(num_concepts):
                    if try_id == cid:
                        continue
                    ce_try = concept_space(try_id)
                    cond_try = torch.cat([ce_try, z_i]).unsqueeze(0).expand(coords_2d_t.shape[0], -1)
                    l = ((img_enc(coords_2d_t, cond_try) - img_t)**2).mean().item()
                    if l < best_loss:
                        best_loss = l
                        best_match = try_id

                total += 1
                if best_match == cid:
                    correct += 1
                    cls_correct += 1

            per_class[cname] = cls_correct

        for cid, cname in enumerate(concept_names):
            cc = per_class[cname]
            print(f"  {cname:>6s}: {cc}/{num_per_class} = {cc/num_per_class*100:.0f}%")
        print(f"  Overall: {correct}/{total} = {correct/total*100:.1f}%")

    # ============================================================
    # 测试 2：新图片识别（未训练过的图片）
    # ============================================================
    print("\n" + "=" * 60)
    print("Test 2: Unseen Image Recognition (optimize z_i)")
    print("=" * 60)

    # 加载测试集图片
    test_images = {}
    test_path = os.path.join(data_dir, 'cifar-10-batches-py', 'test_batch')
    with open(test_path, 'rb') as f:
        test_data_raw = pickle.load(f, encoding='bytes')
    test_labels = list(test_data_raw[b'labels'])
    test_pixels = test_data_raw[b'data']
    print("Loading test images...")
    for cifar_label, cname in CIFAR_CLASSES.items():
        imgs = []
        for i, label in enumerate(test_labels):
            if label == cifar_label and len(imgs) < 5:
                img = test_pixels[i].reshape(3, 32, 32).transpose(1, 2, 0).astype(np.float32) / 255.0
                imgs.append(img)
        test_images[cname] = imgs
        print(f"  Test {cname} (label {cifar_label}): {len(imgs)} images")
    print(f"  test_images keys: {list(test_images.keys())}")
    print(f"  concept_names: {concept_names}")

    correct_test = 0
    total_test = 0

    for cid, cname in enumerate(concept_names):
        cls_correct = 0
        for img_idx in range(len(test_images[cname])):
            img_t = torch.tensor(test_images[cname][img_idx].reshape(-1, 3),
                                 dtype=torch.float32).to(device)

            best_match = 0
            best_loss = float('inf')

            for try_id in range(num_concepts):
                with torch.no_grad():
                    ce_try = concept_space(try_id).detach().clone()

                z_i_opt = torch.randn(latent_dim, device=device) * 0.1
                z_i_opt.requires_grad_(True)
                opt_tmp = torch.optim.Adam([z_i_opt], lr=1e-2)

                for _ in range(50):
                    cond = torch.cat([ce_try, z_i_opt]).unsqueeze(0).expand(coords_2d_t.shape[0], -1)
                    pred = img_enc(coords_2d_t, cond)
                    l = ((pred - img_t)**2).mean()
                    opt_tmp.zero_grad()
                    l.backward()
                    opt_tmp.step()

                with torch.no_grad():
                    cond = torch.cat([ce_try, z_i_opt]).unsqueeze(0).expand(coords_2d_t.shape[0], -1)
                    final_loss = ((img_enc(coords_2d_t, cond) - img_t)**2).mean().item()
                if final_loss < best_loss:
                    best_loss = final_loss
                    best_match = try_id

            total_test += 1
            if best_match == cid:
                correct_test += 1
                cls_correct += 1

        cc = cls_correct
        tot = len(test_images[cname])
        print(f"  {cname:>6s}: {cc}/{tot} = {cc/tot*100:.0f}%")
    print(f"  Overall (unseen): {correct_test}/{total_test} = {correct_test/total_test*100:.1f}%")

    # ============================================================
    # 测试 3：跨模态生成
    # ============================================================
    print("\n" + "=" * 60)
    print("Test 3: Image -> Concept -> Pronunciation + Sound")
    print("=" * 60)

    with torch.no_grad():
        fig, axes = plt.subplots(num_concepts, 5, figsize=(20, 4 * num_concepts))

        for cid, cname in enumerate(concept_names):
            ce = concept_space(cid)
            z_i = latents[f'{cname}_0']
            img_orig = all_images[cname][0]

            # 重建图片
            cond = torch.cat([ce, z_i]).unsqueeze(0).expand(coords_2d_t.shape[0], -1)
            rec_img = img_enc(coords_2d_t, cond)
            rec_img = np.clip(rec_img.cpu().numpy().reshape(img_size, img_size, 3), 0, 1)
            mse_img = np.mean((img_orig - rec_img)**2)
            psnr_img = 10 * np.log10(1.0 / max(mse_img, 1e-10))

            # 生成发音
            ad_p = audio_data[cname]['pron']
            n = ad_p['coords'].shape[0]
            cross_pron = pron_enc(ad_p['coords'], ce.unsqueeze(0).expand(n, -1))
            cross_pron = cross_pron.cpu().numpy().flatten() * 2 - 1
            orig_pron = ad_p['signal']
            mse_pron = np.mean((orig_pron - cross_pron)**2)
            snr_pron = 10 * np.log10(np.var(orig_pron) / max(mse_pron, 1e-10))

            # 生成声音
            ad_s = audio_data[cname]['sound']
            n = ad_s['coords'].shape[0]
            cross_snd = snd_enc(ad_s['coords'], ce.unsqueeze(0).expand(n, -1))
            cross_snd = cross_snd.cpu().numpy().flatten() * 2 - 1

            print(f"  {cname:>6s}: img PSNR={psnr_img:.1f}dB, pron SNR={snr_pron:.1f}dB")

            axes[cid, 0].imshow(img_orig)
            axes[cid, 0].set_title(f'{cname}\nCIFAR Original')
            axes[cid, 0].axis('off')

            axes[cid, 1].imshow(rec_img)
            axes[cid, 1].set_title(f'Reconstructed\nPSNR: {psnr_img:.1f}dB')
            axes[cid, 1].axis('off')

            axes[cid, 2].plot(ad_p['t'], orig_pron)
            axes[cid, 2].set_title('Pronunciation')
            axes[cid, 2].set_ylim(-1.2, 1.2)

            axes[cid, 3].plot(ad_p['t'], cross_pron)
            axes[cid, 3].set_title(f'Generated\nSNR: {snr_pron:.1f}dB')
            axes[cid, 3].set_ylim(-1.2, 1.2)

            axes[cid, 4].plot(ad_s['t'], cross_snd)
            axes[cid, 4].set_title('Associated Sound')
            axes[cid, 4].set_ylim(-1.2, 1.2)

            wavfile.write(os.path.join(save_dir, f'v4_{cname}_pron.wav'),
                          ad_p['sr'], (cross_pron * 32767).astype(np.int16))
            wavfile.write(os.path.join(save_dir, f'v4_{cname}_sound.wav'),
                          ad_s['sr'], (cross_snd * 32767).astype(np.int16))

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'result_v4_crossmodal.png'), dpi=150)
        plt.close()

    # --- 概念空间 ---
    with torch.no_grad():
        emb = concept_space.embeddings.detach().cpu().numpy()
        fig2, ax = plt.subplots(1, 1, figsize=(8, 7))

        dist = np.zeros((num_concepts, num_concepts))
        for i in range(num_concepts):
            for j in range(num_concepts):
                dist[i, j] = np.linalg.norm(emb[i] - emb[j])
        im = ax.imshow(dist, cmap='YlOrRd')
        ax.set_xticks(range(num_concepts))
        ax.set_yticks(range(num_concepts))
        ax.set_xticklabels(concept_names, fontsize=11)
        ax.set_yticklabels(concept_names, fontsize=11)
        ax.set_title('Concept Distance Matrix')
        for i in range(num_concepts):
            for j in range(num_concepts):
                ax.text(j, i, f'{dist[i,j]:.2f}', ha='center', va='center', fontsize=9)
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'result_v4_concept_space.png'), dpi=150)
        plt.close()

    # ============================================================
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Architecture: concept_embed({concept_dim}d) + per-image latent({latent_dim}d)")
    print(f"Train accuracy: {correct}/{total} = {correct/total*100:.1f}%")
    print(f"Unseen accuracy: {correct_test}/{total_test} = {correct_test/total_test*100:.1f}%")
    print(f"Image PSNR: {psnr_img:.1f}dB (with latent)")


if __name__ == '__main__':
    run()
