"""
信涌概念编码器 v5.0 - 渐进式压力测试
从小到大逐级扩展，直到 GPU 爆掉

测试维度：
  1. 概念数: 5 → 10
  2. 图片数/概念: 20 → 50 → 100 → 200
  3. 分辨率: 32 → 64
  4. 零配对跨模态（核心验证）

每级记录: 准确率, PSNR, SNR, 显存, 耗时
"""

import torch
import torch.nn as nn
import numpy as np
import pickle
import os
import time
import gc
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
        x = torch.cat([self.fourier(coords), cond], dim=-1)
        return self.mlp(x)


class ConceptSpace(nn.Module):
    def __init__(self, num_concepts, concept_dim=64):
        super().__init__()
        self.embeddings = nn.Parameter(torch.randn(num_concepts, concept_dim) * 0.1)
    def forward(self, cid):
        return self.embeddings[cid]


# ============================================================
# 数据
# ============================================================

CIFAR10_LABELS = {
    0: 'airplane', 1: 'car', 2: 'bird', 3: 'cat', 4: 'deer',
    5: 'dog', 6: 'frog', 7: 'horse', 8: 'ship', 9: 'truck'
}

CONCEPT_SOUND = {
    'airplane': (200, 150), 'car': (180, 120), 'bird': (420, 2200),
    'cat': (280, 700), 'deer': (300, 400), 'dog': (220, 500),
    'frog': (250, 600), 'horse': (190, 300), 'ship': (350, 90),
    'truck': (170, 60),
}


def load_cifar(data_dir, labels_to_use, num_per_class=20):
    result = {}
    for cifar_label in labels_to_use:
        cname = CIFAR10_LABELS[cifar_label]
        images = []
        for bf in range(1, 6):
            path = os.path.join(data_dir, 'cifar-10-batches-py', f'data_batch_{bf}')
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


def load_cifar_test(data_dir, labels_to_use, num_per_class=5):
    result = {}
    path = os.path.join(data_dir, 'cifar-10-batches-py', 'test_batch')
    with open(path, 'rb') as f:
        batch = pickle.load(f, encoding='bytes')
    for cifar_label in labels_to_use:
        cname = CIFAR10_LABELS[cifar_label]
        images = []
        for i, label in enumerate(batch[b'labels']):
            if label == cifar_label and len(images) < num_per_class:
                img = batch[b'data'][i].reshape(3, 32, 32).transpose(1, 2, 0).astype(np.float32) / 255.0
                images.append(img)
        result[cname] = images
    return result


def make_audio(concept_name, duration=0.3, sr=8000):
    t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    pf, sf = CONCEPT_SOUND[concept_name]
    # pronunciation
    env = np.exp(-t * 6) * np.minimum(t * 100, 1.0)
    pron = (0.6 * np.sin(2*np.pi*pf*t) + 0.25*np.sin(2*np.pi*pf*2.3*t) +
            0.15*np.sin(2*np.pi*pf*4.1*t)) * env
    pron /= np.max(np.abs(pron)) + 1e-8
    # sound
    rng = np.random.RandomState(hash(concept_name) % 2**31)
    snd = (0.5 * np.sin(2*np.pi*sf*t) + 0.3 * np.sin(2*np.pi*sf*1.7*t) +
           0.2 * rng.randn(len(t)).astype(np.float32)) * np.exp(-t * 4)
    snd /= np.max(np.abs(snd)) + 1e-8
    return t, pron, snd, sr


# ============================================================
# 训练 + 测评一个配置
# ============================================================

def run_config(device, data_dir, labels, num_imgs, concept_dim=64, latent_dim=32,
               train_steps=2000, img_samples=5, title=""):
    num_concepts = len(labels)
    concept_names = [CIFAR10_LABELS[l] for l in labels]

    print(f"\n{'='*60}")
    print(f" {title}")
    print(f" Concepts: {num_concepts} | Images/class: {num_imgs} | Steps: {train_steps}")
    print(f" concept_dim: {concept_dim} | latent_dim: {latent_dim}")
    print(f"{'='*60}")

    t0 = time.time()

    # 数据
    all_images = load_cifar(data_dir, labels, num_imgs)
    test_images = load_cifar_test(data_dir, labels, 5)

    coords_2d = np.array([[j/31, i/31] for i in range(32) for j in range(32)])
    coords_t = torch.tensor(coords_2d, dtype=torch.float32).to(device)

    # 模型
    img_scales = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    aud_scales = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0]

    concept_space = ConceptSpace(num_concepts, concept_dim).to(device)
    img_enc = ModalityEncoder(2, concept_dim + latent_dim, 128, 256, 3, scales=img_scales).to(device)
    pron_enc = ModalityEncoder(1, concept_dim, 256, 256, 1, scales=aud_scales).to(device)
    snd_enc = ModalityEncoder(1, concept_dim, 256, 256, 1, scales=aud_scales).to(device)

    latents = nn.ParameterDict()
    for cid, cname in enumerate(concept_names):
        for idx in range(len(all_images[cname])):
            latents[f'{cid}_{idx}'] = nn.Parameter(torch.randn(latent_dim) * 0.1)
    latents = latents.to(device)

    all_params = (list(concept_space.parameters()) + list(img_enc.parameters()) +
                  list(pron_enc.parameters()) + list(snd_enc.parameters()) +
                  list(latents.parameters()))

    n_params = sum(p.numel() for p in all_params)
    mem = torch.cuda.memory_allocated(device) / 1024**2 if torch.cuda.is_available() else 0
    print(f" Params: {n_params:,} | GPU mem: {mem:.0f}MB")

    # 音频
    audio_data = {}
    for cname in concept_names:
        t, pron, snd, sr = make_audio(cname)
        audio_data[cname] = {
            'p_coords': torch.tensor(t/t[-1], dtype=torch.float32).unsqueeze(1).to(device),
            'p_vals': torch.tensor((pron+1)/2, dtype=torch.float32).unsqueeze(1).to(device),
            's_coords': torch.tensor(t/t[-1], dtype=torch.float32).unsqueeze(1).to(device),
            's_vals': torch.tensor((snd+1)/2, dtype=torch.float32).unsqueeze(1).to(device),
            'pron': pron, 'snd': snd, 't': t, 'sr': sr,
        }

    # 训练
    optimizer = torch.optim.Adam(all_params, lr=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_steps)

    for step in range(1, train_steps + 1):
        loss = torch.tensor(0.0, device=device)
        for cid, cname in enumerate(concept_names):
            ce = concept_space(cid)
            idxs = np.random.choice(len(all_images[cname]), min(img_samples, len(all_images[cname])), replace=False)
            for idx in idxs:
                img_t = torch.tensor(all_images[cname][idx].reshape(-1, 3), dtype=torch.float32).to(device)
                z_i = latents[f'{cid}_{idx}']
                cond = torch.cat([ce, z_i]).unsqueeze(0).expand(coords_t.shape[0], -1)
                loss = loss + ((img_enc(coords_t, cond) - img_t)**2).mean()

            ad = audio_data[cname]
            n = ad['p_coords'].shape[0]
            loss = loss + ((pron_enc(ad['p_coords'], ce.unsqueeze(0).expand(n,-1)) - ad['p_vals'])**2).mean()
            n = ad['s_coords'].shape[0]
            loss = loss + ((snd_enc(ad['s_coords'], ce.unsqueeze(0).expand(n,-1)) - ad['s_vals'])**2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % (train_steps // 4) == 0:
            mem = torch.cuda.memory_allocated(device) / 1024**2 if torch.cuda.is_available() else 0
            print(f"   Step {step:4d}/{train_steps} | Loss: {loss.item():.4f} | GPU: {mem:.0f}MB")

    train_time = time.time() - t0

    # 测试
    with torch.no_grad():
        # 训练集识别
        correct_train = 0
        total_train = 0
        for cid, cname in enumerate(concept_names):
            ce = concept_space(cid)
            for idx in range(len(all_images[cname])):
                img_t = torch.tensor(all_images[cname][idx].reshape(-1, 3), dtype=torch.float32).to(device)
                z_i = latents[f'{cid}_{idx}']
                loss_true = ((img_enc(coords_t, torch.cat([ce, z_i]).unsqueeze(0).expand(coords_t.shape[0], -1)) - img_t)**2).mean().item()
                best = cid
                best_l = loss_true
                for try_id in range(num_concepts):
                    if try_id == cid:
                        continue
                    ce2 = concept_space(try_id)
                    l2 = ((img_enc(coords_t, torch.cat([ce2, z_i]).unsqueeze(0).expand(coords_t.shape[0], -1)) - img_t)**2).mean().item()
                    if l2 < best_l:
                        best_l = l2
                        best = try_id
                total_train += 1
                if best == cid:
                    correct_train += 1

        # 跨模态音频
        snrs = []
        psnrs = []
        for cid, cname in enumerate(concept_names):
            ce = concept_space(cid)
            z_i = latents[f'{cid}_0']
            img_orig = all_images[cname][0]
            cond = torch.cat([ce, z_i]).unsqueeze(0).expand(coords_t.shape[0], -1)
            rec = np.clip(img_enc(coords_t, cond).cpu().numpy().reshape(32,32,3), 0, 1)
            mse_i = np.mean((img_orig - rec)**2)
            psnrs.append(10*np.log10(1.0/max(mse_i,1e-10)))

            ad = audio_data[cname]
            n = ad['p_coords'].shape[0]
            pred_p = pron_enc(ad['p_coords'], ce.unsqueeze(0).expand(n,-1)).cpu().numpy().flatten()*2-1
            mse_p = np.mean((ad['pron'] - pred_p)**2)
            snrs.append(10*np.log10(np.var(ad['pron'])/max(mse_p,1e-10)))

    # 测试集识别（需要梯度优化 z_i，不能在 no_grad 里）
    correct_test = 0
    total_test = 0
    for cid, cname in enumerate(concept_names):
        for idx in range(len(test_images[cname])):
            img_t = torch.tensor(test_images[cname][idx].reshape(-1, 3), dtype=torch.float32).to(device)
            best = 0
            best_l = float('inf')
            for try_id in range(num_concepts):
                ce_try = concept_space(try_id).detach().clone()
                z_i_opt = torch.randn(latent_dim, device=device) * 0.1
                z_i_opt.requires_grad_(True)
                opt_tmp = torch.optim.Adam([z_i_opt], lr=1e-2)
                for _ in range(30):
                    cond = torch.cat([ce_try, z_i_opt]).unsqueeze(0).expand(coords_t.shape[0], -1)
                    l = ((img_enc(coords_t, cond) - img_t)**2).mean()
                    opt_tmp.zero_grad()
                    l.backward()
                    opt_tmp.step()
                with torch.no_grad():
                    cond = torch.cat([ce_try, z_i_opt]).unsqueeze(0).expand(coords_t.shape[0], -1)
                    fl = ((img_enc(coords_t, cond) - img_t)**2).mean().item()
                if fl < best_l:
                    best_l = fl
                    best = try_id
            total_test += 1
            if best == cid:
                correct_test += 1

    mem_peak = torch.cuda.max_memory_allocated(device) / 1024**2 if torch.cuda.is_available() else 0

    result = {
        'title': title,
        'n_concepts': num_concepts,
        'n_images': num_imgs,
        'params': n_params,
        'train_acc': correct_train/total_train*100,
        'test_acc': correct_test/total_test*100,
        'img_psnr': np.mean(psnrs),
        'pron_snr': np.mean(snrs),
        'gpu_mb': mem_peak,
        'time_s': train_time,
    }

    print(f"\n Results:")
    print(f"   Train acc:    {result['train_acc']:.1f}%")
    print(f"   Test acc:     {result['test_acc']:.1f}%")
    print(f"   Img PSNR:     {result['img_psnr']:.1f} dB")
    print(f"   Pron SNR:     {result['pron_snr']:.1f} dB")
    print(f"   GPU peak:     {result['gpu_mb']:.0f} MB")
    print(f"   Time:         {result['time_s']:.0f}s")

    # 清理
    del concept_space, img_enc, pron_enc, snd_enc, latents, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    return result


# ============================================================
# 零配对跨模态测试
# ============================================================

def run_zero_pair_test(device, data_dir, labels, concept_dim=64, latent_dim=32,
                       train_steps=2000, title=""):
    """
    核心实验：图片端和音频端分别独立训练，共享概念嵌入。
    不使用任何"图片-音频"配对信息。
    测试：给一张新图，能否映射到正确的概念，再生成正确的音频。
    """
    num_concepts = len(labels)
    concept_names = [CIFAR10_LABELS[l] for l in labels]

    print(f"\n{'='*60}")
    print(f" ZERO-PAIRING CROSS-MODAL TEST")
    print(f" {title}")
    print(f" Image and audio trained INDEPENDENTLY, shared concept space")
    print(f"{'='*60}")

    t0 = time.time()

    all_images = load_cifar(data_dir, labels, 30)
    test_imgs = load_cifar_test(data_dir, labels, 5)

    coords_2d = np.array([[j/31, i/31] for i in range(32) for j in range(32)])
    coords_t = torch.tensor(coords_2d, dtype=torch.float32).to(device)

    # Phase 1: 只用图片训练概念嵌入
    print("\n--- Phase 1: Image-only training ---")
    concept_space = ConceptSpace(num_concepts, concept_dim).to(device)
    img_scales = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    img_enc = ModalityEncoder(2, concept_dim + latent_dim, 128, 256, 3, scales=img_scales).to(device)

    latents = nn.ParameterDict()
    for cid, cname in enumerate(concept_names):
        for idx in range(len(all_images[cname])):
            latents[f'{cid}_{idx}'] = nn.Parameter(torch.randn(latent_dim) * 0.1)
    latents = latents.to(device)

    params_img = list(concept_space.parameters()) + list(img_enc.parameters()) + list(latents.parameters())
    opt_img = torch.optim.Adam(params_img, lr=5e-4)
    sch_img = torch.optim.lr_scheduler.CosineAnnealingLR(opt_img, T_max=train_steps)

    for step in range(1, train_steps + 1):
        loss = torch.tensor(0.0, device=device)
        for cid, cname in enumerate(concept_names):
            ce = concept_space(cid)
            idxs = np.random.choice(len(all_images[cname]), 5, replace=False)
            for idx in idxs:
                img_t = torch.tensor(all_images[cname][idx].reshape(-1, 3), dtype=torch.float32).to(device)
                z_i = latents[f'{cid}_{idx}']
                cond = torch.cat([ce, z_i]).unsqueeze(0).expand(coords_t.shape[0], -1)
                loss = loss + ((img_enc(coords_t, cond) - img_t)**2).mean()
        opt_img.zero_grad()
        loss.backward()
        opt_img.step()
        sch_img.step()
        if step % (train_steps // 2) == 0:
            print(f"   Step {step} | Loss: {loss.item():.4f}")

    # Phase 2: 冻结概念嵌入，只用音频训练音频编码器
    print("\n--- Phase 2: Audio-only training (concept embeddings FROZEN) ---")

    # 关键：概念嵌入已经被图片训练好了
    # 音频编码器从头开始，但用同一个概念嵌入
    # 概念嵌入被冻结，不参与音频训练
    concept_space.embeddings.requires_grad_(False)

    aud_scales = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0]
    pron_enc = ModalityEncoder(1, concept_dim, 256, 256, 1, scales=aud_scales).to(device)
    snd_enc = ModalityEncoder(1, concept_dim, 256, 256, 1, scales=aud_scales).to(device)

    params_aud = list(pron_enc.parameters()) + list(snd_enc.parameters())
    opt_aud = torch.optim.Adam(params_aud, lr=5e-4)
    sch_aud = torch.optim.lr_scheduler.CosineAnnealingLR(opt_aud, T_max=train_steps)

    audio_data = {}
    for cname in concept_names:
        t, pron, snd, sr = make_audio(cname)
        audio_data[cname] = {
            'p_coords': torch.tensor(t/t[-1], dtype=torch.float32).unsqueeze(1).to(device),
            'p_vals': torch.tensor((pron+1)/2, dtype=torch.float32).unsqueeze(1).to(device),
            's_coords': torch.tensor(t/t[-1], dtype=torch.float32).unsqueeze(1).to(device),
            's_vals': torch.tensor((snd+1)/2, dtype=torch.float32).unsqueeze(1).to(device),
            'pron': pron, 'snd': snd, 't': t, 'sr': sr,
        }

    for step in range(1, train_steps + 1):
        loss = torch.tensor(0.0, device=device)
        for cid, cname in enumerate(concept_names):
            ce = concept_space(cid)
            ad = audio_data[cname]
            n = ad['p_coords'].shape[0]
            loss = loss + ((pron_enc(ad['p_coords'], ce.unsqueeze(0).expand(n,-1)) - ad['p_vals'])**2).mean()
            n = ad['s_coords'].shape[0]
            loss = loss + ((snd_enc(ad['s_coords'], ce.unsqueeze(0).expand(n,-1)) - ad['s_vals'])**2).mean()
        opt_aud.zero_grad()
        loss.backward()
        opt_aud.step()
        sch_aud.step()
        if step % (train_steps // 2) == 0:
            print(f"   Step {step} | Loss: {loss.item():.4f}")

    # Phase 3: 测试——给新图片，用概念嵌入生成音频
    print("\n--- Phase 3: Zero-pairing test ---")
    print("  Given: unseen image")
    print("  Method: optimize z_i for each concept, pick best → generate audio")
    print()

    correct = 0
    total = 0
    snrs = []

    for cid, cname in enumerate(concept_names):
        cls_correct = 0
        for idx in range(len(test_imgs[cname])):
            img_t = torch.tensor(test_imgs[cname][idx].reshape(-1, 3), dtype=torch.float32).to(device)
            best = 0
            best_l = float('inf')
            for try_id in range(num_concepts):
                ce_try = concept_space(try_id).detach().clone()
                z_i_opt = torch.randn(latent_dim, device=device) * 0.1
                z_i_opt.requires_grad_(True)
                opt_tmp = torch.optim.Adam([z_i_opt], lr=1e-2)
                for _ in range(30):
                    cond = torch.cat([ce_try, z_i_opt]).unsqueeze(0).expand(coords_t.shape[0], -1)
                    l = ((img_enc(coords_t, cond) - img_t)**2).mean()
                    opt_tmp.zero_grad()
                    l.backward()
                    opt_tmp.step()
                with torch.no_grad():
                    cond = torch.cat([ce_try, z_i_opt]).unsqueeze(0).expand(coords_t.shape[0], -1)
                    fl = ((img_enc(coords_t, cond) - img_t)**2).mean().item()
                if fl < best_l:
                    best_l = fl
                    best = try_id

            total += 1
            if best == cid:
                correct += 1
                cls_correct += 1

            # 用识别到的概念生成发音
            with torch.no_grad():
                ce_best = concept_space(best)
                ad = audio_data[cname]
                n = ad['p_coords'].shape[0]
                pred_p = pron_enc(ad['p_coords'], ce_best.unsqueeze(0).expand(n,-1)).cpu().numpy().flatten()*2-1
                mse_p = np.mean((ad['pron'] - pred_p)**2)
                snrs.append(10*np.log10(np.var(ad['pron'])/max(mse_p,1e-10)))

        tot = len(test_imgs[cname])
        print(f"  {cname:>10s}: {cls_correct}/{tot} = {cls_correct/tot*100:.0f}%")

    acc = correct/total*100
    mem_peak = torch.cuda.max_memory_allocated(device) / 1024**2 if torch.cuda.is_available() else 0
    elapsed = time.time() - t0

    result = {
        'title': f"ZERO-PAIR {title}",
        'n_concepts': num_concepts,
        'train_acc': acc,
        'test_acc': acc,
        'pron_snr': np.mean(snrs) if snrs else 0,
        'gpu_mb': mem_peak,
        'time_s': elapsed,
    }

    print(f"\n ZERO-PAIR Results:")
    print(f"   Accuracy:     {acc:.1f}% (random baseline: {100/num_concepts:.0f}%)")
    print(f"   Pron SNR:     {result['pron_snr']:.1f} dB")
    print(f"   GPU peak:     {mem_peak:.0f} MB")
    print(f"   Time:         {elapsed:.0f}s")

    del concept_space, img_enc, pron_enc, snd_enc, latents, opt_img, opt_aud
    gc.collect()
    torch.cuda.empty_cache()

    return result


# ============================================================
# 主程序
# ============================================================

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(save_dir, 'cifar10')

    print("=" * 60)
    print(" CONCEPT ENCODER v5.0 - PROGRESSIVE BENCHMARK")
    print(f" Device: {device}")
    if torch.cuda.is_available():
        print(f" GPU: {torch.cuda.get_device_name(0)}")
        print(f" VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print("=" * 60)

    results = []

    # Level 1: 5 classes, 20 images (baseline)
    try:
        r = run_config(device, data_dir,
                       labels=[1, 3, 5, 8, 9], num_imgs=20,
                       train_steps=1500, title="L1: 5 classes × 20 images")
        results.append(r)
    except RuntimeError as e:
        print(f"OOM at L1: {e}")

    # Level 2: 5 classes, 50 images
    try:
        r = run_config(device, data_dir,
                       labels=[1, 3, 5, 8, 9], num_imgs=50,
                       train_steps=1500, title="L2: 5 classes × 50 images")
        results.append(r)
    except RuntimeError as e:
        print(f"OOM at L2: {e}")

    # Level 3: 5 classes, 100 images
    try:
        r = run_config(device, data_dir,
                       labels=[1, 3, 5, 8, 9], num_imgs=100,
                       train_steps=1500, title="L3: 5 classes × 100 images")
        results.append(r)
    except RuntimeError as e:
        print(f"OOM at L3: {e}")

    # Level 4: 10 classes (all CIFAR-10), 20 images
    try:
        r = run_config(device, data_dir,
                       labels=list(range(10)), num_imgs=20,
                       train_steps=2000, title="L4: 10 classes × 20 images")
        results.append(r)
    except RuntimeError as e:
        print(f"OOM at L4: {e}")

    # Level 5: 10 classes, 50 images
    try:
        r = run_config(device, data_dir,
                       labels=list(range(10)), num_imgs=50,
                       train_steps=2000, title="L5: 10 classes × 50 images")
        results.append(r)
    except RuntimeError as e:
        print(f"OOM at L5: {e}")

    # Level 6: 10 classes, 100 images
    try:
        r = run_config(device, data_dir,
                       labels=list(range(10)), num_imgs=100,
                       train_steps=2500, title="L6: 10 classes × 100 images")
        results.append(r)
    except RuntimeError as e:
        print(f"OOM at L6: {e}")

    # Level 7: 10 classes, 200 images (pushing limits)
    try:
        r = run_config(device, data_dir,
                       labels=list(range(10)), num_imgs=200,
                       train_steps=3000, title="L7: 10 classes × 200 images")
        results.append(r)
    except RuntimeError as e:
        print(f"OOM at L7: {e}")

    # ============================================================
    # Level 8: 零配对跨模态测试（核心实验）
    # ============================================================
    try:
        r = run_zero_pair_test(device, data_dir,
                               labels=[1, 3, 5, 8, 9],
                               train_steps=1500,
                               title="5 classes")
        results.append(r)
    except RuntimeError as e:
        print(f"OOM at zero-pair 5: {e}")

    try:
        r = run_zero_pair_test(device, data_dir,
                               labels=list(range(10)),
                               train_steps=2000,
                               title="10 classes")
        results.append(r)
    except RuntimeError as e:
        print(f"OOM at zero-pair 10: {e}")

    # ============================================================
    # 汇总
    # ============================================================
    print("\n" + "=" * 80)
    print(" PROGRESSIVE BENCHMARK SUMMARY")
    print("=" * 80)
    print(f"{'Level':<30s} {'Train%':>7s} {'Test%':>7s} {'PSNR':>7s} {'SNR':>7s} {'GPU':>7s} {'Time':>6s}")
    print("-" * 80)
    for r in results:
        psnr_str = f"{r.get('img_psnr',0):.1f}" if 'img_psnr' in r else "n/a"
        snr_str = f"{r.get('pron_snr',0):.1f}" if 'pron_snr' in r else f"{r.get('pron_snr',0):.1f}"
        print(f"{r['title']:<30s} {r['train_acc']:>6.1f}% {r['test_acc']:>6.1f}% {psnr_str:>7s} {snr_str:>7s} {r['gpu_mb']:>5.0f}MB {r['time_s']:>5.0f}s")

    # 保存结果图
    if results:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        titles = [r['title'] for r in results]
        x = range(len(results))

        # Train/Test acc
        train_accs = [r['train_acc'] for r in results]
        test_accs = [r['test_acc'] for r in results]
        axes[0, 0].bar([i-0.15 for i in x], train_accs, width=0.3, label='Train')
        axes[0, 0].bar([i+0.15 for i in x], test_accs, width=0.3, label='Test')
        axes[0, 0].set_ylabel('Accuracy %')
        axes[0, 0].set_title('Recognition Accuracy')
        axes[0, 0].legend()
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(titles, rotation=45, ha='right', fontsize=8)

        # PSNR
        psnrs = [r.get('img_psnr', 0) for r in results]
        axes[0, 1].bar(x, psnrs)
        axes[0, 1].set_ylabel('PSNR (dB)')
        axes[0, 1].set_title('Image Reconstruction')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(titles, rotation=45, ha='right', fontsize=8)

        # SNR
        snrs = [r.get('pron_snr', 0) for r in results]
        axes[1, 0].bar(x, snrs)
        axes[1, 0].set_ylabel('SNR (dB)')
        axes[1, 0].set_title('Pronunciation Quality')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(titles, rotation=45, ha='right', fontsize=8)

        # GPU + Time
        gpus = [r['gpu_mb'] for r in results]
        times = [r['time_s'] for r in results]
        ax_gpu = axes[1, 1]
        ax_time = ax_gpu.twinx()
        ax_gpu.bar([i-0.15 for i in x], gpus, width=0.3, color='tab:blue', label='GPU (MB)')
        ax_time.bar([i+0.15 for i in x], times, width=0.3, color='tab:orange', label='Time (s)')
        ax_gpu.set_ylabel('GPU Memory (MB)', color='tab:blue')
        ax_time.set_ylabel('Time (s)', color='tab:orange')
        axes[1, 1].set_title('Resource Usage')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(titles, rotation=45, ha='right', fontsize=8)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'result_progressive_bench.png'), dpi=150)
        plt.close()
        print(f"\nChart saved: result_progressive_bench.png")


if __name__ == '__main__':
    main()
