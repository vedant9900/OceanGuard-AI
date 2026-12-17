"""Scene-held-out experiment; run locally with real images/masks. No bundled trained U-Net."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import random
import re
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class UNet(nn.Module):
    def __init__(self, in_channels=1, base=16):
        super().__init__()
        self.in_channels = in_channels
        self.base = base

        def block(a, b):
            return nn.Sequential(
                nn.Conv2d(a, b, 3, padding=1),
                nn.GroupNorm(4, b),
                nn.ReLU(),
                nn.Conv2d(b, b, 3, padding=1),
                nn.GroupNorm(4, b),
                nn.ReLU(),
            )

        self.a = block(in_channels, base)
        self.b = block(base, base * 2)
        self.c = block(base * 2, base * 4)
        self.d = block(base * 6, base * 2)
        self.e = block(base * 3, base)
        self.out = nn.Conv2d(base, 1, 1)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout2d(0.2)

    def forward(self, x):
        a = self.a(x)
        b = self.b(self.pool(a))
        c = self.drop(self.c(self.pool(b)))
        d = self.d(
            torch.cat(
                [nn.functional.interpolate(c, scale_factor=2, mode='nearest'), b], 1
            )
        )
        e = self.e(
            torch.cat(
                [nn.functional.interpolate(d, scale_factor=2, mode='nearest'), a], 1
            )
        )
        return self.out(e)


def norm(a):
    return np.clip((a + 40) / 35, 0, 1).astype(np.float32)


def robust_norm(a):
    """Per-scene robust percentile scaling mapped into [0, 1] for cross-sensor transfer."""
    lo, hi = np.percentile(a, (2.0, 98.0))
    span = max(float(hi - lo), 1.0)
    return np.clip((a.astype(np.float32) - float(lo)) / span, 0.0, 1.0).astype(np.float32)


def scene_date_group(path):
    """Group correlated same-day acquisitions (e.g., 2018_12_07.tif & 2018_12_07_b.tif)."""
    name = Path(path).stem
    m = re.match(r'(\d{4})_?(\d{2})_?(\d{2})', name)
    return f'{m.group(1)}-{m.group(2)}-{m.group(3)}' if m else name


class Patches(Dataset):
    def __init__(self, scenes, augment, norm_fn=norm):
        self.scenes = scenes
        self.augment = augment
        self.norm_fn = norm_fn
        self.items = []
        for i, (a, m) in enumerate(scenes):
            h, w = a.shape
            for y in sorted(set(range(0, h - 255, 256)) | {h - 256}):
                for x in sorted(set(range(0, w - 255, 256)) | {w - 256}):
                    positive = m[y : y + 256, x : x + 256].any()
                    self.items.extend([(i, y, x)] * (3 if augment and positive else 1))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        j, y, x = self.items[i]
        a, m = self.scenes[j]
        a = self.norm_fn(a[y : y + 256, x : x + 256])
        m = m[y : y + 256, x : x + 256].astype(np.float32)
        if self.augment:
            k = random.randrange(4)
            a = np.rot90(a, k)
            m = np.rot90(m, k)
            if random.random() < 0.5:
                a = np.fliplr(a)
                m = np.fliplr(m)
            a = np.clip(a + np.random.normal(0, 0.01, a.shape), 0, 1).astype(np.float32)
        return torch.from_numpy(a.copy()[None]), torch.from_numpy(m.copy()[None])


@torch.no_grad()
def predict_unet(net, a, tta=False):
    net.eval()
    h, w = a.shape
    sums = np.zeros_like(a, dtype=np.float32)
    counts = np.zeros_like(a, dtype=np.uint8)
    device = next(net.parameters()).device
    norm_fn = robust_norm if getattr(net, 'use_robust_norm', False) else norm
    coords = [
        (y, x)
        for y in sorted(set(range(0, h - 255, 128)) | {h - 256})
        for x in sorted(set(range(0, w - 255, 128)) | {w - 256})
    ]
    for i in range(0, len(coords), 8):
        batch = coords[i : i + 8]
        arr = np.stack([norm_fn(a[y : y + 256, x : x + 256]) for y, x in batch])[:, None]
        z = torch.from_numpy(arr).to(device)
        probs = net(z).sigmoid()
        if tta:
            probs_flip = net(torch.flip(z, dims=[3])).sigmoid()
            probs = 0.5 * (probs + torch.flip(probs_flip, dims=[3]))
        probs_np = probs.cpu().numpy()[:, 0]
        for (y, x), p in zip(batch, probs_np):
            sums[y : y + 256, x : x + 256] += p
            counts[y : y + 256, x : x + 256] += 1
    return sums / counts


@lru_cache(maxsize=6)
def _load_unet_cached(resolved_path: str):
    data = torch.load(resolved_path, map_location='cpu', weights_only=True)
    net = UNet(
        in_channels=int(data.get('in_channels', 1)),
        base=int(data.get('base', 16)),
    )
    net.use_robust_norm = bool(data.get('robust_norm', False))
    net.load_state_dict(data['weights'])
    net.eval()
    return net, float(data['threshold'])


def load_unet(path):
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(str(path))
    return _load_unet_cached(str(p))


def clear_unet_cache():
    _load_unet_cached.cache_clear()


def grouped_split(paths, seed=42):
    groups = {}
    for f in paths:
        groups.setdefault(scene_date_group(f), []).append(f)
    keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)
    n_groups = max(1, round(len(keys) * 0.2))
    test = [f for k in keys[:n_groups] for f in groups[k]]
    val = [f for k in keys[n_groups : 2 * n_groups] for f in groups[k]]
    train = [f for k in keys[2 * n_groups :] for f in groups[k]]
    return train, val, test


def main():
    from app import DATA, DEMO, ROOT, pixel_metrics, read_image, read_truth, scan_scene
    from refinement import refine

    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--robust-norm', action='store_true')
    args = p.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)

    paths = []
    for f in sorted(DATA.iterdir()):
        if f.name == DEMO or f.suffix.lower() not in ('.tif', '.tiff'):
            continue
        a = read_image(f)
        m, _ = read_truth(f, a.shape)
        if m is not None:
            paths.append(f)
    if len(paths) < 5:
        raise ValueError('Need at least five matching real scenes.')

    train, val, test = grouped_split(paths, seed=42)

    def load(files):
        result = []
        for f in files:
            a = read_image(f)
            m, _ = read_truth(f, a.shape)
            result.append((a, m))
        return result

    print(
        'Train:', [f.name for f in train],
        'Validation:', [f.name for f in val],
        'Test:', [f.name for f in test],
        flush=True,
    )
    norm_fn = robust_norm if args.robust_norm else norm
    ds = Patches(load(train), True, norm_fn=norm_fn)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True)
    validation = load(val)
    net = UNet().to('cuda' if torch.cuda.is_available() else 'cpu')
    net.use_robust_norm = bool(args.robust_norm)
    device = next(net.parameters()).device
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    best = -1
    patience = 0
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    for epoch in range(args.epochs):
        net.train()
        losses = []
        for a, m in loader:
            a, m = a.to(device), m.to(device)
            opt.zero_grad()
            z = net(a)
            prob = z.sigmoid()
            loss = (
                nn.functional.binary_cross_entropy_with_logits(z, m)
                + 1
                - (2 * (prob * m).sum() + 1) / (prob.sum() + m.sum() + 1)
            )
            loss.backward()
            opt.step()
            losses.append(loss.item())
        scores = [predict_unet(net, a) for a, _ in validation]
        ranked = [
            (
                np.mean(
                    [
                        pixel_metrics(s >= t, m, np.ones(m.shape, bool))['f1'] or 0
                        for s, (_, m) in zip(scores, validation)
                    ]
                ),
                t,
            )
            for t in thresholds
        ]
        score, t = max(ranked)
        print(
            f'Epoch {epoch+1}: loss {np.mean(losses):.4f}, validation macro F1 {score:.4f}, threshold {t}',
            flush=True,
        )
        if score > best + 1e-5:
            best = score
            patience = 0
            clear_unet_cache()
            torch.save(
                {
                    'weights': {k: v.detach().cpu() for k, v in net.state_dict().items()},
                    'threshold': t,
                    'robust_norm': bool(args.robust_norm),
                },
                ROOT / 'unet.pt',
            )
        else:
            patience += 1
        if patience >= 4:
            break

    net, t = load_unet(ROOT / 'unet.pt')
    rf_thresholds = []
    for a, m in validation:
        s, v, *_ = scan_scene(a, 128)
        rf_thresholds.append([pixel_metrics(refine(a, s, v, q), m, v)['f1'] or 0 for q in thresholds])
    rt = thresholds[int(np.argmax(np.mean(rf_thresholds, axis=0)))]
    results = []
    for f, (a, m) in zip(test, load(test)):
        s, v, *_ = scan_scene(a)
        r, rv, *_ = scan_scene(a, 128)
        u = predict_unet(net, a)
        results.append(
            dict(
                scene=f.name,
                baseline=pixel_metrics(s >= 0.5, m, v),
                refined=pixel_metrics(refine(a, r, rv, rt), m, rv),
                unet=pixel_metrics(u >= t, m, np.ones(m.shape, bool)),
            )
        )
    report = dict(
        train=[f.name for f in train],
        validation=[f.name for f in val],
        test=[f.name for f in test],
        unet_threshold=t,
        refined_threshold=rt,
        results=results,
        note='U-Net held-out by date-grouped acquisition. Existing RF training provenance may overlap test scenes; RF comparison is descriptive, not independent.',
    )
    (ROOT / 'comparison_results.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
