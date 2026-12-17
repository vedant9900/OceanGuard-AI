"""INPE pretraining and original SAR fine-tuning; keeps v2.3 artifacts intact."""
import argparse
import csv
import json
from pathlib import Path
import random
import re
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader
from train_compare import Patches, UNet, clear_unet_cache, load_unet, norm, predict_unet, robust_norm

ROOT = Path(__file__).resolve().parent
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_inpe(root, use_robust_norm=False):
    splits = {}
    groups = {}
    for split in ('train', 'val', 'test'):
        items = []
        with (root / 'splits' / f'{split}.csv').open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                key = row['sample_id']
                group = re.match(r'IMG_\d+', key, re.I)
                if not group:
                    raise ValueError(f'Unrecognized source group: {key}')
                g = group.group().upper()
                if g in groups and groups[g] != split:
                    raise ValueError(f'Source group crosses splits: {g}')
                groups[g] = split
                with Image.open(root / row['image_path']) as im:
                    a = np.asarray(im.convert('L'), dtype=np.float32) / 255
                with Image.open(root / row['mask_path']) as im:
                    m = np.asarray(im)
                if (
                    m.ndim != 2
                    or a.shape != m.shape
                    or min(a.shape) < 256
                    or not np.isin(m, [0, 1, 2]).all()
                ):
                    raise ValueError(
                        f'Invalid INPE mask or image: {key}; image shape={a.shape}, mask shape={m.shape}, labels={np.unique(m)}'
                    )
                m = (m > 0).astype(np.uint8)
                # Store raw normalized [0,1] values when robust_norm is enabled; else legacy pseudo-dB.
                arr = a if use_robust_norm else (a * 35 - 40)
                items.append((key, arr, m.astype(bool)))
        if not items:
            raise ValueError(f'Empty split: {split}')
        splits[split] = items
        print(f'INPE {split}: {len(items)} tiles', flush=True)
    return splits


def metrics(pred, m):
    tp = int((pred & m).sum())
    fp = int((pred & ~m).sum())
    fn = int((~pred & m).sum())
    tn = int((~pred & ~m).sum())

    def div(a, b):
        return a / b if b else 0.0

    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=div(tp, tp + fp),
        recall=div(tp, tp + fn),
        f1=div(2 * tp, 2 * tp + fp + fn),
        iou=div(tp, tp + fp + fn),
        accuracy=div(tp + tn, tp + tn + fp + fn),
    )


def evaluate(net, items, threshold):
    rows = [dict(scene=k, **metrics(predict_unet(net, a) >= threshold, m)) for k, a, m in items]
    return dict(
        scenes=rows,
        macro={
            k: float(np.mean([r[k] for r in rows]))
            for k in ('precision', 'recall', 'f1', 'iou', 'accuracy')
        },
    )


def fit(net, train, val, epochs, batch, lr, out, device, use_robust_norm=False):
    norm_fn = robust_norm if use_robust_norm else norm
    net.use_robust_norm = bool(use_robust_norm)
    loader = DataLoader(
        Patches([(a, m) for _, a, m in train], True, norm_fn=norm_fn),
        batch_size=batch,
        shuffle=True,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0001)
    best = -1
    patience = 0
    history = []
    for ep in range(epochs):
        net.train()
        losses = []
        for i, (a, m) in enumerate(loader):
            a, m = a.to(device), m.to(device)
            opt.zero_grad()
            z = net(a)
            p = z.sigmoid()
            loss = (
                nn.functional.binary_cross_entropy_with_logits(z, m)
                + 1
                - (2 * (p * m).sum() + 1) / (p.sum() + m.sum() + 1)
            )
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if (i + 1) % 100 == 0:
                print(f'{out.stem} epoch {ep+1}: {i+1}/{len(loader)} batches', flush=True)
        scores = [[] for _ in THRESHOLDS]
        for _, a, m in val:
            prob = predict_unet(net, a)
            for j, t in enumerate(THRESHOLDS):
                scores[j].append(metrics(prob >= t, m)['f1'])
        means = [float(np.mean(s)) for s in scores]
        j = int(np.argmax(means))
        score = means[j]
        t = THRESHOLDS[j]
        history.append(
            dict(epoch=ep + 1, loss=float(np.mean(losses)), validation_f1=score, threshold=t)
        )
        print(history[-1], flush=True)
        if score > best + 1e-5:
            best = score
            patience = 0
            clear_unet_cache()
            torch.save(
                dict(
                    weights={k: v.detach().cpu() for k, v in net.state_dict().items()},
                    threshold=t,
                    robust_norm=bool(use_robust_norm),
                ),
                out,
            )
        else:
            patience += 1
        if patience >= 3:
            break
    net, t = load_unet(out)
    return net.to(device), t, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pretrain-epochs', type=int, default=8)
    p.add_argument('--finetune-epochs', type=int, default=8)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--check', action='store_true')
    p.add_argument('--robust-norm', action='store_true')
    args = p.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    root = ROOT / 'INPE_dataset_full'
    splits = load_inpe(root, use_robust_norm=args.robust_norm)
    if args.check:
        print('INPE image/mask and split checks passed.')
        return
    from app import DATA, read_image, read_truth

    previous = json.loads((ROOT / 'comparison_results.json').read_text())
    original = {}
    for split in ('train', 'validation', 'test'):
        original[split] = []
        for name in previous[split]:
            a = read_image(DATA / name)
            m, _ = read_truth(DATA / name, a.shape)
            if m is None:
                raise ValueError(f'Missing original mask: {name}')
            original[split].append((name, a, m.astype(bool)))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Device:', device, flush=True)
    net, t, h1 = fit(
        UNet().to(device),
        splits['train'],
        splits['val'],
        args.pretrain_epochs,
        args.batch,
        0.001,
        ROOT / 'unet_inpe_pretrained.pt',
        device,
        use_robust_norm=args.robust_norm,
    )
    inpe_test = evaluate(net, splits['test'], t)
    net, t, h2 = fit(
        net,
        original['train'],
        original['validation'],
        args.finetune_epochs,
        args.batch,
        0.0003,
        ROOT / 'unet_expanded.pt',
        device,
        use_robust_norm=args.robust_norm,
    )
    old, ot = load_unet(ROOT / 'unet.pt')
    old = old.to(device)
    report = dict(
        inpe_counts={k: len(v) for k, v in splits.items()},
        pretraining_history=h1,
        finetuning_history=h2,
        inpe_pretrained_test=inpe_test,
        old_threshold=ot,
        expanded_threshold=t,
        old_original_test=evaluate(old, original['test'], ot),
        expanded_original_test=evaluate(net, original['test'], t),
        note='Original test scenes have already been inspected; comparison is exploratory. Cross-dataset acquisition/geographic overlap not verified.',
    )
    (ROOT / 'expanded_comparison_results.json').write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                k: report[k]['macro']
                for k in ('inpe_pretrained_test', 'old_original_test', 'expanded_original_test')
            },
            indent=2,
        )
    )
    print('Expanded threshold:', t, flush=True)


if __name__ == '__main__':
    main()
