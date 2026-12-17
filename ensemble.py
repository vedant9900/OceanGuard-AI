"""Experimental inference fusion. Settings selected only on original validation scenes."""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parent
DEFAULT = dict(weights=[0.5, 0.25, 0.25], threshold=0.5, min_area=64)
FILES = ['unet.pt', 'unet_expanded.pt']


def settings():
    p = ROOT / 'ensemble_settings.json'
    return json.loads(p.read_text()) if p.exists() else DEFAULT.copy()


def filter_small(mask, minimum):
    if minimum <= 1:
        return mask.copy()
    ids, _ = label(mask)
    counts = np.bincount(ids.ravel())
    keep = counts >= minimum
    keep[0] = False
    return keep[ids]


def maps(a, weights=None, tta=False):
    from app import ROOT, scan_scene
    from refinement import refine_scores
    from train_compare import load_unet, predict_unet

    h, w = a.shape
    rf_weight = float(weights[2]) if weights and len(weights) >= 3 else 1.0
    if rf_weight > 0:
        s, v, n, total, stride = scan_scene(a, 128)
        rf = refine_scores(a, s, v)
    else:
        v = np.ones((h, w), dtype=bool)
        stride = 128
        n = total = ((max(0, h - 256) // stride) + 1) * ((max(0, w - 256) // stride) + 1)
        rf = np.zeros((h, w), dtype=np.float32)

    scores = []
    for idx, name in enumerate(FILES):
        w_i = float(weights[idx]) if weights and idx < len(weights) else 1.0
        if w_i > 0:
            net, _ = load_unet(ROOT / name)
            scores.append(predict_unet(net, a, tta=tta))
        else:
            scores.append(np.zeros((h, w), dtype=np.float32))
    return [*scores, rf], v, n, total, stride


def fuse(scores, weights):
    return sum(float(w) * s for w, s in zip(weights, scores))


def predict(a, threshold=None, tta=False):
    cfg = settings()
    try:
        scores, v, n, total, stride = maps(a, weights=cfg['weights'], tta=tta)
    except TypeError:
        # Backward compatibility for tests mocking ensemble.maps(a) with 1 arg.
        scores, v, n, total, stride = maps(a)
    s = fuse(scores, cfg['weights'])
    t = cfg['threshold'] if threshold is None else threshold
    return filter_small(v & (s >= t), cfg['min_area']), v, n, total, stride, t


def main():
    import torch
    from app import path_for, pixel_metrics, read_image, read_truth
    from refinement import refine
    from train_compare import load_unet, predict_unet

    torch.set_num_threads(4)
    split = json.loads((ROOT / 'comparison_results.json').read_text())
    val, test = split['validation'], split['test']
    assert not set(val) & set(test)
    weights = [
        [1, 0, 0],
        [0, 1, 0],
        [0.5, 0.5, 0],
        [0.5, 0.25, 0.25],
        [0.25, 0.5, 0.25],
        [0.4, 0.4, 0.2],
        [0.25, 0.25, 0.5],
    ]
    candidates = [
        dict(weights=w, threshold=t, min_area=m)
        for w in weights
        for t in [0.3, 0.5, 0.7]
        for m in [0, 64, 256]
    ]
    results = np.zeros(len(candidates))

    def load(name):
        p = path_for(name)
        a = read_image(p)
        truth, _ = read_truth(p, a.shape)
        if truth is None:
            raise ValueError('Missing mask: ' + name)
        return a, truth

    for name in val:
        print('Validation:', name, flush=True)
        a, m = load(name)
        scores, v, *_ = maps(a)
        for i, c in enumerate(candidates):
            pred = filter_small(v & (fuse(scores, c['weights']) >= c['threshold']), c['min_area'])
            results[i] += pixel_metrics(pred, m, v)['f1'] or 0

    idx = int(np.argmax(results))
    cfg = candidates[idx]
    print('Selected:', cfg, flush=True)
    rows = []
    pretrained, pt = load_unet(ROOT / 'unet_inpe_pretrained.pt')
    for name in test:
        print('Exploratory test:', name, flush=True)
        a, m = load(name)
        scores, v, *_ = maps(a)
        from app import scan_scene
        rs, rv, *_ = scan_scene(a, 128)
        rows.append(
            dict(
                scene=name,
                ensemble=pixel_metrics(
                    filter_small(v & (fuse(scores, cfg['weights']) >= cfg['threshold']), cfg['min_area']),
                    m,
                    v,
                ),
                original=pixel_metrics(scores[0] >= 0.3, m, v),
                expanded=pixel_metrics(scores[1] >= 0.3, m, v),
                refined=pixel_metrics(refine(a, rs, rv, 0.8), m, rv),
                inpe_direct=pixel_metrics(predict_unet(pretrained, a) >= pt, m, v),
            )
        )
    macro = {
        k: {
            metric: float(np.mean([r[k][metric] or 0 for r in rows]))
            for metric in ['accuracy', 'precision', 'recall', 'f1', 'iou']
        }
        for k in ['ensemble', 'original', 'expanded', 'refined', 'inpe_direct']
    }
    report = dict(
        settings=cfg,
        validation_macro_f1=float(results[idx] / len(val)),
        validation=val,
        test=test,
        rows=rows,
        macro=macro,
        note='Exploratory: test scenes previously inspected; RF training overlap and geographic overlap unverified. Fusion may select a single model. All metrics use RF-covered pixels. INPE direct uses original dB normalization; domain shift possible.',
    )
    (ROOT / 'ensemble_results.json').write_text(json.dumps(report, indent=2))
    (ROOT / 'ensemble_settings.json').write_text(json.dumps(cfg, indent=2))
    print(json.dumps(macro, indent=2), flush=True)


if __name__ == '__main__':
    main()
