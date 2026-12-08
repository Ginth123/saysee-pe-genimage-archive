"""Recompute the fine-tuned PE pilot metrics from saved scores and real-only thresholds."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, roc_auc_score

R = Path(__file__).resolve().parent
GEN = ['ADM', 'BigGAN', 'GLIDE', 'Midjourney', 'SDv1.4', 'SDv1.5', 'VQDM', 'Wukong']
KEYS = ['auroc', 'ap', 'acc', 'bacc', 'real_fpr', 'fake_recall']
ARMS = ['frozen_PE', 'finetuned_PE']
KINDS = ['original', 'jpeg95']

official = json.loads((R / 'pilot_summary.json').read_text())
assert official['complete'] and not official.get('classification_pilot_skipped')
with np.load(R.parent / 'pe_format_audit_v19/paired_scores.npz', allow_pickle=False) as data:
    expected_y, expected_g = data['labels'], data['subsets']


def one(y, scores, threshold):
    pred = scores > threshold
    return dict(auroc=float(roc_auc_score(y, scores)),
                ap=float(average_precision_score(y, scores)),
                acc=float(accuracy_score(y, pred)),
                bacc=float(balanced_accuracy_score(y, pred)),
                real_fpr=float(pred[y == 0].mean()),
                fake_recall=float(pred[y == 1].mean()))


calculated = {}
for arm in ARMS:
    calculated[arm] = {}
    for kind in KINDS:
        seed_metrics = []
        for seed in range(3):
            with np.load(R / f'{arm}_{kind}_seed{seed}.npz', allow_pickle=False) as data:
                y, scores, groups = data['labels'], data['scores'], data['subsets']
            assert np.array_equal(y, expected_y) and np.array_equal(groups, expected_g)
            assert len(scores) == 1024 and np.isfinite(scores).all()
            real_fit = json.loads((R / f'{arm}_seed{seed}_real_fit.json').read_text())
            assert real_fit['test_labels_used'] is False
            threshold = real_fit['threshold']
            per = []
            for generator in GEN:
                mask = groups == generator
                yy = y[mask]
                assert int((yy == 0).sum()) == int((yy == 1).sum()) == 64
                row = one(yy, scores[mask], threshold)
                assert abs(row['acc'] - row['bacc']) < 1e-12
                per.append(row)
            seed_metrics.append({key:float(np.mean([row[key] for row in per])) for key in KEYS})
        summary = {key:dict(mean=float(np.mean([row[key] for row in seed_metrics])),
                            std=float(np.std([row[key] for row in seed_metrics], ddof=1)))
                   for key in KEYS}
        published = official['results'][arm][kind + '_1024']['summary']
        for key in KEYS:
            for stat in ['mean', 'std']:
                assert abs(summary[key][stat] - published[key][stat]) < 1e-12, (arm, kind, key, stat)
        calculated[arm][kind] = summary

delta = {kind:{key:calculated['finetuned_PE'][kind][key]['mean'] -
                         calculated['frozen_PE'][kind][key]['mean'] for key in KEYS}
         for kind in KINDS}
for kind in KINDS:
    for key in KEYS:
        assert abs(delta[kind][key] - official['delta_finetuned_minus_frozen'][kind + '_1024'][key]) < 1e-12
gate = all(delta['jpeg95'][key] > 0 for key in ['auroc', 'ap', 'acc', 'bacc']) and all(
    delta['original'][key] >= -.005 for key in ['auroc', 'ap', 'acc', 'bacc'])
assert gate == official['full_100k_evaluation_candidate']
out = dict(status='passed', source_population=1024, seeds=3, metrics=calculated,
           delta=delta, full_100k_evaluation_candidate=gate, acc_equals_bacc=True)
(R / 'independent_verification.json').write_text(json.dumps(out, indent=2))
print(json.dumps(out))
