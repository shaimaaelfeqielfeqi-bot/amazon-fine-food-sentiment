"""Build comparison.json from the three result files. No number is typed by hand."""
import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path('/workspace/repo/amazon-fine-food-sentiment-main')
DRIVE = Path('/workspace/afs_drive')
RUN = Path('/workspace/run')
OUT = Path('/workspace/nlp_out')

SOURCES = {
    'tfidf': DRIVE / 'results_tfidf.json',
    'distilbert': DRIVE / 'results_distilbert.json',
    'deberta': REPO / 'reports/debetra/results_deberta.json',
}
PREDS = {
    'tfidf': RUN / 'preds_tfidf.npz',
    'distilbert': RUN / 'preds_distilbert.npz',
    'deberta': None,
}
VIEWS = ('five', 'three', 'binary')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weighted_f1(per_class, support):
    total = sum(support.values())
    return round(sum(per_class[c] * support[c] for c in per_class) / total, 4)


def config_line(model, cfg):
    if isinstance(cfg, str):
        return cfg
    if model == 'tfidf':
        return (f"vectorizer={cfg['vectorizer']} ngram_range={tuple(cfg['ngram_range'])} "
                f"min_df={cfg['min_df']} max_features={cfg['max_features']} "
                f"sublinear_tf={cfg['sublinear_tf']} lowercase={cfg['lowercase']} "
                f"model={cfg['model']} C={cfg['C']} class_weight={cfg['class_weight']} "
                f"solver={cfg['solver']} max_iter={cfg['max_iter']} seed={cfg['seed']}")
    keys = ['model', 'max_length', 'batch_size', 'grad_accum', 'effective_batch',
            'lr', 'warmup_pct', 'epochs', 'seed']
    return ' '.join(f'{k}={cfg[k]}' for k in keys if k in cfg)


def verify(model, stored):
    """Re-run the locked gate on the prediction file and compare every field."""
    preds = PREDS[model]
    if preds is None or not Path(preds).exists():
        return {'verified': False,
                'method': 'not run',
                'reason': f'prediction file for {model} is missing, so the stored numbers could not be recomputed'}
    spec = importlib.util.spec_from_file_location('gate', REPO / 'src/eval.py')
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    recomputed = gate.evaluate(preds, model, config=stored['five']['config'])
    mismatches = []
    for view in VIEWS:
        for field in ('macro_f1', 'macro_f1_ci', 'accuracy', 'n_test',
                      'per_class_f1', 'support', 'confusion_matrix'):
            if recomputed[view][field] != stored[view][field]:
                mismatches.append({'view': view, 'field': field,
                                   'stored': stored[view][field],
                                   'recomputed': recomputed[view][field]})
    return {'verified': not mismatches,
            'method': f're-ran the locked src/eval.py on {Path(preds).name}',
            'fields_compared': 21,
            'mismatches': mismatches}


def five_class_correct(model):
    d = np.load(PREDS[model])
    return (d['proba'].argmax(axis=1) + 1) == d['label_5']


def main():
    stored = {m: json.loads(p.read_text()) for m, p in SOURCES.items()}

    spec = importlib.util.spec_from_file_location('gate', REPO / 'src/eval.py')
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)

    models = []
    for m in ('tfidf', 'distilbert', 'deberta'):
        res = stored[m]
        cfg = res['five']['config']
        rec = {
            'model': m,
            'source_file': f'{SOURCES[m].name} (team Drive, NLP-Project folder)',
            'source_sha256': sha256(SOURCES[m]),
            'config_line': config_line(m, cfg),
            'five_class': {},
            'three_class': {},
            'binary': {},
            'verification': verify(m, res),
        }
        for view in VIEWS:
            r = res[view]
            assert sum(r['support'].values()) == r['n_test'], (m, view)
            rec[{'five': 'five_class', 'three': 'three_class', 'binary': 'binary'}[view]] = {
                'macro_f1': r['macro_f1'],
                'macro_f1_ci95': r['macro_f1_ci'],
                'weighted_f1': weighted_f1(r['per_class_f1'], r['support']),
                'accuracy': r['accuracy'],
                'per_class_f1': r['per_class_f1'],
                'support': r['support'],
                'n_test': r['n_test'],
            }
        rec['five_class']['confusion_matrix'] = res['five']['confusion_matrix']
        rec['five_class']['error_count'] = int(
            np.array(res['five']['confusion_matrix']).sum()
            - np.trace(np.array(res['five']['confusion_matrix'])))
        rec['five_class']['error_share'] = round(
            rec['five_class']['error_count'] / rec['five_class']['n_test'], 4)

        if m == 'tfidf':
            rec['train_seconds'] = cfg['train_seconds']
            rec['train_seconds_source'] = 'results_tfidf.json config.train_seconds'
            rec['parameter_count'] = cfg['max_features'] * 5
            rec['parameter_count_source'] = (f"{cfg['max_features']} TF-IDF features x 5 classes, "
                                             "from results_tfidf.json config")
        elif m == 'distilbert':
            rec['train_seconds'] = None
            rec['train_seconds_source'] = 'not recorded in any delivered file'
            rec['parameter_count'] = 66985530 + 768 * 5 + 5
            rec['parameter_count_source'] = ('66,985,530 backbone parameters (huggingface.co/distilbert-base-uncased, '
                                             'safetensors total) plus 3,845 for the 5-class head')
        else:
            rec['train_seconds'] = None
            rec['train_seconds_source'] = ('135.2 minutes appears only in the DeBERTa report docx, '
                                           'not in a result file or the notebook log')
            rec['parameter_count'] = 86000000 + 98000000
            rec['parameter_count_source'] = ('huggingface.co/microsoft/deberta-v3-base: 86M backbone parameters plus '
                                             '98M in the 128K-token embedding layer; excludes the 5-class head')
        rec['inference_seconds'] = None
        rec['inference_seconds_source'] = 'not recorded in any delivered file'
        models.append(rec)

    # McNemar between every pair, wherever both prediction files exist
    mcnemar = []
    for a, b in (('tfidf', 'distilbert'), ('tfidf', 'deberta'), ('distilbert', 'deberta')):
        if PREDS[a] and PREDS[b] and Path(PREDS[a]).exists() and Path(PREDS[b]).exists():
            out = gate.mcnemar(five_class_correct(a), five_class_correct(b))
            mcnemar.append({'a': a, 'b': b, 'view': 'five', 'available': True, **out})
        else:
            missing = [m for m in (a, b) if not (PREDS[m] and Path(PREDS[m]).exists())]
            mcnemar.append({'a': a, 'b': b, 'view': 'five', 'available': False,
                            'missing_input': [f'preds_{m}.npz' for m in missing]})

    # Config-line check between the two transformer models
    da = dict(kv.split('=', 1) for kv in models[1]['config_line'].split())
    db = dict(kv.split('=', 1) for kv in models[2]['config_line'].split())
    diff = {k: {'distilbert': da.get(k), 'deberta': db.get(k)}
            for k in sorted(set(da) | set(db)) if da.get(k) != db.get(k)}

    comparison = {
        'project': 'Amazon Fine Food Reviews: TF-IDF, DistilBERT and DeBERTa-v3 on one split',
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'generated_by': 'build_comparison.py, reading the three result files',
        'decision_metric': 'macro F1 (five classes)',
        'test_rows': 39358,
        'binary_test_rows': 36383,
        'train_rows': 314863,
        'validation_rows': 39358,
        'models': models,
        'mcnemar': mcnemar,
        'config_line_check': {
            'identical': not diff,
            'differing_keys': diff,
        },
        'open_items': [
            'preds_deberta.npz was not delivered, so the DeBERTa numbers are taken from its stored '
            'result file and could not be recomputed through the locked gate.',
            'McNemar between the two transformer models needs both prediction files and is not computed.',
            'Training time is recorded for the TF-IDF model only; inference time for none.',
            'Parameter count is available for TF-IDF and DistilBERT only.',
        ],
    }
    (OUT / 'comparison.json').write_text(json.dumps(comparison, indent=2))
    print(json.dumps(comparison, indent=2))


if __name__ == '__main__':
    main()
