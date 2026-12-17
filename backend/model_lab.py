"""Model Lab views of the published Kaggle benchmark and reliability audit."""
import csv
from functools import lru_cache
import json
from pathlib import Path, PurePosixPath

from backend.inference import LABELS


def read_rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


@lru_cache(maxsize=1)
def published_runs(root, models):
    results = root / 'results'
    audit = root / 'reports/prediction_audit'
    reliability = {row['model']: row for row in read_rows(audit / 'reliability_summary.csv')}
    outcomes = {(row['model'], row['path']): row['status']
                for row in read_rows(audit / 'screened_predictions.csv')}
    dataset_paths = {row['image_id']: row['path'] for row in read_rows(root / 'data/manifests/dataset_manifest.csv')}
    runs = {}
    for model in models:
        run = f'kaggle_{model}_unique_clean_s42_f0'
        receipt = json.loads((results / 'metrics' / f'{run}.json').read_text(encoding='utf-8'))
        if tuple(receipt['class_names']) != LABELS:
            raise ValueError(f'Unexpected class order in {run}')
        metrics = receipt['test_metrics']
        rows = read_rows(results / 'predictions' / f'{run}.csv')
        overlays = {}
        for case in receipt.get('medcam_overlays', []):
            filename = PurePosixPath(case['overlay_path'].replace(chr(92), '/')).name
            if (results / 'figures/medcam' / run / filename).is_file():
                overlays[(case['image_id'], case['true_label'], case['pred_label'])] = f'/medcam/{run}/{filename}'
        cells = {}
        for row in rows:
            true = LABELS[int(row['true'])]
            predicted = LABELS[int(row['pred'])]
            image_id = row['image_id']
            case = {
                'id': image_id, 'true': true, 'predicted': predicted,
                'confidence': float(row[f'prob_{predicted}']),
                'status': outcomes.get((model, dataset_paths[image_id])),
                'overlay': overlays.get((image_id, true, predicted)),
            }
            cells.setdefault((true, predicted), []).append(case)
        examples = [case for group in cells.values() for case in sorted(
            group, key=lambda case: (case['overlay'] is None, -case['confidence'])
        )[:5]]
        status = reliability[model]
        runs[model] = {
            'accuracy': metrics['accuracy'], 'macro_f1': metrics['macro_f1'],
            'confusion': metrics['confusion_matrix_counts'],
            'per_class': [{'label': name, **metrics['per_class'][name]} for name in LABELS],
            'examples': examples,
            'selective': {
                'total': int(status['total']), 'answered': int(status['accepted']),
                'coverage': float(status['coverage']),
                'accepted_accuracy': float(status['accuracy_accepted']),
                'screen_rejected': int(status['total']) - int(status['screen_pass']),
            },
        }
    return runs


def release_evaluation(root: Path, models, policy):
    runs = {
        model: {**run, 'threshold': policy[model]['threshold']}
        for model, run in published_runs(root, tuple(models)).items()
    }
    pair_path = root / 'results/tables/kaggle_model_lab_pair.json'
    pair = json.loads(pair_path.read_text(encoding='utf-8')) if pair_path.exists() else None
    ensemble = None
    split_hashes = json.loads((root / 'data/manifests/splits_kaggle_clean_hashes.json').read_text())
    if (pair and pair['split_sha256'] == split_hashes['splits_kaggle_unique_clean.csv']
            and pair['checkpoint_sha256'] and all(
        policy['checkpoints'].get(filename) == digest
        for filename, digest in pair['checkpoint_sha256'].items()
    )):
        ensemble = pair['test']
    return {'labels': LABELS, 'models': runs, 'release': True, 'ensemble': ensemble}
