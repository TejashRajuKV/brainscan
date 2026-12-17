"""API contract checks. Live inference requires the seven local release checkpoints."""
import base64
import csv
import io
import unittest
from unittest.mock import patch
import torch
import numpy as np
from backend.inference import combine, LABELS
from backend.reliability import decision, policy

from fastapi.testclient import TestClient
from PIL import Image

from backend.app import app, LIMIT, MODELS, ROOT, SAMPLE
from src.models.checkpoints import CHECKSUMS, DIRECTORY

client = TestClient(app)
headers = {"Content-Type": "image/jpeg"}


def post(path, data):
    return client.post('/api/' + path, content=data, headers=headers)


def test_summary():
    assert set(client.get('/api/results/summary').json()) == set(MODELS)
    assert client.get('/api/health').json()['status'] == 'ok'


def test_model_lab_uses_release_test_and_screening_results():
    response = client.get('/api/results/evaluation')
    assert response.status_code == 200
    report = response.json()
    assert set(report['models']) == set(MODELS)
    assert len(report['ensemble']['pair']) == 2
    for model in report['models'].values():
        assert sum(map(sum, model['confusion'])) == model['selective']['total'] == 408
        assert [row['label'] for row in model['per_class']] == list(LABELS)
        overlay = next(row['overlay'] for row in model['examples'] if row['overlay'])
        assert client.get(overlay).headers['content-type'] == 'image/png'


def test_validation():
    assert post('predict?model=invalid', b'x').status_code == 422
    assert post('compare', b'bad').status_code == 422
    assert post('compare', b'x' * (LIMIT + 1)).status_code == 413
    assert client.post('/api/compare', json={}).status_code == 415
    blank = io.BytesIO()
    Image.new('L', (224, 224)).save(blank, format='JPEG')
    assert post('compare', blank.getvalue()).status_code == 422


@unittest.skipUnless(SAMPLE.exists() and all((DIRECTORY / f).exists() for f in CHECKSUMS),
                     'Requires the test image and release checkpoints')
def test_live_comparison():
    data = SAMPLE.read_bytes()
    result = post('compare', data).json()
    rows = result['models']
    assert [row['id'] for row in rows] == list(MODELS)
    for row in rows:
        path = ROOT / 'results/predictions' / f"kaggle_{row['id']}_unique_clean_s42_f0.csv"
        with path.open() as stream:
            saved = next(r for r in csv.DictReader(stream) if r['image_id']=='kaggle_training_glioma_Tr-gl_1022')
        assert row['calibrated']
        if row['abstained']:
            assert row['overlay'] is None and row['label'] is None and row['probabilities'] is None
            continue
        assert row['label'] == LABELS[int(saved['pred'])]
        assert abs(sum(row['probabilities'].values()) - 1) < 1e-6
        assert row['confidence'] >= row['threshold']
        with Image.open(io.BytesIO(base64.b64decode(row['overlay']))) as im:
            assert im.size == (224, 224)
            im.verify()
    single = post('predict?model=cnn', data).json()['models'][0]
    assert single['probabilities'] == rows[0]['probabilities']


def test_profile_rejects_before_loading():
    buffer = io.BytesIO()
    grid = np.indices((224, 224)).sum(0) % 2
    Image.fromarray((grid * 255).astype('uint8')).save(buffer, format='PNG')
    with patch('backend.inference.load') as load:
        response = client.post('/api/compare', content=buffer.getvalue(), headers={'Content-Type':'image/png'})
        assert response.status_code == 422
        assert response.json()['detail']['reason'] == 'outside_profile'
        load.assert_not_called()


def test_uncertain_outputs_are_hidden():
    row, p = decision(torch.zeros(4), policy()['cnn'], LABELS)
    assert row['reason']=='low_confidence' and row['abstained']
    assert row['label'] is None and row['probabilities'] is None
    assert row['confidence']==.25
    assert p.sum()==1


def test_disagreement_and_consensus():
    a, b = torch.eye(4, dtype=torch.float64)[:2]
    row = combine([a]*4+[b]*3)
    assert row['reason']=='model_disagreement' and row['label'] is None
    assert row['agreement']==4
    accepted = combine([a]*7)
    assert accepted['label']==LABELS[0] and not accepted['abstained']


def test_scaling():
    scores=torch.tensor([4.,0.,1.,2.])
    row, p = decision(scores, {'temperature':2., 'threshold':.5}, LABELS)
    assert torch.allclose(p, (scores.double()/2).softmax(0))
    assert row['label']==LABELS[0] and row['confidence'] < scores.softmax(0).max()


def test_colour_and_transparency_are_screened():
    for color in [(255, 0, 0, 255), (1, 1, 1, 0)]:
        buf = io.BytesIO()
        Image.new('RGBA', (128, 128), color).save(buf, format='PNG')
        result = client.post('/api/compare', content=buf.getvalue(), headers={'Content-Type':'image/png'})
        assert result.status_code == 422
        assert result.json()['detail']['reason'] == 'outside_profile'


def test_foreground_matching():
    from backend.normalization import REFERENCE, normalize_foreground
    image = torch.tensor([[[0., 10., 30., 200.]]]) / 255
    original = image.clone()
    result = normalize_foreground(image) * 255
    mean, std = REFERENCE
    assert torch.allclose(result, torch.tensor([[[0., 10., mean - std, mean + std]]]))
    assert torch.equal(image, original)
    flat = torch.full_like(image, .5)
    assert torch.equal(normalize_foreground(flat), flat)


def test_zscore_screen_before_normalizing():
    buf = io.BytesIO()
    grid = np.indices((224, 224)).sum(0) % 2
    Image.fromarray((grid * 255).astype('uint8')).save(buf, format='PNG')
    with patch('backend.inference.normalize_foreground') as norm, patch('backend.inference.load') as load:
        for endpoint in ('compare?zscore=true', 'predict?model=cnn&zscore=true'):
            response = client.post('/api/' + endpoint, content=buf.getvalue(), headers={'Content-Type':'image/png'})
            assert response.status_code == 422
            assert response.json()['detail']['reason'] == 'outside_profile'
        norm.assert_not_called()
        load.assert_not_called()
    assert post('compare?zscore=unknown', buf.getvalue()).status_code == 422


@unittest.skipUnless(SAMPLE.exists() and all((DIRECTORY / f).exists() for f in CHECKSUMS),
                     'Requires the test image and release checkpoints')
def test_zscore_live_comparison():
    from backend.reliability import zscore_policy
    from backend.normalization import normalize_foreground
    from backend.inference import decode, load
    data = SAMPLE.read_bytes()
    plain = post('predict?model=cnn', data).json()
    assert plain['zscore'] is False
    with patch('backend.inference.normalize_foreground', wraps=normalize_foreground) as norm:
        result = post('compare?zscore=true', data).json()
        norm.assert_called_once()
    assert result['zscore'] is True and result['screen'] == 'passed'
    assert [r['id'] for r in result['models']] == list(MODELS)
    probs = []
    x = normalize_foreground(decode(data))
    for row in result['models']:
        name = row['id']
        net, transform, _ = load(name)
        with torch.no_grad():
            logits = net(transform(x).unsqueeze(0))[0]
        expected, p = decision(logits, zscore_policy()[name], LABELS)
        probs.append(p)
        for key in expected:
            assert row[key] == expected[key]
        if row['abstained']:
            assert row['overlay'] is None
    assert result['ensemble'] == combine(probs, zscore=True)
    single = post('predict?model=cnn&zscore=true', data).json()
    assert single['zscore'] and single['models'][0]['confidence'] == result['models'][0]['confidence']
    again = post('predict?model=cnn&zscore=false', data).json()
    assert again['models'][0]['confidence'] == plain['models'][0]['confidence']


def test_seed_pool_averages_probabilities_and_uses_all_gradients():
    from backend.inference import average_logits
    scores = [torch.tensor(v, requires_grad=True) for v in (
        [10., 0., 0., 0.], [0., 3., 0., 0.], [0., 3., 0., 0.])]
    logits = average_logits(scores)
    expected = sum(s.double().softmax(0) for s in scores) / 3
    assert torch.allclose(logits.exp(), expected)
    assert logits.argmax() == 1
    assert all(g.abs().sum() > 0 for g in torch.autograd.grad(logits[1], scores))


def test_all_seed_api_guards():
    data = SAMPLE.read_bytes()
    assert post('compare?all_seeds=true&zscore=true', data).status_code == 422
    with patch('backend.inference.load', side_effect=FileNotFoundError('missing')):
        result = post('predict?model=cnn&all_seeds=true', data)
        assert result.status_code == 503 and 'models' not in result.json()
    metrics = client.get('/api/results/summary?all_seeds=true').json()
    for name in MODELS:
        assert metrics[name]['n'] == 408
        assert metrics[name]['shown_correct'] <= metrics[name]['shown'] <= 408


def test_all_seed_live_comparison():
    from backend.inference import SEEDS, decode, load
    from backend.reliability import all_seed_policy
    from src.models.checkpoints import seed_checkpoint
    for model in MODELS:
        for seed in SEEDS[1:]:
            try:
                seed_checkpoint(model, seed)
            except FileNotFoundError:
                raise unittest.SkipTest('Requires the additional seed weights')
    data = SAMPLE.read_bytes()
    image = decode(data)
    result = post('compare?all_seeds=true', data).json()
    assert result['seeds'] == [42, 123, 2026]
    assert [r['id'] for r in result['models']] == list(MODELS)
    members = []
    for row in result['models']:
        name = row['id']
        with torch.no_grad():
            scores = []
            for seed in SEEDS:
                net, tx, _ = load(name, seed)
                scores.append(net(tx(image)[None])[0].double().softmax(0))
        expected, probs = decision((sum(scores) / 3).log(), all_seed_policy()[name], LABELS)
        assert row['label'] == expected['label']
        assert abs(row['confidence'] - expected['confidence']) < 1e-8
        if row['abstained']:
            assert row['overlay'] is None and row['probabilities'] is None
        elif row['overlay']:
            with Image.open(io.BytesIO(base64.b64decode(row['overlay']))) as im:
                assert im.size == (224, 224)
                im.verify()
        members.append(probs)
    assert any(r['overlay'] for r in result['models'])
    ensemble = combine(members, all_seeds=True)
    assert result['ensemble']['agreement'] == ensemble['agreement'] <= 7
    assert abs(result['ensemble']['confidence'] - ensemble['confidence']) < 1e-8
    single = post('predict?model=cnn&all_seeds=true', data).json()
    assert single['seeds'] == result['seeds']
    assert single['models'][0]['confidence'] == result['models'][0]['confidence']
