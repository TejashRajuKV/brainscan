"""Evaluate the frozen policy through the API. No test data is used during fitting."""
import csv
import sys
import io
from PIL import Image
from pathlib import Path
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
import skimage
from backend.app import app, ROOT
from backend import inference
from backend.inference import LABELS, MODELS
from experiments.validation_logits import partition

OUT = ROOT / 'reports/prediction_audit'


def save(name, rows):
    with (OUT/name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def metrics(values):
    correct = np.array([r[0] for r in values])
    scores = np.array([r[1] for r in values])
    bins = np.minimum((scores * 15).astype(int), 14)
    ece = sum(abs((correct[bins == i] - scores[bins == i]).sum()) for i in range(15))/len(scores)
    return round(ece, 5), round(np.mean([r[2] for r in values]), 5)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    test = partition('test')
    assert len(test)==408
    results, controls = [], []
    raw, scaled = {}, {}
    # Observe internal scores for ECE including abstentions, without exposing them to the UI.
    original = inference.decision

    def record(logits, *args, **kwargs):
        row, probs = original(logits, *args, **kwargs)
        key = (*MODELS, 'ensemble')[len(raw)]
        raw[key] = logits.detach().double().softmax(0).numpy()
        scaled[key] = probs.numpy()
        return row, probs

    with TestClient(app) as client, patch.object(inference, 'decision', record):
        def post(path):
            return client.post('/api/compare', content=path.read_bytes(),
                               headers={'Content-Type': 'image/png' if path.suffix=='.png' else 'image/jpeg'})
        for path in sorted((Path(skimage.__file__).parent/'data').iterdir()):
            if path.suffix in ('.jpg','.png') and path.name!='phantom.png':
                with Image.open(path) as im:
                    gray = io.BytesIO()
                    im.convert('L').save(gray, format='PNG')
                for kind in ['original', 'grayscale']:
                    raw.clear()
                    scaled.clear()
                    resp = post(path) if kind == 'original' else client.post(
                        '/api/compare', content=gray.getvalue(), headers={'Content-Type':'image/png'})
                    assert resp.status_code in (200,422)
                    detail = resp.json().get('detail')
                    controls.append(dict(file=path.name, version=kind, screen='passed' if resp.is_success else
                                         detail['reason'] if isinstance(detail,dict) else 'invalid'))
        save('controls.csv', controls)
        print('Controls', len(controls), sum(r['screen']=='passed' for r in controls), flush=True)
        if sys.argv[1:] == ['--controls-only']:
            return
        for i, (path, truth) in enumerate(zip(test.paths, test.label_ids)):
            raw.clear()
            scaled.clear()
            response = post(ROOT / path)
            if response.status_code == 422:
                assert response.json()['detail']['reason']=='outside_profile' and not raw
                for name in (*MODELS,'ensemble'):
                    results.append(dict(path=path,model=name,truth=LABELS[truth],status='outside_profile'))
                continue
            response.raise_for_status()
            data=response.json()
            raw['ensemble'] = np.mean([raw[m] for m in MODELS],axis=0)
            for row in data['models']+[dict(data['ensemble'],id='ensemble')]:
                name=row['id']
                if row['abstained']:
                    assert row['label'] is None and row['probabilities'] is None and not row.get('overlay')
                else:
                    assert row['label']==LABELS[scaled[name].argmax()]
                r=dict(path=path,model=name,truth=LABELS[truth],status=row['reason'] or 'accepted',
                       prediction=row['label'],score=row['confidence'])
                for tag, p in [('before',raw[name]),('after',scaled[name])]:
                    r[tag]=(int(p.argmax()==truth),float(p.max()),float(-np.log(p[truth].clip(1e-15))))
                results.append(r)
            if i%50==0: print(i, flush=True)
    summary=[]
    for name in (*MODELS,'ensemble'):
        group=[r for r in results if r['model']==name]
        eligible=[r for r in group if r['status']!='outside_profile']
        accepted=[r for r in group if r['status']=='accepted']
        correct=sum(r['prediction']==r['truth'] for r in accepted)
        row=dict(model=name,total=len(group),screen_pass=len(eligible),accepted=len(accepted),
                 withheld=len(eligible)-len(accepted),correct=correct,wrong=len(accepted)-correct,
                 coverage=round(len(accepted)/len(group),5),accuracy_accepted=round(correct/len(accepted),5))
        for tag in ['before','after']:
            row['ece_'+tag],row['nll_'+tag]=metrics([r[tag] for r in eligible])
        print(row)
        summary.append(row)
    save('reliability_summary.csv',summary)
    save('screened_predictions.csv',[{k:r.get(k) for k in ('path','model','truth','status','prediction','score')} for r in results])


if __name__=='__main__':
    main()
