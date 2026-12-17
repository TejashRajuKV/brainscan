"""Run from Final Project with Python 3.11, pandas, scipy and scikit-learn. Requires a sibling BrainScan checkout. Fetches pinned public grouping tables if uncached."""
from pathlib import Path
import hashlib
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

here = Path(__file__).resolve().parents[1]
other = here.parent / 'BrainScan'
def read(root, filename):
    return pd.read_csv(root/'data/manifests'/filename).set_index('image_id')

a = read(here, 'dataset_manifest.csv')
b = read(other, 'dataset_manifest.csv').query("dataset=='kaggle'")
assert a.index.is_unique and b.index.is_unique and set(a.index)==set(b.index)
assert a[['sha256','label']].eq(b.loc[a.index,['sha256','label']]).all().all()
print('Identical manifest IDs, hashes and labels:',len(a))
fa = read(here,'splits_kaggle_unique_clean.csv').split
bs = read(other,'splits_kaggle_linked.csv').split
links = pd.read_csv(other/'data/manifests/overlap_kaggle_figshare.csv', dtype={'figshare_patient_id':str})
links['case'] = links.figshare_patient_id.str.replace(r'^(MR\d+)[A-Z]$',r'\1',regex=True)
def audit(tag, split, groups):
    frame = pd.DataFrame({'part':split, 'group':groups}).dropna()
    g = frame.groupby('group').part.agg(set)
    cross = g[g.map(len)>1]
    both = g[g.map(lambda x: {'test','train'} <= x)]
    ids = frame.index[(frame.part=='test') & frame.group.isin(both.index)]
    print(tag, 'groups, crossing, train-test groups, flagged test images',len(g),len(cross),len(both),ids.nunique())
    return set(ids)
for label,s in [('Final',fa),('BrainScan',bs)]:
    print(label,s.value_counts().to_dict(),a.loc[s[s=='test'].index].label.value_counts().to_dict())
    flagged=audit('orientation',s,a.group_id)
    for t in (0,2,4):
        l=links[links.phash_hamming_dist<=t].copy()
        l['part']=l.kaggle_image_id.map(s)
        audit('candidate case direct T'+str(t),l.part.set_axis(l.kaggle_image_id),l.case.set_axis(l.kaggle_image_id))
    if label=='BrainScan': bflag=flagged
    else: aflag=set(l.loc[(l.part=='test') & l.case.isin(l.loc[l.part=='train','case']),'kaggle_image_id'])
test=fa[fa=='test'].index
common=test.intersection(bs[bs=='test'].index)
print('shared test',len(common),a.loc[common].label.value_counts().to_dict(),'excluding either flag',len(set(common)-aflag-bflag))
names=['glioma','meningioma','notumor','pituitary']
models={}
for path in sorted((here/'results/predictions').glob('kaggle_*.csv')):
    name=path.name.split('_unique_clean')[0][7:]
    d=pd.read_csv(path).set_index('image_id').loc[test]
    assert d.true.map(dict(enumerate(names))).eq(a.loc[test].label).all()
    models[name]=d
    print(name, int(d.pred.eq(d.true).sum()),round(f1_score(d.true,d.pred,average='macro'),5))
    report=other/f'reports/checkpoint_verification/kaggle_{name}.csv'
    if report.exists():
        r=pd.read_csv(report).set_index('image_id')
        assert set(r.index)==set(bs[bs=='test'].index) and r.true.eq(a.loc[r.index].label).all()
        ok=r.true.eq(r.pred)
        print('BrainScan',ok.sum(),len(r),'flagged',ok.loc[list(bflag)].sum(),len(bflag),'remaining',ok.drop(list(bflag)).mean())
        print('shared correct Final vs BrainScan',d.loc[common].pred.eq(d.loc[common].true).sum(),ok.loc[common].sum())
m=models['mobilenetv2']
print('MobileNetV2 confusion',confusion_matrix(m.true,m.pred))
print('MobileNetV2 linked vs remaining',m.loc[list(aflag)].pred.eq(m.loc[list(aflag)].true).mean(),m.drop(list(aflag)).pred.eq(m.drop(list(aflag)).true).mean())
for key in ['convnextv2_tiny','mobilenetv4_conv_medium','dinov3_convnext_tiny']:
    u=m.pred.eq(m.true)
    v=models[key].pred.eq(m.true)
    print('Only MobileNetV2 vs only',key,(u&~v).sum(),(~u&v).sum(),binomtest(int((u&~v).sum()),int((u!=v).sum())).pvalue)
stats=read(here,'image_stats.csv')
train=fa[fa=='train'].index
for cols in [['width','height','file_size'],['width','height','file_size','border_mean','border_std','pixel_mean','pixel_std']]:
    clf=RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=1)
    clf.fit(stats.loc[train,cols],a.loc[train,'label'])
    pred=clf.predict(stats.loc[test,cols])
    print(cols,accuracy_score(a.loc[test,'label'],pred),f1_score(a.loc[test,'label'],pred,average='macro'))

# Independent, version-pinned grouping sensitivity analysis. Only aggregate outputs are printed.
from PIL import Image
from urllib.request import urlopen
import io
url='https://raw.githubusercontent.com/linhduongtuan/brain-tumor-qml/9add2665ec28e297faca67fd3ade0465b2f503b9/results/revision/'
def external(file, sha):
    p=here/'.venv/audit'/file
    raw=p.read_bytes() if p.exists() else urlopen(url+file,timeout=45).read()
    assert hashlib.sha256(raw).hexdigest()==sha
    df=pd.read_csv(io.BytesIO(raw),dtype={'fs_pid':str})
    df['path']=df.path.str.replace('dataset/','Kaggle_Dataset/',regex=False)
    assert df.path.is_unique and set(df.path)==set(a.path)
    df=df.set_index('path').loc[a.path]
    df.index=a.index
    return df

rev=external('splits_v2.csv','4058529cb4c856a0814bdb9a3366a5db9274129510d529288d9482326ab01532')
manifest=external('manifest.csv','8c84fa6fa84753b8cf42b21af40b5d6f6744708c979eb0573f218c7fb4b8da4b')
assert rev.label.eq(a.label).all()
matches=0
for i,path in a.path.items():
    raw=(here/path).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==a.at[i,'sha256'] and len(raw)==manifest.at[i,'bytes']
    with Image.open(io.BytesIO(raw)) as im:
        matches+=hashlib.md5(im.convert('L').tobytes()).hexdigest()==manifest.at[i,'pixel_md5']
print('Independent grayscale MD5 matches',matches)
retained=[]
for tag,s in [('Final',fa),('BrainScan',bs)]:
    print(tag)
    subset=rev.loc[s.index]
    print('test mapped',subset.loc[s=='test'].fs_pid.notna().sum())
    for col in ['group2','fs_pid','pgroup']:
        flags=audit(col,s,subset[col])
    keep=s[s=='test'].index.difference(list(flags))
    retained.append(keep)
    print('retained',len(keep),a.loc[keep].label.value_counts().to_dict())
    for name,d in models.items():
        if tag=='BrainScan':
            f=other/f'reports/checkpoint_verification/kaggle_{name}.csv'
            if not f.exists(): continue
            d=pd.read_csv(f).set_index('image_id')
        z=d.loc[keep]
        print(name,len(z),sum(z.true==z.pred),round(accuracy_score(z.true,z.pred),4), round(f1_score(z.true,z.pred,average='macro'),4))
print('Retained shared',len(retained[0].intersection(retained[1])))
for title,s in [('Final',fa),('BrainScan',bs)]:
    te=s[s=='test'].index
    tr=s[s=='train'].index
    dup=rev.loc[te,'group2'].isin(rev.loc[tr,'group2'])
    patient=rev.loc[te,'fs_pid'].isin(rev.loc[tr,'fs_pid'].dropna())
    agg=rev.loc[te,'pgroup'].isin(rev.loc[tr,'pgroup'])
    unlinked=~rev.loc[te,'pgroup'].isin(rev.loc[s[s!='test'].index,'pgroup'])
    print(title,'dup, additional patient, indirect, neither train nor val links',dup.sum(),(patient&~dup).sum(),(agg&~patient&~dup).sum(),unlinked.sum())
    print(pd.crosstab(rev.loc[te,'label'],agg))
