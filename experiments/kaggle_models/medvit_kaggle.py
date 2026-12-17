import os,sys,subprocess,csv,hashlib,time,shutil
from pathlib import Path
import torch
assert torch.cuda.is_available(), 'CUDA required'
print(torch.cuda.get_device_name(),flush=True)
out=Path('/kaggle/working')
repo=Path('/tmp/brainscan')
commit='5ddd3f95d1eb5844d73a99faf5d40faa461f9586'
subprocess.run(['git','clone','https://github.com/Janci-Kundana/brainscan.git',str(repo)],check=True)
os.chdir(repo)
subprocess.run(['git','checkout',commit],check=True)
sys.path.insert(0,str(repo))
raw=next(p.parent for p in Path('/kaggle/input').rglob('Training') if (p.parent/'Testing').is_dir())
Path('Kaggle_Dataset').symlink_to(raw,target_is_directory=True)
rows=list(csv.DictReader(open('data/manifests/dataset_manifest.csv')))
assert len(rows)==7200
for r in rows:
    image=Path(r['path'])
    assert hashlib.sha256(image.read_bytes()).hexdigest()==r['sha256'],str(image)
print('All 7200 hashes verified',flush=True)
subprocess.run([sys.executable,'-m','pip','install','-q','medcam==0.1.22','timm','pillow<13'],check=True)
from torch.utils.checkpoint import checkpoint
from src.models.medvit_v2 import KANLinear,DilatedNeighborhoodAttention2d as Attention
from src.training import train_kaggle_models as runner
from experiments.kaggle_models.run_kaggle_benchmark import aggregate_kaggle_metrics
original=KANLinear.forward
def part(self,x):
    if self.training and torch.is_grad_enabled():
        return checkpoint(original,self,x,use_reentrant=False,preserve_rng_state=False)
    return original(self,x)
def forward(self,x):
    size=max(1,1600000//x[0].numel())
    if len(x)<=size: return part(self,x)
    return torch.cat([part(self,b) for b in x.split(size)])
KANLinear.forward=forward
attention=Attention.forward
def low_memory_attention(self,x):
    if self.training and torch.is_grad_enabled():
        return checkpoint(attention,self,x,use_reentrant=False)
    return attention(self,x)
Attention.forward=low_memory_attention
base_epoch=runner.run_epoch
def progress(*args,**kwargs):
    start=time.time()
    result=base_epoch(*args,**kwargs)
    print('Pass seconds',round(time.time()-start,2),'loss',result[0],'F1',result[1],flush=True)
    return result
runner.run_epoch=progress
metrics=runner.train_and_evaluate_kaggle(config_path='configs/medvit_v2.yaml',seed=42,run_medcam=True,device_arg='cuda',checkpoint_dir=str(out/'checkpoints'),out_dir=str(out/'results'))
assert metrics['test_metrics']['n_samples']==408
aggregate_kaggle_metrics(out/'results/metrics',out/'results/tables/kaggle_models_summary.csv')
