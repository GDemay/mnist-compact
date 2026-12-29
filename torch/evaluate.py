"""Run an included gzip file on MNIST or additional QMNIST samples."""
import argparse
import gzip
import hashlib
from pathlib import Path
import time
import sys
import torch
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'native'))
from check import get
torch.set_num_threads(1)
def load(name):
    files={s.split()[1]:s.split()[0] for s in (ROOT/'SHA256SUMS').read_text().splitlines()}
    data=(ROOT/name).read_bytes()
    if hashlib.sha256(data).hexdigest()!=files[name]:
        raise ValueError(f'Checksum failed for {name}')
    code=gzip.decompress(data)
    scope={}
    exec(compile(code,name,'exec'),scope)
    return scope['predict'],len(data),len(code)

def dataset(data,q):
    data.mkdir(parents=True,exist_ok=True)
    if q:
        images=gzip.decompress(get(data,'qmnist-test-images-idx3-ubyte.gz').read_bytes())
        labels=gzip.decompress(get(data,'qmnist-test-labels-idx2-int.gz').read_bytes())
        x=np.frombuffer(images,'B',offset=16).reshape(60000,28,28)[10000:].copy()
        y=np.frombuffer(labels,'>i4',offset=12).reshape(60000,8)[10000:,0].copy()
    else:
        with np.load(get(data,'mnist.npz'),allow_pickle=False) as ds:
            x,y=ds['x_test'],ds['y_test']
    return torch.from_numpy(x).float()[:,None]/255,y

@torch.inference_mode()
def evaluate(path,data,q=False):
    x,y=dataset(data,q)
    predict,size,raw=load(path)
    predict(torch.zeros(8,1,28,28))
    start=time.perf_counter()
    out=torch.cat([predict(b) for b in x.split(256)]).numpy()
    elapsed=time.perf_counter()-start
    assert out.shape==y.shape and np.all((0<=out)&(out<=9))
    hits=int((out==y).sum())
    print(path,size,'bytes compressed',raw,'raw source bytes',torch.__version__,flush=True)
    print('QMNIST extra' if q else 'MNIST',f'{hits}/{len(y)} = {hits/len(y):.3%}, {len(y)-hits} errors, {elapsed:.3f}s',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=sorted(p.name for p in ROOT.glob('*.py.gz')))
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--extra',action='store_true')
    args=parser.parse_args()
    evaluate(args.model,args.data,args.extra)
