"""Reference weights, activations and least-squares fitting for nano."""
import argparse
import ast
import gzip
import hashlib
import itertools
import os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import torch as T
import torch.nn.functional as F
import zopfli.gzip as gz

ROOT = Path(__file__).resolve().parent
T.set_num_threads(1)
original = (ROOT / 'philleo993.py.gz').read_bytes()
assert hashlib.sha256(original).hexdigest() == '924fc897db1f4faa0e29b2cde0b1d87b280575fc64e40818156dda36395f0b86'
raw_source = gzip.decompress(original)
P = np.frombuffer(ast.literal_eval(raw_source.splitlines()[0][2:].decode()),'B').astype('f') - 71
Z,V,H,W,B,U,C = np.split(P,np.cumsum([10,216,480,72,8,192]))

def descriptors(x,params,offsets,bs=256):
 z,v,h,w,b,u,c=[T.from_numpy(np.ascontiguousarray(q,dtype='f')) for q in params]
 k=(u.view(8,8,3)@v.view(8,3,9)).view(8,8,3,3)
 k=k.contiguous(memory_format=T.channels_last)
 w=w.view(8,1,3,3).contiguous(memory_format=T.channels_last)
 inner=np.zeros((len(offsets),len(x),48),np.float32)
 for i in range(0,len(x),bs):
  for j,offset in enumerate(offsets):
   a=x[i:i+bs].roll(offset,(2,3)).contiguous(memory_format=T.channels_last)
   a=F.conv2d(a,w,b,1,1).relu_()
   for _ in range(2):
    for _ in range(2):
     a.add_(F.conv2d(a,k,c,1,1)).relu_()
    a=F.max_pool2d(a,2)
   inner[j,i:i+bs]=F.avg_pool2d(a,(3,4),(2,3)).reshape(len(a),48).numpy()
 return inner

def params(du=1,dv=1):
 return [Z*32.493,np.rint(V/dv)*(.079368*dv),H,W,B*.15962,np.rint(U/du)*(.0407925*du),C*.62967]

# Fit integers to the reference logits. Refine them individually, then in pairs.
def recode(f,t,q,seed=12,alpha=.0,bs=8):
 rng=np.random.default_rng(seed)
 X=np.column_stack([f,np.full(len(f),bs)])
 b=X.T@t/q
 G=X.T@X
 G+=np.eye(49)*np.mean(np.diag(G))*alpha
 w=np.rint(np.linalg.solve(G,b))
 err=G@w-b
 for j in range(12):
  edits=0
  for i in rng.permutation(49):
   delta=np.rint(-err[i]/G[i,i]); w[i]+=delta
   err+=G[:,i:i+1]*delta
   edits+=abs(delta).sum()
  if not edits: break
 moves=np.r_[np.eye(49),-np.eye(49)]
 GG=moves@G@moves.T
 GD=GG.diagonal()/2
 for j in range(60):
  cost=moves@err+GD[:,None]
  joint=(cost[:,None,:]+cost[None,:,:]+GG[:,:,None]).reshape(-1,10)
  choice=joint.argmin(0)
  a,c=np.divmod(choice,len(moves))
  edits=(moves[a]+moves[c]).T
  edits[:,joint[choice,np.arange(10)]>=-.001]=0
  if not edits.any():break
  w+=edits
  err+=G@edits
 return np.r_[w[:48].T.flatten(),w[48]]

