"""Fit compressed output weights to a teacher, using class probabilities as curvature weights."""
import numpy as np
from scipy.special import softmax
def prepare(x,t,y,temp=550,base=.1,supervise=.1):
 X=x.astype('d')/temp
 T=t.astype('d')/temp
 T-=T.mean(1,keepdims=True)
 p=softmax(T,1)
 D=-p[:,:,None]*p[:,None,:]
 D[:,np.arange(10),np.arange(10)]+=p+base/10
 # Solve Kullback-Leibler divergence locally around the teacher.
 m=X.shape[1]; n=len(x)
 G=np.zeros((10*m,10*m))
 b=np.zeros((m,10))
 for i in range(0,n,4000):
  a=X[i:i+4000]; d=D[i:i+4000]
  r=np.einsum('ijk,ik->ij',d,T[i:i+4000])
  r-=supervise*(p[i:i+4000]-np.eye(10)[y[i:i+4000]])
  b+=a.T@r
  g=d.reshape(len(d),100).T@(a[:,:,None]*a[:,None,:]).reshape(len(d),m*m)
  G+=g.reshape(10,10,m,m).transpose(2,0,3,1).reshape(10*m,10*m)
 return G,b.ravel()
def optimize(gram,rhs,q,reg=.005,keep=None,seed=100,iters=12):
 rng=np.random.default_rng(seed)
 if keep is None: keep=np.arange(len(rhs)//10)
 ii=(keep[:,None]*10+np.arange(10)).ravel()
 G=gram[np.ix_(ii,ii)].copy()
 G.flat[::len(G)+1]+=reg
 diag=G.diagonal()
 b=rhs[ii]/q
 r=np.linalg.solve(G,b)
 best=np.inf
 m=len(r)
 for t in range(iters):
  w=np.rint(r+(0 if t==0 else np.repeat(rng.random(m//10)-.5,10)))
  g=G@w-b
  for _ in range(250):
   a=np.abs(g)-.5*diag
   i=np.argmax(a)
   if a[i]<1e-8: break
   dt=np.rint(-g[i]/diag[i])
   g+=dt*G[i]; w[i]+=dt
  for _ in range(80):
   cost=np.concatenate([diag/2+g,diag/2-g])
   idx=np.argpartition(cost,70)[:70]
   cc=idx%m; sg=1-2*(idx//m)
   gain=G[cc[:,None],cc[None,:]]*sg[:,None]*sg+cost[idx,None]+cost[idx]
   a,c=divmod(gain.argmin(),len(cc))
   if gain[a,c]>=-1e-6:break
   for k in (a,c):
    w[cc[k]]+=sg[k]
    g+=sg[k]*G[cc[k]]
   for _ in range(8):
    aa=np.abs(g)-.5*diag
    i=np.argmax(aa)
    if aa[i]<1e-8:break
    dt=np.rint(-g[i]/diag[i])
    g+=dt*G[i]; w[i]+=dt
  f=(g-b)@w
  if f<best: best=f;answer=w.copy().reshape(-1,10)
 answer-=np.rint(answer.mean(1,keepdims=True))
 return answer.T
