"""Small self-contained PyTorch inference source for a Philleo-993 derivative.
All numerical values are in the compressed source. This helper is build-only.
"""
import zopfli.gzip as gz

def compact(arrays,k='.006475',shifts=(-2,-1,0,1,2),width=10,order='cbhvwu',offset=None,letters='dlnmpolprmts'):
    """Flattened integer arrays ordered as B,V,C,W,U,H. Keep 6, 7 or 8 channels for H."""
    sizes=(8,216,8,72,192)
    values=[tuple(int(z) for z in (x.ravel() if hasattr(x,'ravel') else x)) for x in arrays]
    assert tuple(map(len,values[:5]))==sizes and len(values)==6
    m=len(values[-1])//width
    assert width in (9,10) and m in (36,42,48) and len(values[-1])==m*width
    names=dict(zip('bvcwuh',letters[:6]))
    B,V,C,W,U,H,K,I,X,J,F,_=letters
    d=dict(zip('bvcwuh',values))
    a=[x for c in order for x in d[c]]
    def blob_at(o):return bytes(x+o for x in a)
    if offset is None:
        for o in [110,108,109,107,106,105,104,96,79,71,63,*range(32-min(a),127-max(a))]:
            if 32<=min(a)+o and max(a)+o<=126 and 92 not in blob_at(o) and (39 not in blob_at(o) or 34 not in blob_at(o)):
                offset=o; break
        if offset is None: offset=71
    blob=blob_at(offset)
    lhs=','.join(names[z] for z in order)
    dims=','.join(str(len(d[z])) for z in order)
    q=tuple(shifts)
    assert q
    r=f' range({q[0]},{q[-1]+1})' if len(q)>2 and q==tuple(range(q[0],q[-1]+1)) else str(q).replace(' ','')
    gap=' ' if r.startswith(' ') else ''
    roll=f'{X}.roll(({I},{J}),(2,3))'
    product=f'(sum({F}({roll})for {I} in{r}{gap}for {J} in{r})@{H}.reshape(-1,{m}).T)'
    if width==9: product=f'pad({product},(0,1))'
    x=X if m==48 else f'{X}[:,:{m//6}]'
    s=f"""from torch.nn.functional import*
{lhs}=(Tensor([*{blob!r}])-{offset}).split(({dims}))
{K}=({U}.reshape(8,8,3)@{V}.reshape(8,3,9)).reshape(8,8,3,3)*{k}
def {F}({X}):
 {X}=relu(conv2d({X},{W}.reshape(8,1,3,3),{B}*.15962,1,1))
 for {I} in 1,1:
  for {I} in 1,1:{X}=relu({X}+conv2d({X},{K},{C}*.62967,1,1))
  {X}=max_pool2d({X},2)
 return avg_pool2d({x},(3,4),(2,3)).reshape(-1,{m})
def predict({X}):return {product}.argmax(1)"""
    return s.encode()

def compress(source):
    return min((gz.compress(source,numiterations=35,blocksplitting=b) for b in (True,False)),key=len)
