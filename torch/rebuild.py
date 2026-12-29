"""Reproduce the CPU models. The source of all examples is the MNIST training set."""
import ast, gzip, hashlib, argparse
from refit import np, T, ROOT, Path, U, V, B, C, W, H, Z, descriptors, params, recode
from compact import compact, compress
from solver import prepare, optimize
import zopfli.gzip as gz

def reference(n, shifts):
    w = H.reshape(10,48)
    if n==9:
        w=w[:-1]-w[-1]
    z=(Z-(Z[-1] if n==9 else 0))[:n]
    s=compact([B,V,C,W,U,w],'.0032376',shifts,n,offset=71).decode()
    data=literal(s)
    full=bytes((z+71).astype('B'))+data
    s=s.replace(repr(data),repr(full)).replace('import*\n','import*\nz,')
    s=s.replace('split((',f'split(({n},')
    s=s.replace('.reshape(-1,48).T)',f'.reshape(-1,48).T+z*{round(32.493*len(shifts)**2,2)})')
    return s.encode()

def literal(s):
    return next(x.value for x in ast.walk(ast.parse(s))
                if isinstance(x,ast.Constant) and isinstance(x.value,bytes))

def report():
    print('model  gzip  parameters  source_without_codes  gzip_without_codes')
    for f in sorted(ROOT.glob('*.py.gz')):
        s=gzip.decompress(f.read_bytes())
        blob=literal(s)
        assert s.count(blob)==1
        stripped=s.replace(blob,b'')
        print(f.name,f.stat().st_size,len(blob),len(stripped),len(gz.compress(stripped,numiterations=15)))

def integer_head(x,target,y,setting,q,drop):
    # Temperature, probability floor, target label contribution, ridge penalty.
    configs={0:(600,.16,.08,.008),1:(480,.08,.08,.002),
             2:(500,.05,0,.001),5:(320,.01,.03,.008)}
    temp,base,mix,reg=configs[setting]
    g,b=prepare(x,target,y,temp,base,mix)
    keep=np.array([k for k in range(48) if k//6!=drop])
    return optimize(g,b,q,reg,keep,iters=10)

def build(mnist,out):
    out.mkdir(exist_ok=True,parents=True)
    def save(name,s):
        f=name+'.py.gz'
        data=compress(s)
        (out/f).write_bytes(data)
        assert data==(ROOT/f).read_bytes(), 'Different output for '+name
        print(f,len(data),'bytes, exact match',flush=True)
    wide=range(-2,3)
    corners=(-2,-1,1,2)
    save('anchor',reference(9,wide))
    save('edge',reference(10,corners))
    with np.load(mnist,allow_pickle=False) as ds:
        x=T.from_numpy(ds['x_train'][:50000]).float()[:,None]/255
        y=ds['y_train'][:50000]
    x=x.contiguous(memory_format=T.channels_last)
    shifts=[(0,0),(1,0),(0,1),(1,1)]
    a=descriptors(x,params(),shifts)
    f=a.mean(0)
    target=f@H.reshape(10,48).T+32.493*Z
    print('Teacher ready',flush=True)
    student=descriptors(x,params(2),[(0,0),(0,1),(1,0),(1,1)]).mean(0)
    print('Quantized features ready',flush=True)

    def emit(name,head,coarse=True,shift=wide,rounded=False,**kw):
        # The fifth output channel moves to the end. Its internal filters are
        # retained, but its six spatial features no longer feed the classifier.
        order=[0,1,2,3,5,6,7,4] if head.size==420 else list(range(8))
        u=np.rint(U/2) if coarse else U
        arr=[B[order],V.reshape(8,27)[order],C[order],W.reshape(8,9)[order],
             u.reshape(8,8,3)[order][:,order,:],head]
        s=compact(arr,'.006475' if coarse else '.0032376',shift,**kw)
        if rounded:
            s=s.replace(b'.15962',b'.16').replace(b'.62967',b'.63')
        save(name,s)

    # Keep the summation order of the older micro786 for this exact refit.
    old=(a[0]+a[1:].sum(0))*.25@H.reshape(10,48).T+32.493*Z
    old-=old.mean(1,keepdims=True)
    head=recode(student,old,4.,102,.002,0)[:480]
    emit('tiny',head,rounded=True)
    emit('nano',head,rounded=True,order='uwcbvh',offset=108,letters='dpirlnonmltw')
    emit('detail',integer_head(f,target,y,0,1.5,-1),False,corners)
    emit('focus',integer_head(student,target,y,2,1.5,-1),True,corners)
    emit('speed',integer_head(student,target,y,1,1.5,-1),True,(-1,0,2))
    emit('slim',integer_head(student,target,y,1,2.,4),True,corners)
    emit('sharp',integer_head(student,target,y,0,3.,-1),rounded=True)
    emit('mini',integer_head(student,target,y,5,3.5,4),rounded=True)
    head=integer_head(student,target,y,0,3.,4)
    emit('prune',head,rounded=True)
    emit('lite',head,rounded=True,order='vucbwh',offset=109,letters='dlnmiolrpmts')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mnist',type=Path,nargs='?')
    parser.add_argument('--out',type=Path,default=Path('reproduced'))
    args=parser.parse_args()
    if args.mnist: build(args.mnist,args.out)
    else: report()
