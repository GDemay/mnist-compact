"""Optional parallel evaluation of all QMNIST extras in contiguous blocks."""
from evaluate import ROOT, dataset, load, argparse, torch
import numpy as np
from pathlib import Path
import subprocess as sp, sys

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=sorted(f.name for f in ROOT.glob('*.py.gz')))
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--block',type=int)
    args=parser.parse_args()
    if args.jobs<1 or args.jobs>16:
        parser.error('Choose 1 to 16 jobs')
    if args.block is None:
        dataset(args.data,True)
        children=[sp.Popen([sys.executable,'-B',__file__,args.model,'--data',str(args.data),'--jobs',str(args.jobs),'--block',str(i)],stdout=sp.PIPE) for i in range(args.jobs)]
        results=[p.communicate()[0].decode().split() for p in children]
        if any(p.returncode for p in children):
            raise RuntimeError('Worker failed')
        correct=sum(int(row[0]) for row in results)
        count=sum(int(row[1]) for row in results)
        assert count==50000
        print(args.model,'QMNIST extra',f'{correct}/{count} = {correct/count:.3%}')
    else:
        x,y=dataset(args.data,True)
        lo,hi=[len(y)*k//args.jobs for k in (args.block,args.block+1)]
        predict,_,_=load(args.model)
        with torch.inference_mode():
            out=torch.cat([predict(b) for b in x[lo:hi].contiguous(memory_format=torch.channels_last).split(256)]).numpy()
        assert len(out)==hi-lo and np.all((0<=out)&(out<=9))
        print(int((out==y[lo:hi]).sum()),hi-lo)
if __name__=='__main__':
    main()
