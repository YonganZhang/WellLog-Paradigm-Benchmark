"""Run only the accepted frozen stage. Never schedule remotely from this worker."""
import time
started=time.monotonic()
from registry import *
import argparse,fcntl

def authorize(stage):
    reg=verify()
    identity=sha(ROOT/'freeze.json')
    check(stage in ('cpu','pilot','core','targets','length','sensitivity'),'stage')
    for sub in ('locks','results','runs','tmp'):
        (ROOT/sub).mkdir(exist_ok=True)
    check(not (ROOT/'HOLD').exists(),'held')
    return reg,identity

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',required=True)
    parser.add_argument('--resume',action='store_true',required=True)
    parser.add_argument('--seconds',type=int,required=True)
    args=parser.parse_args()
    reg,identity=authorize(args.stage)
    cpu=args.stage=='cpu'
    if cpu:
        import baseline
        items=list(reg['controls'].items())
    else:
        import torch,engine
        check(args.seconds>60 and torch.cuda.is_available(),'CUDA device required for neural training')
        items=[(k,r['config']) for k,r in reg['tasks'].items() if r['stage']==args.stage]
        items.sort(key=lambda item:(item[1]['model']!='Reformer',item[1]['fold'],item[1]['seed'],item[1]['model']))
    check(items,'empty stage')
    deadline=started+args.seconds-60
    for token,c in items:
        if time.monotonic()>deadline-10 or (ROOT/'HOLD').exists():
            break
        path=ROOT/'runs'/token
        with (ROOT/'locks'/token).open('a') as f:
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (path/'done.json').exists():
                d=read(path/'done.json')
                check(d['config']==c and d['identity']==identity and all(sha(path/k)==v for k,v in d['files'].items()),'existing run')
                continue
            path.mkdir(exist_ok=True)
            data={k:load(k,c['fold'],c['t'],c['target'],c['drop']) for k in ('train','val')}
            if cpu:
                baseline.run(c,data['train'],data['val'],path,identity)
            else:
                bind(path,reg['tasks'][token])
                if not engine.train(c,data,path,'cuda',identity,deadline):
                    break
            print('DONE',token,flush=True)
    print('WORKER_EXIT',args.stage,time.monotonic()-started,flush=True)
if __name__=='__main__':
    main()
