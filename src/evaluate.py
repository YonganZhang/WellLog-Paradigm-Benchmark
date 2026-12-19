"""Read-only scoring of completed validation receipts, with no training imports."""
from contract import *
import pandas as pd
from registry import verify,label,canonical_sha
from functools import lru_cache

@lru_cache(maxsize=3)
def pair(fold,t,target,drop):
    return [load(k,fold,t,target,drop) for k in ('train','val')]

def audit(path,c,identity,batches):
    train,val=batches
    r=read(path/'done.json')
    check(r['identity']==identity and r['config']==c and r['split']=='val','binding')
    check(all(sha(path/f)==h for f,h in r['files'].items()),'bad digest')
    expected={'point'} if c['arm']=='point' else ({'terminal','center','overlap'} if c['arm'] in DENSE else {select(c['arm'])})
    check(set(r['metrics'])==expected,'missing readout')
    if c['epochs']:
        h=read(path/'history.json')
        check(1<=len(h)==r['epochs']<=c['epochs'],'history length')
        for epoch,z in enumerate(h,1):
            ids,order=schedule(train,c['arm'],c['seed'],epoch,c['stride'])
            chunks=np.split(order,np.arange(c['batch'],len(order),c['batch']))
            plan=receipt(ids,order,chunks,c['batch'])
            check(all(z[k]==v for k,v in plan.items()) and epoch==z['epoch'],'coverage')
            check(z['score']==z['views'][select(c['arm'])],'selection')
            best=min(h[:epoch],key=lambda q:q['score'])
            stop=epoch==c['epochs'] or (epoch>=c['minimum'] and epoch-best['epoch']>=c['patience'])
            check(stop==(epoch==len(h)),'early stop')
        check(best['epoch']==r['best'] and sum(z['steps'] for z in h)==r['steps'],'checkpoint')
        check(abs(best['score']-r['metrics'][c['select']]['well'])<1e-7,'replay')
    else:
        check(len(train['points'])==r['train_points'],'baseline support')
        check(min(z['score']['well'] for z in read(path/'trials.json'))==r['metrics']['point']['well'],'tree grid')
    rows=[]
    with np.load(path/'predictions.npz',allow_pickle=False) as a:
        p=val['points']
        check(set(a.files)==expected|{'source'} and np.array_equal(a['source'],val['id'][p]),'point drift')
        for mode in sorted(expected):
            metric=scores(val,a[mode])
            check(metric==r['metrics'][mode],'metric drift')
            for well,rmse in metric['by_well'].items():
                rows.append(dict(token=path.name,model=c['model'],fold=c['fold'],seed=c['seed'],target=c['target'],
                    arm=c['arm'],context=c.get('mode','sequence' if c['model']!='SwiGLU' else 'point'),
                    readout=mode,well=int(well),rmse=rmse,point_sha=digest(a['source']),identity=identity))
    return rows

def export(rows,p):
    frame=pd.DataFrame(rows)
    frame.to_csv(p,index=False,float_format='%.17g')
    back=pd.read_csv(p,float_precision='round_trip')
    pd.testing.assert_frame_equal(frame,back,check_exact=True)
    return len(back)

def stage(which):
    reg=verify()
    ident=sha(ROOT/'freeze.json')
    todo={k:x['config'] for k,x in reg['tasks'].items() if x['stage']==which}
    if which=='cpu':
        todo=reg['controls']
    check(todo,'stage')
    rows=[]
    for token,c in todo.items():
        path=ROOT/'runs'/token
        if which!='cpu':
            check(label(c)==token,'label drift')
            check(read(path/'judgment.json')==reg['tasks'][token]['card'],'card')
            check(read(path/'structure_gate.json')['config_sha256']==canonical_sha(c),'config drift')
            check('5080' in read(path/'done.json')['device'],'unregistered accelerator')
        rows+=audit(path,c,ident,pair(c['fold'],c['t'],c['target'],c['drop']))
    file=ROOT/'results'/(which+'.csv')
    n=export(rows,file)
    write(file.with_suffix('.json'),dict(identity=ident,stage=which,rows=n,runs=len(todo),sha256=sha(file)))
    print(which,len(todo),n,sha(file))

if __name__=='__main__':
    stage(sys.argv[1])
