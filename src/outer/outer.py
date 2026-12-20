"""Frozen FORCE outer evaluator. Does not call fit(), training or early stopping."""
import os, sys, time, pickle
from pathlib import Path
from functools import lru_cache
HERE=Path(__file__).resolve().parent
V=Path(os.getenv('FORCE_SOURCE',HERE.parent))
OUT=Path(os.getenv('OUTER_DIR',HERE/'work'))
sys.path.insert(0,str(V))
from contract import (np,sha,read,write,check,CACHE,load,layout,names,FIVE,ARMS,DENSE,views,FEATURES)
from loader import load_fold
from controls import design
os.environ.update(XDG_CACHE_HOME=str(OUT/'tmp'),MPLCONFIGDIR=str(OUT/'tmp/mpl'))
for part in ['pred','cache','tmp','logs']:
    (OUT/part).mkdir(parents=True,exist_ok=True)
FREEZE=V/'freeze.json'
ID=sha(FREEZE)
reg=read(FREEZE)
jobs={k:v['config'] for k,v in reg['tasks'].items() if v['stage'] in ('core','pilot','targets')}
cpu=reg['controls']
alljobs={**jobs,**cpu}
check(len(jobs)==540 and len(cpu)==55,'registry size')
def src(token):
    return V/'runs'/token
def dest(token):
    return OUT/'pred'/(token+'.npz')
def audit():
    import pandas as pd
    for file in ['model.py','encoders.py','controls.py','contract.py','baseline.py','engine.py']:
        check(sha(V/file)==reg['files'][file],file)
    check(sha(CACHE/'folds.json')==reg['files']['cache/folds.json'],'folds')
    meta=read(CACHE/'folds.json')
    raw=CACHE.parent/'raw/train.csv'
    check(sha(raw)==meta['source']['sha256']['train.csv'],'raw csv')
    check(sha(CACHE/'partitions.npz')==meta['partitions_sha256'],'partition')
    with np.load(CACHE/'partitions.npz') as z:
        ix=pd.DataFrame(dict(z))
    lith='FORCE_2020_LITHOFACIES_LITHOLOGY'
    fields=['RHOB',*FEATURES]
    frame=pd.read_csv(raw,sep=';',usecols=['WELL','DEPTH_MD',lith,*fields]).iloc[ix.source_id].reset_index(drop=True)
    check(ix.source_id.is_unique and ix.well_id.nunique()==frame.WELL.nunique()==18,'support')
    check((ix.val_fold==(ix.test_fold-1)%5).all(),'rotation')
    for c in fields:
        frame.loc[~frame[c].between(*meta['bounds'][c]),c]=np.nan
    check(frame.RHOB.notna().all(),'RHOB')
    edges=(frame.WELL.ne(frame.WELL.shift()) | ((frame.DEPTH_MD.diff()-.152).abs()>.001))
    check(np.array_equal(edges,np.r_[True,np.diff(ix.segment)!=0]),'gaps')
    receipt=[]
    for f,info in enumerate(meta['folds']):
        check(fields==info['scaler']['order'],'order')
        tr=(ix.test_fold!=f)&(ix.val_fold!=f)
        mean=frame.loc[tr,fields].mean().to_numpy()
        sd=frame.loc[tr,fields].std(ddof=0).to_numpy()
        for split,mask in [('train',tr),('val',ix.val_fold==f),('test',ix.test_fold==f)]:
            q=ix[mask]; g=frame[mask]
            check(set(q.well_id)==set(info[split]['ids']) and set(g.WELL)==set(info[split]['wells']),'split')
            if split!='test':
                b=load_fold(f,split)
                np.testing.assert_array_equal(b['source_id'],q.source_id)
                np.testing.assert_array_equal(b['well_id'],q.well_id)
                np.testing.assert_allclose(mean,b['mean'],rtol=1e-12)
                np.testing.assert_allclose(sd,b['scale'],rtol=1e-12)
                mu,sigma=b['mean'],b['scale']
                np.testing.assert_array_equal(mu,info['scaler']['mean'])
                np.testing.assert_array_equal(sigma,info['scaler']['scale'])
            z=(g[fields].to_numpy()-mu)/sigma
            active=np.isfinite(z)
            x=np.where(active,z,0.).astype('float32')
            if split!='test':
                np.testing.assert_array_equal(x[:,1:],b['x'])
                np.testing.assert_array_equal(active[:,1:],b['active'])
                np.testing.assert_array_equal(x[:,0],b['y'])
                continue
            path=OUT/'cache'/f'test-{f}.npz'
            np.savez(path,x=x,active=active,well=q.well_id.values,segment=q.segment.values,
                     id=q.source_id.values,mean=mu,scale=sigma,depth=g.DEPTH_MD.values,
                     lith=g[lith].to_numpy(int),physical=g[fields].to_numpy(),wellname=g.WELL.to_numpy(str))
            print(f,'outer',sorted(q.well_id.unique().tolist()),len(q),sorted(g[lith].unique().tolist()),flush=True)
    for k,c in alljobs.items():
        path=src(k);d=read(path/'done.json')
        check(d['config']==c and d['split']=='val' and d['identity']==ID and not c['allow_test'],k)
        fn='best.pt' if k in jobs else 'model.pkl'
        check(sha(path/fn)==d['files'][fn],k)
        if k in jobs:
            check(sha(path/'history.json')==d['files']['history.json'],k)
            h=read(path/'history.json')
            check(h[d['best']-1]['score']==min(i['score'] for i in h),k)
        else:
            check(sha(path/'trials.json')==d['files']['trials.json'],k)
            check(min(i['score']['well'] for i in read(path/'trials.json'))==d['metrics']['point']['well'],k)
        receipt.append(dict(token=k,sha256=d['files'][fn],fold=c['fold'],selection=d.get('best','val_min')))
    pd.DataFrame(receipt).to_csv(OUT/'checkpoint_audit.csv',index=False)
    write(OUT/'seal.json',dict(frozen=ID,raw=sha(raw),partition=meta['partitions_sha256'],audit=sha(OUT/'checkpoint_audit.csv'),
            cache=[sha(OUT/'cache'/f'test-{f}.npz') for f in range(5)]))
    print('AUDIT OK',len(receipt))
@lru_cache(4)
def batch(f,target):
    p=OUT/'cache'/f'test-{f}.npz'
    seal=read(OUT/'seal.json')
    check(seal['frozen']==ID and seal['cache'][f]==sha(p),'cache drift')
    with np.load(p) as a: r=dict(a)
    fields=('RHOB',*FEATURES); j=fields.index(target); cols=names(target)
    ind=[fields.index(c) for c in cols]
    s,q=layout(r['segment'],128)
    q=q[r['active'][q,j]]
    check(len(np.unique(r['well'][q]))==len(np.unique(r['well'])),'coverage')
    return dict(x=r['x'][:,ind].copy(),active=r['active'][:,ind].copy(),well=r['well'],segment=r['segment'],
                names=cols,mean=r['mean'][j],scale=r['scale'][j],x_mean=r['mean'][ind],x_scale=r['scale'][ind],
                y=r['x'][:,j],true=r['physical'][:,j],id=r['id'],depth=r['depth'],lith=r['lith'],wellname=r['wellname'],
                t=128,starts=s,points=q,split='test',target=target,fold=f)

def weight(token):
    path=src(token)
    d=read(path/'done.json')
    fn='best.pt' if token in jobs else 'model.pkl'
    check(d['identity']==ID and sha(path/fn)==d['files'][fn] and d['config']==alljobs[token],'weight')
    return path/fn

def baseline(token,b):
    c=cpu[token]
    x,labels=design(b,c['mode'])
    check(labels==read(src(token)/'done.json')['features'],'schema')
    with weight(token).open('rb') as file:
        est=pickle.load(file)  # local, trusted frozen artifacts only
    if c['model']=='Persistence':
        return np.zeros(len(x))
    if c['model']=='Gardner':
        dt=x[:,0].astype(float)*b['x_scale'][0]+b['x_mean'][0]
        check(min(dt)>0,'DTC')
        return (.23*(1e6/dt)**.25-b['mean'])/b['scale']
    return est.predict(x)

def network(token,tr,device):
    import torch
    from model import Recovery
    c=jobs[token]
    net=Recovery(c['model'],c['arm'],tr)
    state=torch.load(weight(token),map_location='cpu',weights_only=True)
    for k in ('left','delta'):
        torch.testing.assert_close(state[k],getattr(net,k),rtol=0,atol=0)
    net.load_state_dict(state,strict=True)
    return net.eval().to(device)

def infer(token,tr,b,device,micro=None):
    import torch
    c=jobs[token]; arm=c['arm']
    net=network(token,tr,device)
    x,m=[torch.as_tensor(b[key],device=device) for key in ('x','active')]
    a=torch.as_tensor(b['points' if arm=='point' else 'starts'],device=device)
    offset=torch.arange(128,device=device)
    with torch.inference_mode():
        pieces=[]
        for u in a.split(micro or c['batch']):
            i=u if arm=='point' else u[:,None]+offset
            pieces.append(net(x[i],m[i]))
        z=torch.cat(pieces).cpu().numpy()
    if arm not in DENSE:
        return views(b,z,arm)
    # Sum one diagonal per output depth, excluding all invalid window starts.
    mat=np.zeros((len(x),128),np.float32)
    valid=np.zeros(len(x),np.int32)
    mat[b['starts']]=z
    valid[b['starts']]=1
    p=b['points']
    votes=np.convolve(valid,np.ones(128,np.int32))[p]
    check(votes.min()>0,'no votes')
    buf=np.lib.stride_tricks.sliding_window_view(mat,128,axis=0)[:,::-1,:]
    totals=buf.diagonal(axis1=1,axis2=2).sum(axis=1,dtype=float)
    res=dict(terminal=mat[p-127,127],center=mat[p-63,63],overlap=totals[p-127]/votes)
    if c['model']=='Transformer' and c['seed']==42 and arm=='Reg-Seq2Seq':
        ref=views(b,z,arm)
        for k in ref:np.testing.assert_allclose(res[k],ref[k],atol=1e-10)
    return res

def main(mode):
    t0=time.monotonic()
    tasks=cpu if mode=='cpu' else jobs
    device='cuda' if mode=='gpu' else 'cpu'
    if mode!='cpu':
        import torch
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        torch.set_float32_matmul_precision('highest')
        print(torch.__version__,torch.cuda.get_device_name() if device=='cuda' else device)
    last=None
    for n,token in enumerate(sorted(tasks,key=lambda k:(tasks[k]['fold'],tasks[k]['target'])),1):
        c=tasks[token]; f=c['fold'];target=c['target']
        if dest(token).exists():
            with np.load(dest(token)) as previous:
                check(str(previous.get('device','cpu'))==device,'output device changed, use a new OUTER_DIR')
                check(str(previous.get('identity',''))==ID,'prediction provenance, use a new OUTER_DIR')
            continue
        if mode!='cpu' and time.monotonic()-t0>float(os.getenv('STOP_AFTER','100000')):
            print('graceful stop',n);return
        b=batch(f,target)
        if last!=(f,target):
            last=(f,target)
            tr=load('train',f,128,target)
            check(set(tr['well']).isdisjoint(b['well']),'train overlap')
        check(c['features']==list(b['names']) and target not in b['names'],'feature alignment')
        if mode=='cpu':
            v=load('val',f)
            np.testing.assert_allclose(baseline(token,v),np.load(src(token)/'predictions.npz')['point'],atol=1e-6)
            result={'point':baseline(token,b)}
        else:
            result=infer(token,tr,b,device,micro=64 if device=='cpu' else None)
        out={k:np.asarray(x,dtype=float)*b['scale']+b['mean'] for k,x in result.items()}
        check(all(np.isfinite(x).all() and x.shape==b['points'].shape for x in out.values()),'invalid prediction')
        tmp=dest(token).with_suffix('.partial.npz')
        np.savez(tmp,source=b['id'][b['points']],device=device,identity=ID,**out)
        tmp.replace(dest(token))
        if n%10==0 or n==1:print(n,token,round(time.monotonic()-t0,2),flush=True)
    print('COMPLETE',len(tasks),round(time.monotonic()-t0,2))

if __name__=='__main__':
    if sys.argv[1]=='audit':audit()
    else:
        check(sys.argv[1] in ('gpu','cpu','neural-cpu'),'mode')
        main(sys.argv[1])
