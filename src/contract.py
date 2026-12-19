"""Phase 6 protocol. Only authenticated FORCE development splits are accessible."""
from pathlib import Path
import hashlib, json, os, sys
import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parents[1]
CACHE = PARENT/'cache'
sys.path[:0] = [str(PARENT/'phase2'/'.deps'), str(PARENT)]
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', XDG_CACHE_HOME=str(ROOT/'tmp'))
from loader import load_fold, starts, FEATURES

FIVE = ('DTC','NPHI','PEF','CALI','RDEP')
ARMS = ('Reg-Terminal','Reg-Center','Reg-Seq2Seq','Imp-Masked')
DENSE = ARMS[2:]
NETS = ('Informer','Transformer','Reformer','BiLSTM','GRU','LSTM','RNN')
SEEDS = (42,43,44)
TARGETS = ('RHOB','DTC','NPHI','GR')
BRAZIL = Path(os.environ.get('BRAZIL_DATASET_CSV', str(ROOT.parent / 'data' / 'espirito_santo_full_df.csv')))

def check(cond, msg):
    if not cond:
        raise ValueError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_text())

def write(p, data):
    p=Path(p)
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2,sort_keys=True)+'\n')
    tmp.replace(p)

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a,dtype='<i8').tobytes()).hexdigest()

def key(dataset,fold,seed,epoch,stream='order'):
    check(dataset in ('FORCE','Brazil') and 0<=fold<5 and seed>=0 and epoch>=0,'RNG domain')
    payload=json.dumps(['B6v1',dataset,int(fold),int(seed),int(epoch),stream],separators=(',',':'))
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8],'little')

def names(target='RHOB', drop=''):
    check(target in TARGETS and drop in ('','PEF','CALI','DT_RESD'),'feature schema')
    omit={'DT_RESD':('DTC','RDEP')}.get(drop,(drop,))
    f=tuple('RHOB' if x==target else x for x in FIVE if x not in omit)
    check(target not in f and len(set(f))==len(f),'target contamination')
    return f

def support(segment):
    r=starts(segment,128)
    return np.intersect1d(r+127,r+63)

def layout(segment,t):
    check(t in (50,98,128),'length')
    s=starts(segment,t)
    p=support(segment)
    check(len(s)>0 and len(p)>0 and np.all(segment[s]==segment[s+t-1]),'segment support')
    for j in (t-1,(t-1)//2):
        check(np.isin(p-j,s).all(),'unmatched readout')
    return s,p

def load(split,fold=0,t=128,target='RHOB',drop='',*,dataset='FORCE',allow_test=False):
    if allow_test is not False or dataset!='FORCE' or split not in ('train','val'):
        raise PermissionError('Outer evaluation and Brazil inference locked in Phase 6 P0')
    cols=names(target,drop)
    raw=load_fold(fold,split,allow_test=False,length=128)
    # All source transforms are from the same fold training wells only.
    def unpack(a):
        vals={'RHOB':a['y'], **dict(zip(FEATURES,a['x'].T))}
        mask={'RHOB':np.ones(len(a['y']),bool),**dict(zip(FEATURES,a['active'].T))}
        return vals,mask
    v,m=unpack(raw)
    k=('RHOB',*FEATURES).index(target)
    # Auxiliary tasks retain predictor continuity for inference, score valid labels only.
    s,p=layout(raw['segment'],t)
    p=p[m[target][p]]
    w=raw['well_id']
    check(set(w[p])==set(w),'no scoring support in a well')
    x=np.column_stack([v[c] for c in cols])
    active=np.column_stack([m[c] for c in cols])
    check(np.isfinite(x).all() and not x[~active].any(),'bad mask')
    return dict(x=x,active=active,y=v[target],valid=m[target],names=cols,starts=s,points=p,
                well=w,segment=raw['segment'],id=raw['source_id'],t=t,split=split,target=target,
                x_mean=[float(raw['mean'][('RHOB',*FEATURES).index(c)]) for c in cols],
                x_scale=[float(raw['scale'][('RHOB',*FEATURES).index(c)]) for c in cols],
                mean=float(raw['mean'][k]),scale=float(raw['scale'][k]),fold=fold,dataset=dataset)

def training_ids(b,arm,stride=1):
    check(b['split']=='train' and stride in (1,8),'train only')
    if arm=='point':
        check(stride==1,'point stride')
        return b['points']
    check(arm in ARMS,'arm')
    s=b['starts']
    t=b['t']
    if stride==8:
        first=np.maximum.accumulate(np.where(np.r_[True,np.diff(s)!=1],s,0))
        s=s[(s-first)%8==0]
    if arm in DENSE:
        # Pair with Reg-Terminal even when an auxiliary target is missing inside windows.
        return s[b['valid'][s+t-1]]
    return s[b['valid'][s+(t-1 if arm==ARMS[0] else (t-1)//2)]]

def schedule(b,arm,seed,epoch,stride=1):
    ids=training_ids(b,arm,stride)
    check(len(ids)>0 and (np.diff(ids)>0).all(),'empty or duplicate start')
    rng=np.random.Generator(np.random.PCG64(key(b['dataset'],b['fold'],seed,epoch)))
    first=rng.permutation(ids)
    # Matched update count for stride 8. Record extra visits as repeats.
    total=len(training_ids(b,arm,1)) if stride==8 else len(ids)
    parts=[first]
    while len(parts)*len(ids)<total:
        parts.append(rng.permutation(ids))
    return ids,np.concatenate(parts)[:total]

def receipt(ids,expected,seen,batch):
    a=np.concatenate(seen)
    check(len(seen)==(len(a)+batch-1)//batch and all(len(z)==batch for z in seen[:-1]),'batch coverage')
    check(np.array_equal(a,expected) and np.array_equal(np.unique(a),ids),'order or coverage')
    return dict(visits=len(a),unique=len(ids),repeat=len(a)-len(ids),last=len(seen[-1]),steps=len(seen),
                starts_sha=digest(ids),order_sha=digest(a))

def views(b,pred,arm):
    p,t,s=b['points'],b['t'],b['starts']
    if arm=='point':
        check(pred.shape==p.shape,'point output')
        return {'point':pred}
    check(pred.shape==(len(s),t),'prediction layout')
    out={}
    for name,j,skip in [('terminal',t-1,ARMS[1]),('center',(t-1)//2,ARMS[0])]:
        if arm!=skip:
            loc=np.searchsorted(s,p-j)
            check(np.array_equal(s[loc]+j,p),'point alignment')
            out[name]=pred[loc,j]
    if arm in DENSE:
        idx=(s[:,None]+np.arange(t)).ravel()
        votes=np.bincount(idx)[p]
        check(votes.min()>0,'missing votes')
        out['overlap']=np.bincount(idx,weights=pred.ravel())[p]/votes
    return out

def scores(b,output):
    p=b['points']
    w=b['well'][p]
    err=(output.astype('float64')-b['y'][p])*b['scale']
    check(np.isfinite(err).all() and b['valid'][p].all(),'invalid scoring')
    wells={str(int(k)):float(np.sqrt(np.mean(err[w==k]**2))) for k in np.unique(w)}
    return dict(well=float(np.mean(list(wells.values()))),by_well=wells,
                pooled=float(np.sqrt(np.mean(err**2))),n=len(err))

def select(arm):
    return {'Reg-Center':'center','point':'point'}.get(arm,'terminal')
