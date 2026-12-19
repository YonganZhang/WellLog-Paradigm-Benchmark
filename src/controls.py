"""Window controls and exact grouped Shapley attribution in named coordinates."""
from contract import check, scores
import numpy as np
from math import comb

MODES=('point','past','centered','overlap')

def bounds(b,mode):
    p,t=b['points'],b['t']
    check(mode in MODES,'unknown context')
    if mode=='point':
        return p,p+1
    if mode=='past':
        l=p-t+1
        r=p+1
    elif mode=='centered':
        l=p-(t-1)//2
        r=l+t
    else:
        s=b['starts']
        l=s[np.searchsorted(s,p-t+1)]
        r=s[np.searchsorted(s,p,side='right')-1]+t
    check((l>=0).all() and (r<=len(b['segment'])).all(),'outside sequence')
    for edge in (l,r-1):
        check(np.array_equal(b['segment'][edge],b['segment'][p]),'context crosses gap')
    return l,r

def design(b,mode):
    p=b['points']
    fields=b['names']
    check(b['target'] not in fields and len(fields)==b['x'].shape[1],'leakage')
    x=np.where(b['active'],b['x'],0.).astype('float64')
    m=b['active'].astype('float64')
    l,r=bounds(b,mode)
    parts={'value':x[p],'available':m[p]}
    if mode!='point':
        # Segment-local indices prevent cancellation on long logs. z slopes per sample.
        idx=np.arange(len(x))
        d=(idx-np.maximum.accumulate(np.where(np.r_[True,np.diff(b['segment'])!=0],idx,0)))[:,None]
        def total(val):
            cs=np.vstack([np.zeros((1,len(fields))),np.cumsum(val,axis=0)])
            return cs[r]-cs[l]
        n=total(m)
        den=n.clip(min=1)
        mean=total(x)/den
        sd=np.sqrt(np.maximum(0,total(x*x)/den-mean**2))
        dt=total(d*m)
        var=total(d*d*m)-dt*dt/den
        slope=np.divide(total(d*x)-dt*mean,var,out=np.zeros_like(n),where=(n>=2)&(var>0))
        parts.update(mean=mean,sd=np.where(n>1,sd,0),slope=slope,count=n)
    labels=[f'{c}.{s}' for s in parts for c in fields]
    a=np.column_stack(list(parts.values())).astype('float32')
    check(np.isfinite(a).all(),'invalid summary')
    return a,labels

def shapley(predict,x,reference,labels,fields):
    """Replace all columns of each physical channel jointly, including masks."""
    k=len(fields)
    check(len(set(fields))==k and len(labels)==x.shape[1]==reference.shape[-1],'SHAP schema')
    groups=[fields.index(s.split('.')[0]) for s in labels]
    check(set(groups)==set(range(k)),'missing SHAP channel')
    subsets={}
    for code in range(1<<k):
        active=np.array([bool(code & (1<<i)) for i in groups])
        subsets[code]=np.asarray(predict(np.where(active,x,reference)),dtype=float)
    phi={}
    for i,c in enumerate(fields):
        phi[c]=sum((subsets[j|(1<<i)]-subsets[j])/(k*comb(k-1,j.bit_count()))
                   for j in subsets if not (j & (1<<i)))
    np.testing.assert_allclose(sum(phi.values()),subsets[(1<<k)-1]-subsets[0],atol=1e-6)
    return phi

def fit_tree(a,v,mode,grid=None,seed=42,trees=128):
    from xgboost import XGBRegressor
    check(a['split']=='train' and v['split']=='val' and a['names']==v['names'],'splits')
    x,labels=design(a,mode)
    z,names=design(v,mode)
    check(labels==names,'column mismatch')
    trials=[]
    best=None
    for depth,lr in (grid or [(d,l) for d in (3,6,9) for l in (.04,.12)]):
        est=XGBRegressor(n_jobs=1,n_estimators=trees,max_depth=depth,learning_rate=lr,
                         tree_method='hist',objective='reg:squarederror',random_state=seed)
        est.fit(x,a['y'][a['points']])
        y=est.predict(z)
        score=scores(v,y)
        trials.append(dict(depth=depth,lr=lr,score=score))
        if best is None or score['well']<best[0]:
            best=score['well'],est,y
    return best[1],best[2],labels,trials
