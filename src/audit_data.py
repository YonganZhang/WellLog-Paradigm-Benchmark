"""Source lineage, duplicate screens, train-only scaling and coverage."""
from contract import *
import pandas as pd

def screen():
    meta=read(CACHE/'folds.json')
    check(meta['allow_test'] is False and sha(CACHE/'partitions.npz')==meta['partitions_sha256'],'manifest')
    seen=set()
    rows=[]
    for f in range(5):
        a,v=load('train',f),load('val',f)
        check(set(a['well']).isdisjoint(v['well']),'overlap')
        check(seen.isdisjoint(v['well']),'duplicate validation well')
        seen.update(v['well'])
        dist={}
        for j,c in enumerate(FIVE):
            z=a['x'][a['active'][:,j],j]
            check(abs(z.mean())<1e-5 and abs(z.std()-1)<1e-5,'scaler')
            knots=np.quantile(z,[.005,.995])
            entry={}
            for split,b in [('train',a),('val',v)]:
                y=b['x'][b['active'][:,j],j]
                entry[split]=dict(missing=int((~b['active'][:,j]).sum()),z=np.quantile(y,[.01,.5,.99]).tolist(),
                    physical=np.quantile(y*b['x_scale'][j]+b['x_mean'][j],[.01,.5,.99]).tolist(),
                    outside_knots=int(((y<knots[0])|(y>knots[1])).sum()))
            dist[c]=entry
        def describe(b):
            s=b['starts']
            hist=np.cumsum(np.bincount(s,minlength=len(b['x']))-np.bincount(s+128,minlength=len(b['x'])+1)[:-1])
            return dict(n_wells=len(set(b['well'])),rows=len(b['x']),points=len(b['points']),
                        endpoints=digest(b['id'][b['points']]),starts=len(s),last=(len(s)-1)%512+1,
                        multiplicities=np.bincount(hist).tolist(),votes_min=int(hist[b['points']].min()),
                        votes_max=int(hist[b['points']].max()))
        rows.append(dict(fold=f,train=describe(a),val=describe(v),features=dist))
    check(len(seen)==18 and sum(r['val']['rows'] for r in rows)==264002,'internal cohort drift')
    # Compare all wells at a common physical scale and include the available flags.
    # Hash rolling blocks only within each well and original depth segment.
    raw=PARENT/'raw/train.csv'
    check(sha(raw)==meta['source']['sha256']['train.csv'],'source mismatch')
    with np.load(CACHE/'partitions.npz') as splits:
        frame=pd.read_csv(raw,sep=';',usecols=list(FIVE)+['WELL']).iloc[splits['source_id']].copy()
        w=splits['well_id']
        seg=splits['segment']
    for c in FIVE:
        frame.loc[~frame[c].between(*meta['bounds'][c]),c]=np.nan
    x=frame[list(FIVE)].fillna(0).to_numpy()
    m=frame[list(FIVE)].notna().to_numpy()
    group={}
    for c in frame.WELL.unique():
        group.setdefault(c.split('-')[0],[]).append(c)
    dupe={}
    for scale in (None,[1.,.01,.1,.1,.1]):
        q=x.astype('float32') if scale is None else np.rint(x/scale)
        h=pd.util.hash_pandas_object(pd.DataFrame(np.column_stack([q,m])),index=False).to_numpy()
        for size in (1,50,128):
            # Polynomial hash over the actual tuples, no depths or identifiers in the key.
            block=h[:len(h)-size+1].copy()
            for k in range(1,size):
                block=block*np.uint64(1000003)+h[k:k+len(block)]
            ids=np.flatnonzero(seg[:len(block)]==seg[size-1:])
            g=pd.DataFrame({'h':block[ids],'well':w[ids]}).groupby('h').well.nunique()
            count=int(g.gt(1).sum())
            dupe[('exact' if scale is None else 'coarse')+str(size)]=count
            if size>=50:
                check(not count,'cross-well block collision, inspect source')
    check(sum(r['val']['points'] for r in rows)==254677,'validation point support')
    return dict(folds=rows,dup_screen=dupe,coarse_width=[1,.01,.1,.1,.1],geographic_prefix=group,
                inherited_selection='RHOB and >=6 of 7 valid before projection',allow_test=False)

if __name__=='__main__':
    (ROOT/'p0').mkdir(exist_ok=True)
    x=screen()
    write(ROOT/'p0/force.json',x)
    print('FORCE',x['dup_screen'],len(x['folds']),sum(r['val']['points'] for r in x['folds']))
