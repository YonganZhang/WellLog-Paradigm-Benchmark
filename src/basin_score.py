"""Authenticate every prediction before opening the corresponding score table."""
from basin import *
from basin_fit import jobs,predpath,read_pred
from scipy.stats import wilcoxon
from contract import DENSE,select

K=['inputs','t','model','arm','readout']
def predseal(stage):
    check(stage in ('zero','local'),'stage')
    if stage=='local':ready_zero()
    source=seal_models()
    proofs={}
    for tag,c in jobs(stage):
        for t in ([128,98] if stage=='zero' else [128]):
            r=read_pred(tag,c,t)
            p=predpath(tag,t)
            proofs[p.name]=r['prediction']
            sc=scaler((batches if stage=='zero' else local_batches)(c['fold'],c['drop'])['train'])
            check(r['scaler']==sc and r['device'] in ('cpu','cuda'),'scaler/device')
            check(r['model']==modelproof(tag,c),'checkpoint')
            with np.load(p,allow_pickle=False) as a:
                expect={'center','terminal','overlap'} if c['arm'] in DENSE else {select(c['arm'])}
                check(set(a.files)==expect|{'source'} and all(np.isfinite(a[v]).all() and a[v].shape==a['source'].shape for v in expect),'output')
                if stage=='zero':check(digest(a['source'])==read(M)['points_sha'],'source ids')
                else:
                    b=local_batches(c['fold'],c['drop'])['held']
                    check(np.array_equal(a['source'],b['id'][b['points']]),'held ids')
    rec=dict(protocol=sha(P),source=source,hashes=proofs)
    path=E/(stage+'-predictions.json')
    if not path.exists():write(path,rec)
    check(read(path)==rec,'prediction drift')
    return rec

def score(stage):
    rec=predseal(stage)
    truth=labels()
    rows=[]
    for tag,c in jobs(stage):
        for t in ([128,98] if stage=='zero' else [128]):
            p=predpath(tag,t)
            check(sha(p)==rec['hashes'][p.name],'changed after freeze')
            with np.load(p,allow_pickle=False) as a:
                ids=a['source']
                w=raw().loc[ids,'WELL'].to_numpy()
                y=truth.loc[ids].to_numpy()
                for view in sorted(set(a.files)-{'source'}):
                    e=a[view]-y
                    for well in np.unique(w):
                        m=w==well
                        z=e[m]
                        rows.append(dict(inputs=3 if c['drop'] else 5,t=t,model=c['model'],arm=c.get('mode',c['arm']),
                             readout=view,fold=c['fold'],seed=c['seed'],well=int(well),n=len(z),support=digest(ids[m]),
                             rmse=float(np.sqrt(np.mean(z*z))),mae=float(np.mean(abs(z))),bias=float(np.mean(z))))
    return pd.DataFrame(rows)

def summarize(rows,stage):
    roster={q['well']:q for q in read(M)['wells']}
    check(set(rows.well)==set(roster) and all((d.n,d.support)==(roster[d.well]['points'],roster[d.well]['point_sha']) for d in rows.itertuples()),'well support')
    check(not rows.duplicated(K+['well','fold','seed']).any(),'duplicate')
    check(np.isfinite(rows[['rmse','mae','bias']]).all().all(),'finite metrics')
    counts=rows.groupby(K+['well','fold']).seed.agg(set).reset_index()
    check(all(r.seed==({42} if r.model=='XGBoost' else set(SEEDS)) for r in counts.itertuples()),'seeds')
    folds=read(P)['folds']
    check(all(r.fold in range(5) and (stage=='zero' or r.well in folds[r.fold]) for r in counts.itertuples()),'fold assignment')
    check(counts.groupby(K+['well']).size().eq(5 if stage=='zero' else 1).all(),'fold support')
    wells=rows.groupby(K+['well'],as_index=False)[['rmse','mae','bias']].mean()
    check(wells.groupby(K).size().eq(18).all() and len(wells)==18*12*(4 if stage=='zero' else 2),'matrix')
    summary=wells.groupby(K,as_index=False)[['rmse','mae','bias']].mean()
    draws=np.random.default_rng(20261218).integers(0,18,(10000,18))
    def interval(arr):
        return np.quantile(arr[draws].mean(1),[.025,.975])
    def comp(kind,idx,delta):
        v=delta.sort_index().to_numpy()
        check(v.shape==(18,) and np.isfinite(v).all(),'matched differences')
        lo,hi=interval(v)
        return dict(contrast=kind,setting='/'.join(map(str,idx)),delta=v.mean(),low=lo,high=hi,lower_wells=int((v<0).sum()))
    effects=[]
    p=wells.pivot(index=['t','model','arm','readout','well'],columns='inputs',values='rmse')
    for idx,g in p.groupby(level=[0,1,2,3]):effects.append(comp('three minus five',idx,g[3]-g[5]))
    if stage=='zero':
        p=wells.pivot(index=['inputs','model','arm','readout','well'],columns='t',values='rmse')
        for idx,g in p.groupby(level=[0,1,2,3]):effects.append(comp('98 minus 128',idx,g[98]-g[128]))
    tests=[]
    for m in ('GRU','Transformer'):
        part=wells[(wells.t==128)&(wells.inputs==5)&(wells.model==m)&(wells.readout=='terminal')]
        v=part.pivot(index='well',columns='arm',values='rmse')
        z=v['Reg-Seq2Seq']-v['Reg-Terminal']
        r=comp('dense minus terminal',[m],z)
        r['p']=float(wilcoxon(z).pvalue) if z.ne(0).any() else 1.
        tests.append(r)
    tests=pd.DataFrame(tests).sort_values('p')
    tests['holm']=np.minimum(1,np.maximum.accumulate(tests.p.to_numpy()*[2,1]))
    return summary.sort_values(['inputs','t','rmse']),wells,pd.DataFrame(effects),tests

def publish(stage):
    authorize()
    rows=score(stage)
    frames=(rows,*summarize(rows,stage))
    hashes={}
    for label,table in zip(('Runs','Summary','Wells','Effects','Paired-tests'),frames):
        path=E/f'{stage}-{label}.csv'
        data=table.to_csv(index=False,float_format='%.17g')
        if not path.exists():path.write_text(data)
        check(path.read_text()==data,'table drift')
        hashes[path.name]=sha(path)
    manifest=E/f'{stage}-predictions.json'
    hashes[manifest.name]=sha(manifest)
    rec=dict(protocol=sha(P),source=sha(SOURCE),fits=len(list(jobs(stage))),files=hashes)
    path=E/f'{stage}-seal.json'
    if not path.exists():write(path,rec)
    check(read(path)==rec,'seal drift')
    print(stage,len(rows),sha(path))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['zero','local'])
    publish(parser.parse_args().stage)
