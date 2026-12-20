"""Offline verification from published run-level measurements. No accelerator or weights."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon

ROOT=Path(__file__).resolve().parents[1]/'results'
K=['target','model','arm','context','readout','code']
MET=['rmse','mae','r2','bias']
NETS=['Informer','Transformer','Reformer','BiLSTM','GRU','LSTM','RNN']
def check(ok,reason):
    if not ok:raise ValueError(reason)
def same(a,b):
    np.testing.assert_allclose(a,b,atol=1e-11,rtol=1e-10,equal_nan=True)
def read(name):
    return pd.read_csv(ROOT/(name+'.csv'),float_precision='round_trip')
def force(name):
    return read('outer_test_'+name)
def equal(df,ref,keys,values):
    a,b=[x.set_index(keys,verify_integrity=True)[values].sort_index() for x in (df,ref)]
    pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1e-10,atol=1e-11)
def brazil():
    keys=['inputs','t','model','arm','readout']
    for stage,num,m,arm,view,expected in [('zero',48,'SwiGLU','point','point',.08486344606932057),
                                           ('local',24,'GRU','Reg-Seq2Seq','overlap',.07552580731904716)]:
        prefix='external18/'+stage+'-'
        run,w,summary=[read(prefix+x) for x in ('Runs','Wells','Summary')]
        cols=['rmse','mae','bias']
        check(len(summary)==num and not run.duplicated(keys+['well','fold','seed']).any(),'Brazil matrix')
        g=run.groupby(keys+['well','fold']).seed.agg(set).reset_index()
        check(all(r.seed==({42} if r.model=='XGBoost' else {42,43,44}) for r in g.itertuples()),'Brazil seeds')
        check(g.groupby(keys+['well']).size().eq(5 if stage=='zero' else 1).all(),'Brazil folds')
        check(run.groupby('well').support.nunique().eq(1).all() and run.groupby('well').n.first().sum()==30931,'Brazil support')
        check(w.groupby(keys).size().eq(18).all(),'Brazil wells')
        well=run.groupby(keys+['well'],as_index=False)[cols].mean()
        equal(well,w,keys+['well'],cols)
        result=well.groupby(keys,as_index=False)[cols].mean()
        equal(result,summary,keys,cols)
        actual=result.set_index(keys).loc[(5,128,m,arm,view),'rmse']
        same(actual,expected)
        print(f'Brazil {stage} OK, {len(run)} records, {len(w)} well rows, {num} summaries, {m} {view} {actual:.9f}')
def scores():
    s,w,f=[force(x+'_level') for x in ('seed','well','fold')]
    main,aux=force('core_metrics'),force('targets_metrics')
    ref=pd.concat([main,aux],ignore_index=True)
    check((len(main),len(aux),main.model.nunique())==(69,12,14),'FORCE matrix')
    check(main.n.eq(254677).all() and set(aux.target)=={'GR','NPHI','DTC'},'FORCE support')
    check(not s.duplicated(K+['well','seed']).any(),'duplicate seed')
    check(w.groupby(K).size().eq(18).all() and w.groupby('well').fold.nunique().eq(1).all(),'fold leakage')
    check(s.groupby(['target','well']).point_sha.nunique().eq(1).all(),'point mismatch')
    g=s.groupby(K+['well','fold','n','point_sha'])
    check(all(r.seed==({42,43,44} if r.model in NETS+['SwiGLU','RF'] else {42}) for r in g.seed.agg(set).reset_index().itertuples()),'seeds')
    calc=g[MET].mean().join(g[MET].std().add_suffix('_seed_sd')).join(g.size().rename('seeds')).reset_index()
    sd=[k+'_seed_sd' for k in MET]
    equal(calc,w,K+['well','fold','n','point_sha'],MET+sd+['seeds'])
    folds=calc.groupby(K+['fold'],as_index=False)[MET].mean()
    equal(folds,f,K+['fold'],MET)
    by=calc.groupby(K)
    table=by[MET+sd].mean().join(by[MET].std().add_suffix('_well_sd')).join(
        folds.groupby(K)[MET].std().add_suffix('_fold_sd')).join(by.n.sum()).join(
        by.well.size().rename('wells')).join(by.seeds.min())
    equal(table.reset_index(),ref,K,list(table.columns))
    p=force('dense_parity')
    check(len(p)==105 and p.max_abs.max()<=1e-6 and p.seeds.eq(3).all(),'dense parity')
    for view,tag in [('terminal','B'),('center','DenseCenter'),('overlap','C')]:
        x=main[main.model.isin(NETS)].set_index(['code','model']).sort_index()
        same(x.loc[tag][MET],x.loc['Imp_'+view][MET])
    print('FORCE OK,',len(s),'seed rows,',len(w),'well rows,',len(f),'fold rows,',len(ref),'summaries')
    print(main[main.code.isin(['A','B','C'])|main.model.eq('XGBoost')][['model','code',*MET]].to_string(index=False))
    return calc,aux
def stats(w,aux):
    d=force('paired_stats')
    check(len(d)==86 and not d.duplicated(['target','model','contrast']).any(),'contrasts')
    draws=np.random.default_rng(20261219).integers(0,18,(10000,18))
    for target,tab in w.groupby('target'):
        a=tab.pivot(index='well',columns=['model','code'],values='rmse').sort_index()
        for row in d[d.target==target].itertuples():
            def series(code):
                if code.startswith('XGB_'):return a['XGBoost',code[4:]].to_numpy()
                names=NETS if row.model=='Equal7' else [row.model]
                return np.mean([a[m,code].to_numpy() for m in names],axis=0)
            left,right=map(series,row.contrast.split('-'))
            z=left-right
            lo,hi=np.quantile(z[draws].mean(1),[.025,.975])
            p=wilcoxon(z).pvalue if np.any(z) else 1.
            same([left.mean(),right.mean(),z.mean(),lo,hi,p,sum(z<0),sum(z==0),len(z)],
                 [row.lhs_rmse,row.rhs_rmse,row.delta,row.ci_low,row.ci_high,row.p,row.wins,row.ties,row.n_wells])
            if target!='RHOB':
                for col in ['delta','ci_low','ci_high','p_holm']:
                    same(aux[aux.target==target][row.contrast+'_'+col],getattr(row,col))
    for family,b in [('p_holm_all',d)]+[('p_holm',g) for _,g in d.groupby('family')]:
        g=b.sort_values('p')
        same(g[family],np.minimum(1,np.maximum.accumulate(g.p.to_numpy()*np.arange(len(g),0,-1))))
    for _,b in d[d.p_holm_7.notna()].groupby('contrast'):
        g=b.sort_values('p')
        check(len(g)==7,'seven backbones')
        same(g.p_holm_7,np.minimum(1,np.maximum.accumulate(g.p.to_numpy()*np.arange(7,0,-1))))
    print('Paired statistics OK,',len(d),'well-resampled contrasts, 10000 replicates each')
def details():
    dep=force('depth_coverage')
    for key,total in [('scored',254677),('retained',264002)]:
        g=dep[dep.support==key]
        x=g[g.well!=-1]
        cols=['n','complete','missing','DTC','NPHI','PEF','CALI','RDEP']
        same(x[cols].sum().to_numpy(),g[g.well==-1][cols].to_numpy()[0])
        same(x.n,x.complete+x.missing)
        same(x.missing,x[cols[3:]].sum(1))
        same(x.missing_fraction,x.missing/x.n)
        check(x.n.sum()==total and x.well.nunique()==18,'coverage')
        if key=='scored':same(x[cols].sum(),[254677,196118,58559,59,48548,9952,0,0])
    sh=force('shapley_wells')
    keys=['model','context','curve']
    tab=force('shapley_5curves')
    check(len(sh)==270 and len(tab)==15 and tab.coalitions.eq(32).all(),'Shapley groups')
    g=sh.groupby(keys)
    calc=g.agg(mean_abs=('mean_abs','mean'),signed=('signed','mean'),well_sd=('mean_abs','std'),
              wells=('well','nunique'),n=('n','sum'),max_additivity_error=('max_additivity_error','max'))
    calc['fold_sd']=sh.groupby(keys+['fold']).mean_abs.mean().groupby(keys).std()
    t=calc.groupby(keys[:2]).mean_abs
    calc['share']=calc.mean_abs/t.transform('sum')
    calc['rank']=t.rank(ascending=False)
    equal(calc.reset_index(),tab,keys,list(calc.columns))
    check(tab.n.eq(254677).all() and tab.max_additivity_error.max()<2e-6,'additivity')
    print('Depth support and grouped contributions OK')
def tails():
    data=force('low_density_18wells')
    a=data[data.scope=='well']
    key=['model','code','zone','lithology']
    others=data[data.scope!='well'].set_index(key).sort_index()
    for k,b in a.groupby(key):
        check(len(b)==b.well.nunique()==18,'tail support')
        table=others.loc[k].set_index('scope')
        n=b.n.sum()
        for scope,r in table.iterrows():
            same([r.n,r.n_wells],[n,sum(b.n>0)])
            for col in ['rmse','bias','mae']:
                power=2 if col=='rmse' else 1
                value=b[col].mean() if scope=='well_macro' else (((b[col]**power*b.n).sum()/n)**(1/power) if n else np.nan)
                same(r[col],value)
    ss=data[data.lithology=='sandstone']
    same(ss.phi_rmse_pu,ss.rmse*100/1.65)
    same(ss.phi_bias_pu,-ss.bias*100/1.65)
    x=force('well7_predictions')
    check(len(x)==15819 and x.source_id.is_unique and x.fold.eq(1).all() and x.well.eq(7).all(),'Well 7')
    y=x['True'].to_numpy()
    codes={'sandstone':30000,'shale':65000,'mixed':65030,'coal':90000}
    for r in a[a.well==7].itertuples():
        ok=np.ones(len(x),bool) if r.zone=='all' else y<2.20
        if r.lithology in codes:ok &= x.lithology.to_numpy()==codes[r.lithology]
        if r.lithology=='other':ok &= ~x.lithology.isin(codes.values()).to_numpy()
        e=(x[r.model+'_'+r.code].to_numpy()-y)[ok]
        check(len(e)==r.n,'Well 7 counts')
        if len(e):same([np.sqrt(np.mean(e*e)),e.mean(),abs(e).mean()],[r.rmse,r.bias,r.mae])
    print('Tail, lithology, sandstone conversion and Well 7 predictions OK')
def manifest():
    for line in (ROOT/'verified.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        check(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,'changed file '+name)
    x,y=read('checkpoint_audit'),read('prediction_hashes')
    check(len(x)==len(y)==595 and x.token.is_unique and set(x.token)==set(y.token),'run set')
    print('Published checksums and 595 run IDs OK')
if __name__=='__main__':
    brazil()
    details()
    stats(*scores())
    tails()
    manifest()
    print('PASS')
