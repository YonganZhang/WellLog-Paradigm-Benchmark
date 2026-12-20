"""Fold-external metrics. A negative paired RMSE difference favors the left method."""
from outer import *
from contract import NETS, digest
import pandas as pd
from scipy.stats import wilcoxon
from collections import defaultdict
K=['target','model','arm','context','readout','code']
MET=['rmse','mae','r2','bias']
def save(d,name):
    d.to_csv(OUT/f'outer_test_{name}.csv',index=False,float_format='%.17g')
def key(c,view):
    a=c['arm'];m=c['model']
    ctx=c.get('mode','point' if m=='SwiGLU' else 'sequence')
    code={'Reg-Terminal':'A','Reg-Center':'RegCenter','Reg-Seq2Seq':{'overlap':'C','terminal':'B','center':'DenseCenter'}.get(view),'Imp-Masked':'Imp_'+view,'point':ctx}[a]
    return (c['target'],m,a,ctx,view,code)
def metrics(y,yhat):
    e=yhat-y
    return dict(rmse=np.sqrt(np.mean(e*e)),mae=np.mean(abs(e)),bias=e.mean(),r2=1-np.mean(e*e)/np.var(y) if np.ptp(y)>0 else np.nan)
def coverage():
    rows=[]
    for f in range(5):
        b=batch(f,'RHOB')
        for support,q in [('retained',np.arange(len(b['well']))),('scored',b['points'])]:
            for w in np.unique(b['well']):
                ix=q[b['well'][q]==w]
                m=~b['active'][ix]
                check(m.sum(1).max()<=1,'multiple gaps')
                rows.append(dict(fold=f,well=w,wellname=b['wellname'][ix[0]],support=support,n=len(ix),
                       complete=(~m.any(1)).sum(),missing=m.any(1).sum(),**dict(zip(FIVE,m.sum(0)))))
    df=pd.DataFrame(rows)
    allw=df.groupby('support',as_index=False)[['n','complete','missing',*FIVE]].sum().assign(fold=-1,well=-1,wellname='ALL')
    check(allw.n.sum()==264002+254677,'coverage')
    df=pd.concat([df,allw],ignore_index=True)
    df['missing_fraction']=df.missing/df.n
    print(df.tail(2).to_string(index=False))
    save(df,'depth_coverage')
def strata(w,y,lith,m,code,pred):
    for name,cat in [('all',np.ones(len(y),bool)),('sandstone',lith==30000),('shale',lith==65000),('mixed',lith==65030),('coal',lith==90000),('other',~np.isin(lith,[30000,65000,65030,90000]))]:
        for zone,mask in [('all',cat),('low',cat&(y<2.2))]:
            err=(pred-y)[mask]
            yield dict(well=int(w),model=m,code=code,lithology=name,zone=zone,n=len(err),
                  se=err@err,signed=err.sum(),absolute=np.abs(err).sum())
def tails(rows):
    a=pd.DataFrame(rows)
    keys=['model','code','lithology','zone']
    def calc(df):
        n=df.n.replace(0,np.nan)
        return df.assign(rmse=np.sqrt(df.se/n),bias=df.signed/n,mae=df.absolute/n)
    per=calc(a).assign(scope='well',n_wells=(a.n>0).astype(int))
    g=per.groupby(keys,as_index=False)
    total=g[['n','n_wells','se','signed','absolute']].sum()
    pooled=calc(total).assign(scope='pooled',well=-1)
    macro=g[['rmse','bias','mae']].mean().merge(total[keys+['n','n_wells']],on=keys).assign(scope='well_macro',well=-1)
    out=pd.concat([per,macro,pooled],ignore_index=True).drop(columns=['se','signed','absolute'])
    out['phi_rmse_pu']=out.rmse*100/1.65
    out['phi_bias_pu']=-out.bias*100/1.65
    out.loc[out.lithology!='sandstone',['phi_rmse_pu','phi_bias_pu']]=np.nan
    save(out,'low_density_18wells')
    print(out.query("zone=='low' and lithology=='all' and scope=='well_macro' and model in ['Transformer','XGBoost']")[['model','code','n','n_wells','rmse','bias']])
def aggregate(s):
    w=s.groupby(K+['fold','well','n','point_sha'],as_index=False)
    wells=w[MET].mean()
    wells=wells.merge(w[MET].std().rename(columns={z:z+'_seed_sd' for z in MET})).merge(w.size().rename(columns={'size':'seeds'}))
    check(wells.groupby(K).well.nunique().eq(18).all() and not wells.duplicated(K+['well']).any(),'18 wells')
    g=wells.groupby(K)
    core=g[MET].mean().join(g[MET].std().add_suffix('_well_sd')).join(g[[z+'_seed_sd' for z in MET]].mean())
    folds=wells.groupby(K+['fold'])[MET].mean()
    core=core.join(folds.groupby(K).std().add_suffix('_fold_sd')).join(g.n.sum()).join(g.seeds.min()).join(g.well.size().rename('wells')).reset_index()
    core['unit']=core.target.map(dict(RHOB='g/cm3',DTC='us/ft',NPHI='v/v',GR='gAPI'))
    save(s,'seed_level')
    save(wells,'well_level')
    save(folds.reset_index(),'fold_level')
    return core,wells

def pairwise(wells):
    rng=np.random.default_rng(20261219)
    draws=rng.integers(0,18,(10000,18))
    out=[]
    def add(target,model,family,contrast,x,y):
        d=x-y
        check(len(d)==18 and np.isfinite(d).all(),'pair')
        lo,hi=np.quantile(d[draws].mean(axis=1),[.025,.975])
        pv=wilcoxon(d,alternative='two-sided',method='auto').pvalue if (d!=0).any() else 1.
        out.append(dict(target=target,model=model,family=family,contrast=contrast,lhs_rmse=x.mean(),rhs_rmse=y.mean(),
              delta=d.mean(),ci_low=lo,ci_high=hi,wins=(d<0).sum(),ties=(d==0).sum(),p=pv,n_wells=len(d)))
    for t,x in wells.groupby('target'):
        a=x.pivot(index='well',columns=['model','code'],values='rmse').sort_index()
        check(x.groupby('well').point_sha.nunique().eq(1).all(),'unmatched support')
        nets=list(NETS) if t=='RHOB' else ['Transformer']
        pairs=[('C','B'),('C','A'),('B','A')]
        if t=='RHOB':pairs.append(('DenseCenter','RegCenter'))
        for l,r in pairs:
            left=np.stack([a[m,l].values for m in nets]);right=np.stack([a[m,r].values for m in nets])
            for i,m in enumerate(nets):
                add(t,m,'backbone' if t=='RHOB' else 'targets',l+'-'+r,left[i],right[i])
            if t=='RHOB':
                add(t,'Equal7','equal7',l+'-'+r,left.mean(0),right.mean(0))
        if t=='RHOB':
            for m in nets:
                for mode in ('point','past','centered','overlap'):
                    add(t,m,'xgb','C-XGB_'+mode,a[m,'C'].values,a['XGBoost',mode].values)
            for code in ('A','B','C'):
                panel=np.stack([a[m,code].values for m in nets])
                other=a['XGBoost','centered'].values
                add(t,'Equal7','centered_equal7',code+'-XGB_centered',panel.mean(0),other)
                if code!='C':
                    for i,m in enumerate(nets):
                        add(t,m,'centered_ab',code+'-XGB_centered',panel[i],other)
    q=pd.DataFrame(out)
    def holm(p):
        r=p.sort_values()
        return (r*np.arange(len(r),0,-1)).cummax().clip(upper=1).reindex(p.index)
    q['p_holm']=q.groupby('family').p.transform(holm)
    q['p_holm_all']=holm(q.p)
    seven=q[q.family.isin(['backbone','xgb','centered_ab'])]
    check(seven.groupby('contrast').size().eq(7).all(),'Holm families')
    q['p_holm_7']=seven.groupby('contrast').p.transform(holm)
    save(q,'paired_stats')
    return q

def report():
    coverage()
    seeds=[];tail=[]; proofs=[]; parity=[]
    check(all(dest(k).is_file() for k in alljobs),'unfinished jobs')
    for f in range(5):
      for target in ('RHOB','DTC','NPHI','GR'):
        b=batch(f,target);p=b['points'];ids=b['id'][p];w=b['well'][p];y=b['true'][p]
        check(len(ids)==len(set(ids)) and np.isfinite(y).all(),'ids')
        ix={j:w==j for j in np.unique(w)}
        point={j:digest(ids[q]) for j,q in ix.items()}
        outputs=defaultdict(list)
        for k,c in alljobs.items():
            if c['fold']!=f or c['target']!=target:continue
            path=dest(k)
            proofs.append(dict(token=k,sha256=sha(path)))
            with np.load(path) as z:
                np.testing.assert_array_equal(z['source'],ids)
                for view in sorted(set(z.files)-{'source','device','identity'}):
                    a=z[view]; key0=key(c,view)
                    check(a.shape==y.shape and np.isfinite(a).all(),'pred')
                    outputs[key0].append(a)
                    for j,q in ix.items():
                        seeds.append(dict(zip(K,key0),fold=f,seed=c['seed'],well=j,n=q.sum(),point_sha=point[j],**metrics(y[q],a[q])))
        avg={k:np.mean(arr,axis=0) for k,arr in outputs.items()}
        if target!='RHOB':continue
        table=dict(source_id=ids,fold=np.full(len(ids),f),well=w,DEPTH=b['depth'][p],True_RHOB=y,lithology=b['lith'][p])
        for col,curve in enumerate(FIVE):table['has_'+curve]=b['active'][p,col].astype(int)
        for k,arr in outputs.items():
            _,m,arm,ctx,view,code=k
            if arm=='Imp-Masked':
                dense=outputs[(target,m,'Reg-Seq2Seq',ctx,view,{'terminal':'B','center':'DenseCenter','overlap':'C'}[view])]
                np.testing.assert_allclose(arr,dense,atol=1e-6,rtol=0)
                parity.append(dict(model=m,fold=f,readout=view,n=len(y),seeds=len(arr),
                                   max_abs=np.abs(np.asarray(arr)-np.asarray(dense)).max()))
            pred=avg[k]
            table[m+'_'+code]=pred
            if m=='XGBoost' and code in ('point','overlap') or m=='SwiGLU' and code=='point':
                with np.load(OUT/'cache'/f'shap-{m}-{code}-{f}.npz') as shap:
                    np.testing.assert_array_equal(shap['source'],ids)
                    np.testing.assert_allclose(shap['prediction'],pred,atol=2e-6,rtol=0)
            if code in ('A','B','C') or m in ('XGBoost','SwiGLU'):
                for j,q in ix.items():
                    tail.extend(strata(j,y[q],table['lithology'][q],m,code,pred[q]))
        if 7 in ix:
            df=pd.DataFrame(table).rename(columns={'True_RHOB':'True'}).loc[ix[7]].copy()
            for m in NETS:
                df[m+'_Reg']=df[m+'_A']; df[m+'_Imp']=df[m+'_Imp_overlap']
            for m in ['XGBoost','RF','LinearSVR','SwiGLU','Persistence','Gardner','Ridge']:df[m]=df[m+'_point']
            save(df,'well7_predictions')
        np.savez(OUT/'cache'/f'averaged-{f}.npz',**table)
    pd.DataFrame(proofs).to_csv(OUT/'prediction_hashes.csv',index=False)
    save(pd.DataFrame(parity),'dense_parity')
    core,wells=aggregate(pd.DataFrame(seeds))
    main=core.query("target=='RHOB'")
    check(len(main)==69 and main.model.nunique()==14 and len(core)==81,'matrix')
    save(main,'core_metrics')
    stats=pairwise(wells)
    aux=core.query("target!='RHOB'").copy()
    for c in ['C-B','C-A','B-A']:
        sub=stats.query('contrast==@c and family=="targets"').set_index('target')
        for col in ['delta','ci_low','ci_high','p_holm']:aux[c+'_'+col]=aux.target.map(sub[col])
    save(aux,'targets_metrics')
    tails(tail)
    print(main.query("code in ['A','B','C'] or model=='XGBoost'")[['model','code','rmse','mae','r2']].to_string(index=False))
    print(stats.query('model=="Equal7"').to_string(index=False))
    print('ALL CHECKS PASSED')
if __name__=='__main__':report()
