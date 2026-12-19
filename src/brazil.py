"""Metadata and admissibility only. No label export or model-facing Brazil loader."""
from contract import BRAZIL, ROOT, CACHE, FIVE, check, read, write, sha, digest, layout
import numpy as np
import pandas as pd
from pathlib import Path
import hashlib

SOURCE_SHA='978db8e6f36755830898c9ec7ecf862e022454eed40137f4bd1abdd772bc6fdd'
MD5='0e5033f6410296e04bec1406cec5d8c7'
COLS=[*FIVE,'RHOB']

def audit_source():
    check(sha(BRAZIL)==SOURCE_SHA and hashlib.md5(BRAZIL.read_bytes()).hexdigest()==MD5,'Brazil raw source')
    a=pd.read_csv(BRAZIL,usecols=['WELL','DEPT','DT','NPHI','PEF','CALI','RESD','RHOB','Location','LAT','LON'])
    a=a.rename(columns={'DT':'DTC','RESD':'RDEP'})
    check(len(a)==1419513 and a.WELL.nunique()==130 and a.WELL.notna().all(),'source roster')
    a['source']=a.index
    g=a.groupby('WELL')
    inv=int(g.DEPT.diff().lt(0).sum())
    q95=g.NPHI.quantile(.95).dropna()
    check(len(q95)==97 and q95.min()>1 and q95.max()<=100,'NPHI percent check')
    stats=dict(md5=MD5,sha256=SOURCE_SHA,doi='10.5281/zenodo.10680486',license='CC BY 4.0',
               inference_locked=True,allow_test=False,rows=len(a),wells=130,descending=inv,
               units={'NPHI':'percent to v/v by division by 100','DT':'us/ft, sonic type unconfirmed',
                      'RESD':'ohm/m as published, numerical proxy only, tool and units unresolved',
                      'PEF':'b/e','CALI':'in','RHOB':'g/cm3','DEPT':'m'},
               dt_resd_release=False,nonempty_nphi_wells=len(q95),nphi_q95_min_pct=float(q95.min()))
    a=a.sort_values(['WELL','DEPT','source']).copy()
    dup=a.duplicated(['WELL','DEPT'],keep=False)
    stats['duplicate_rows']=int(dup.sum())
    stats['duplicate_groups']=int(a[dup].groupby(['WELL','DEPT']).ngroups)
    stats['spacing']=a.groupby('WELL').DEPT.diff().round(5).value_counts().to_dict()
    bounds=read(CACHE/'folds.json')['bounds']
    a['NPHI']/=100
    qc=[]
    for col in COLS:
        lo,hi=bounds[col]
        raw=a[col]
        bad=raw.notna()&~raw.between(lo,hi)
        tab=pd.DataFrame({'well':a.WELL,'v':raw,'invalid':bad,'sentinel':raw.isin([-999,-999.25,-9999,-999.9,9999])})
        by=tab.groupby('well')
        summary=by.v.agg(['count','min','median','max','nunique'])
        summary['invalid']=by.invalid.sum()
        summary['sentinel']=by.sentinel.sum()
        summary['channel']=col
        qc.append(summary.reset_index())
        a.loc[bad,col]=np.nan
    a=a[~dup & np.isfinite(a.DEPT)].copy()
    check(not a.duplicated(['WELL','DEPT']).any(),'depth collision')
    stats['after_dedup']=len(a)
    stats['eligible_rhob']=int(a.RHOB.notna().sum())
    a['has_label']=a.pop('RHOB').notna()
    return a,stats,pd.concat(qc,ignore_index=True)

def cohort(a,primary):
    threshold,minimum=(5,512) if primary else (4,128)
    keep=a.has_label & (a[list(FIVE)].count(axis=1)>=threshold)
    b=a.loc[keep].copy()
    b['seg']=(b.WELL.ne(b.WELL.shift()) | (b.DEPT.diff()-.2).abs().gt(.001)).cumsum()
    b=b[b.groupby('seg').WELL.transform('size')>=minimum].reset_index(drop=True)
    check(b.groupby('seg').WELL.nunique().eq(1).all(),'segment crossing')
    check((b.groupby('seg').DEPT.diff().dropna()-.2).abs().max()<=.001,'sampling')
    seg=b.seg.to_numpy()
    s,p=layout(seg,128)
    s98,p98=layout(seg,98)
    check(np.array_equal(p,p98),'physical span support')
    z=b.iloc[p]
    check(z[['LAT','LON']].drop_duplicates().shape[0]==z.WELL.nunique(),'coordinate overlap')
    tab=[]
    for well,g in b.groupby('WELL'):
        score=z[z.WELL==well]
        check(len(score)>0,'well without endpoints')
        tab.append(dict(well=int(well),location=int(g.Location.iloc[0]),retained=len(g),points=len(score),
                  point_sha=digest(score.source),missing={n:int(score[n].isna().sum()) for n in FIVE},
                  segments=[dict(first=int(r.source.iloc[0]),last=int(r.source.iloc[-1]),rows=len(r),
                                 source_sha=digest(r.source)) for _,r in g.groupby('seg')]))
    expected=(18,38,38189,33363,30931) if primary else (86,379,321366,273233,250804)
    check((len(tab),b.seg.nunique(),len(b),len(s),len(p))==expected,'cohort drift')
    check(not primary or z.Location.eq(0).all(),'main must be onshore')
    return dict(source_sha=SOURCE_SHA,allow_test=False,minimum=minimum,min_inputs=threshold,
                matched=len(p),segments=int(b.seg.nunique()),windows128=len(s),windows98=len(s98),
                retained=len(b),candidate_rows=int(keep.sum()),n_wells=len(tab),points_sha=digest(z.source),
                rows_sha=digest(b.source),start_sha=digest(b.source.to_numpy()[s]),wells=tab),z

def build(out):
    out=Path(out)
    out.mkdir(exist_ok=True)
    a,stats,qc=audit_source()
    main,x=cohort(a,True)
    sens,y=cohort(a,False)
    first=set(x.WELL)
    second=set(y.WELL)
    check(first<second and set(x.source)<=set(y.source),'cohort inclusion')
    stats.update(extra_wells=sorted(map(int,second-first)),extra_well_points=int((~y.WELL.isin(first)).sum()),
                 nested=True,overlap_points=len(x))
    cover=pd.DataFrame({'well':sorted(map(int,a.WELL.unique()))})
    for name,frame in [('main',x),('sensitivity',y)]:
        cover[name]=cover.well.map(frame.WELL.value_counts()).fillna(0).astype(int)
    cover.to_csv(out/'eligibility.csv',index=False)
    qc.to_csv(out/'units.csv',index=False,float_format='%.9g')
    for name,obj in [('main',main),('sensitivity',sens),('quality',stats)]:
        write(out/(name+'.json'),obj)
    files=['eligibility.csv','units.csv','main.json','sensitivity.json','quality.json']
    write(out/'manifest.json',dict(files={k:sha(out/k) for k in files},source=SOURCE_SHA,allow_test=False))
    print('Brazil P0 only',[(q['n_wells'],q['matched'],q['windows128'],q['retained']) for q in (main,sens)])
    print('increment',len(stats['extra_wells']),stats['extra_well_points'],sha(out/'manifest.json'))

if __name__=='__main__':
    build(ROOT/'p0')
