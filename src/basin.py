"""Separate authorization for the 18-well cohort. FORCE outer folds stay inaccessible."""
from contract import ROOT,read,write,check,sha,np,Path,FIVE,BRAZIL,CACHE,SEEDS,layout,training_ids,digest,load,names
from registry import config,canonical_sha,verify
from itertools import product
from functools import lru_cache
import pandas as pd
import json,math,sys,os
E=ROOT/'external18'
P=E/'protocol.json'
M=ROOT/'p0/main.json'
SOURCE=E/'source-seal.json'
ZERO=E/'zero-seal.json'
DROPS=('','DT_RESD')
ARMS=[('GRU','Reg-Terminal'),('GRU','Reg-Seq2Seq'),('Transformer','Reg-Terminal'),('Transformer','Reg-Seq2Seq'),('SwiGLU','point')]
MODES=('point','centered','overlap')
UNITS='Bione et al. (2024), CC BY 4.0, https://zenodo.org/records/10680486 . NPHI percent divided by 100. DT in µs/ft is a sonic proxy with wave type unconfirmed. RESD is documented as ohm/m. No conversion to Ω·m is asserted. DT_RESD removes both in training and inference. RHOB in g/cm³.'
def grid():
    for f in range(5):
        for seed,(m,a) in product(SEEDS,ARMS):
            yield f,seed,m,a,''
        for mode in MODES:yield f,42,'XGBoost','point',mode

def configs(local,drop):
    for f,seed,m,a,mode in grid():
        c=config(m,a,f,seed,drop=drop)
        if local:c.update(dataset='Brazil')
        if mode:c.update(epochs=0,mode=mode)
        tag=f"{c['dataset']}_{drop or 'five'}_{m}_{mode or a}_f{f}_s{seed}"
        yield tag,c

def folds():
    groups=[[] for _ in range(5)]
    n=[0]*5
    for w in sorted(read(M)['wells'],key=lambda z:(-z['points'],z['well'])):
        f=min(range(5),key=lambda j:(n[j],j))
        groups[f].append(w['well'])
        n[f]+=w['points']
    return groups

def plan():
    reg=verify()
    main=read(M)
    check(main['n_wells']==18 and main['matched']==30931 and main['segments']==38,'cohort')
    base={}
    primary={**{k:v['config'] for k,v in reg['tasks'].items() if v['stage'] in ('core','pilot')},**reg['controls']}
    for tag,c in configs(False,''):
        k,=[k for k,v in primary.items() if v==c]
        base[tag]=k
    return dict(scope='18 onshore wells only. FORCE outer prohibited. No external fitting until zero seal.',
      freeze=sha(ROOT/'freeze.json'),main=sha(M),source=main['source_sha'],units=UNITS,base=base,
      plans={tag:c for local in (False,True) for drop in DROPS for tag,c in configs(local,drop)},
      files={p.name:sha(p) for p in [ROOT/name for name in ['basin.py','basin_fit.py','basin_score.py']]},
      folds=folds(),inner_val='(heldout fold + 1) mod 5. Train only on other three folds.',
      windows=[128,98],local_windows=[128],primary='T=128. Identical P0 depth support. Center and overlap are separate readouts. No selection by external RMSE.',
      statistic='RMSE per well in physical units, average seeds then source folds per well, then equal wells. Paired 95% percentile bootstrap over wells (10000, PCG64 20261218), Holm over two two-sided Wilcoxon tests per dataset for full-input T128 terminal contrasts. No population inference under spatial dependence.',
      roles=['source3','zero','local'])

def authorize():
    check(not any(p.exists() for p in [ROOT/'HOLD',ROOT.parent/'HOLD',E/'HOLD']),'paused')
    check(read(P)==plan(),'protocol drift')
    return sha(P)

def modeldir(tag):
    if tag in read(P)['base']:return ROOT/'runs'/read(P)['base'][tag]
    return E/'runs'/tag

def modelproof(tag,c):
    d=modeldir(tag)
    rec=read(d/'done.json')
    identity=sha(ROOT/'freeze.json') if tag in read(P)['base'] else sha(P)
    check(rec['identity']==identity and rec['config']==c and rec['split']=='val','model binding '+tag)
    check(all(sha(d/file)==h for file,h in rec['files'].items()),'model digest')
    return sha(d/'done.json')

def scaler(b):
    return {k:b[k] for k in ('x_mean','x_scale','mean','scale')}

@lru_cache(maxsize=4)
def batches(f,drop):
    return {s:load(s,f,128,'RHOB',drop) for s in ('train','val')}

def seal_models():
    ident=authorize()
    proofs={tag:modelproof(tag,c) for drop in DROPS for tag,c in configs(False,drop)}
    transforms={f'{f}/{drop}':scaler(batches(f,drop)['train']) for f in range(5) for drop in DROPS}
    item=dict(protocol=ident,force=sha(ROOT/'freeze.json'),proofs=proofs,scalers=transforms)
    check(len(proofs)==180,'source model count')
    if not SOURCE.exists():write(SOURCE,item)
    check(read(SOURCE)==item,'source seal drift')
    return sha(SOURCE)

def ready_zero():
    r=read(ZERO)
    check(r['protocol']==sha(P) and r['source']==sha(SOURCE) and r['fits']==180,'zero seal')
    check(all(sha(E/k)==v for k,v in r['files'].items()),'sealed zero results')
    return sha(ZERO)

@lru_cache(None)
def raw():
    check(sha(BRAZIL)==read(P)['source'],'raw checksum')
    ids=[];segments=[]
    for w in read(M)['wells']:
        for s in w['segments']:
            i=np.arange(s['first'],s['last']+1)
            check(len(i)==s['rows'] and digest(i)==s['source_sha'],'segment ids')
            ids.extend(i)
            segments.extend([len(ids)]*len(i))
    a=pd.read_csv(BRAZIL,usecols=['WELL','DEPT','NPHI','CALI','RESD','DT','PEF']).iloc[ids].copy()
    a=a.rename(columns={'DT':'DTC','RESD':'RDEP'})
    a['seg']=segments
    a['NPHI']/=100
    for k in FIVE:check(a[k].between(*read(CACHE/'folds.json')['bounds'][k]).all(),'units '+k)
    check(a.groupby('seg').WELL.nunique().max()==1 and (a.groupby('seg').DEPT.diff().dropna()-.2).abs().max()<=.001,'gaps')
    s,p=layout(np.asarray(segments),128)
    check(digest(ids)==read(M)['rows_sha'] and digest(a.index.to_numpy()[p])==read(M)['points_sha'],'support')
    check(set(a.WELL)==set(sum(read(P)['folds'],[])),'wells')
    return a

def labels():
    check((E/'zero-predictions.json').exists() and read(E/'zero-predictions.json')['source']==sha(SOURCE),'predictions first')
    y=pd.read_csv(BRAZIL,usecols=['RHOB']).RHOB.loc[raw().index]
    check(y.between(*read(CACHE/'folds.json')['bounds']['RHOB']).all(),'target range')
    return y

def batch(frame,f,drop,t,scale,split,y=None):
    fields=names('RHOB',drop)
    x=(frame[list(fields)].to_numpy()-scale['x_mean'])/scale['x_scale']
    check(np.isfinite(x).all() and 'RHOB' not in frame,'features only')
    seg=frame.seg.to_numpy()
    s,p=layout(seg,t)
    b=dict(x=x.astype('float32'),active=np.ones_like(x,dtype=bool),names=fields,starts=s,points=p,
           well=frame.WELL.to_numpy(),segment=seg,id=frame.index.to_numpy(),t=t,split=split,target='RHOB',
           fold=f,dataset='Brazil',**scale)
    if y is not None:
        check(split in ('train','val'),'no labels for prediction')
        b.update(y=((y.loc[frame.index].to_numpy()-scale['mean'])/scale['scale']).astype('float32'),valid=np.ones(len(frame),bool))
    return b

@lru_cache(maxsize=4)
def local_batches(f,drop):
    ready_zero()
    a=raw(); y=labels()
    groups=read(P)['folds']
    test=a[a.WELL.isin(groups[f])]
    val=a[a.WELL.isin(groups[(f+1)%5])]
    tr=a[~a.WELL.isin(groups[f]+groups[(f+1)%5])]
    check(len(tr)+len(val)+len(test)==len(a) and not set(test.WELL)&set(tr.WELL),'fold separation')
    xx=tr[list(names('RHOB',drop))].to_numpy()
    yy=y.loc[tr.index].to_numpy()
    sc=dict(x_mean=xx.mean(0).tolist(),x_scale=xx.std(0).tolist(),mean=float(yy.mean()),scale=float(yy.std()))
    check(min(sc['x_scale']+[sc['scale']])>0,'local scaler')
    return dict(train=batch(tr,f,drop,128,sc,'train',y),val=batch(val,f,drop,128,sc,'val',y),
                held=batch(test,f,drop,128,sc,'held'))

def bind(d,c,b):
    check(c==read(P)['plans'][d.name] and b['split']=='train','binding')
    write(d/'structure_gate.json',dict(config_sha256=canonical_sha(c),protocol=sha(P)))

if __name__=='__main__':
    (E/'runs').mkdir(parents=True,exist_ok=True)
    if not P.exists():write(P,plan())
    print('Brazil protocol',authorize())
