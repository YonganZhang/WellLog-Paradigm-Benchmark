"""Explicitly separate registered training from tests and from inference."""
from contract import *
from itertools import product
from importlib.metadata import version
from functools import lru_cache
from pathlib import Path
import math
def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def validate_card(item):
    axis=item['single_axis']
    return [k for k,bad in [('budget',axis['budget_steps']<=0),('seed',len(axis['seeds'])!=1),
          ('hash',len(item['config_sha256'])!=64)] if bad]

PAIRED=(ARMS[0],ARMS[2])

def config(model,arm,fold=0,seed=42,target='RHOB',t=128,drop='',stride=1,lr=.001,fixed=False):
    return dict(dataset='FORCE',fold=fold,seed=seed,model=model,arm=arm,target=target,t=t,
                features=list(names(target,drop)),drop=drop,stride=stride,lr=lr,batch=512,
                epochs=15 if fixed else 40,minimum=15 if fixed else 12,patience=9,
                warmup=3,eta_min=.00002,decay=.0001,ema=.995,allow_test=False,select=select(arm))

def matrix():
    for f,s in product(range(5),SEEDS):
        for m,arm in product(NETS,ARMS):
            stage='pilot' if (f,s)==(0,42) and m in ('Informer','GRU') else 'core'
            yield stage,config(m,arm,f,s)
        for objective in ('point','Reg-Seq2Seq'):
            yield 'core',config('SwiGLU',objective,f,s)
        for model,arm in product(('GRU','Transformer'),ARMS[:3]):
            yield 'length',config(model,arm,f,s,t=50)
        for target,arm in product(TARGETS[1:],PAIRED):
            yield 'targets',config('Transformer',arm,f,s,target=target)
        for arm in PAIRED:
            for change in ({},{'stride':8},{'drop':'PEF'},{'drop':'CALI'},{'lr':.0005},{'lr':.002}):
                yield 'sensitivity',config('GRU',arm,f,s,fixed=True,**change)

def label(c):
    return '{dataset}_{target}_{model}_{arm}_t{t}_f{fold}_s{seed}_d{drop}_i{stride}_lr{lr}_e{epochs}'.format(**c)

def controls():
    out={}
    for fold in range(5):
        for model in ('Persistence','Gardner','Ridge','LinearSVR','RF','XGBoost'):
            for mode in (('point','past','centered','overlap') if model=='XGBoost' else ('point',)):
                for seed in (SEEDS if model=='RF' else (42,)):
                    c=config(model,'point',fold,seed)
                    c.update(mode=mode,select='point',epochs=0)
                    out[label(c)+'_'+mode]=c
    return out

def files():
    paths=list(ROOT.glob('*.py'))+list((ROOT/'tests').glob('*.py'))+[
        ROOT/'PROTOCOL.md',CACHE/'folds.json',CACHE/'partitions.npz']
    return {os.path.relpath(p,ROOT):sha(p) for p in paths}

def runtime():
    return {k:version(k) for k in ['numpy','pandas','torch','pytorch-lightning','xgboost-cpu','scikit-learn']}

@lru_cache(None)
def counts(fold,target,t,arm):
    b=load('train',fold,t,target)
    return len(training_ids(b,arm)),len(b['points'])

def card(c):
    n,_=counts(c['fold'],c['target'],c['t'],c['arm'])
    return dict(schema='structure-judgment/v1',target_model=label(c),
        failure_mode='Overlap averaging and dense supervision confound historical comparisons.',
        failure_evidence='Fold 0 Informer terminal 0.091866 and overlap 0.088469 on shared weights.',
        structure_map='Named curves and masks, train knots, point SwiGLU, optional gated sequence encoder.',
        mechanism_hypothesis='Paired terminal readouts isolate training objective changes.',
        candidate_positions=[dict(id='pre',name='pre-encoder',why='Preserve B5 local encoding'),
                             dict(id='none',name='point only',why='Isolate sequence context')],
        single_axis=dict(axis='mechanism',baseline='paired readout and fixed training schema',
            budget_steps=math.ceil(n/c['batch'])*c['epochs'],seeds=[c['seed']],
            primary_metric='well macro RMSE',success_threshold='Report signed paired effects, including regressions'),
        falsification='No masking claim from a constant zero target channel.',config_sha256=canonical_sha(c))

def freeze():
    entries={}
    for stage,c in matrix():
        token=label(c)
        check(token not in entries,'duplicate identity')
        entries[token]=dict(stage=stage,config=c,card=card(c))
    return dict(tasks=entries,files=files(),versions=runtime(),blind=True,controls=controls())

def verify():
    reg=read(ROOT/'freeze.json')
    check(reg['blind'] is True and reg['files']==files() and reg['versions']==runtime(),'manifest drift')
    check(all(v['card']['config_sha256']==canonical_sha(v['config']) and not validate_card(v['card'])
              for v in reg['tasks'].values()),'task metadata')
    check({label(c):(s,c) for s,c in matrix()}=={k:(v['stage'],v['config']) for k,v in reg['tasks'].items()},'registry')
    check(reg['controls']==controls(),'baseline registry')
    return reg

def bind(path,entry):
    c=entry['config']
    dest=path/'judgment.json'
    if not dest.exists():
        write(dest,entry['card'])
    check(read(dest)==entry['card'],'card drift')
    n,_=counts(c['fold'],c['target'],c['t'],c['arm'])
    item=entry['card']
    check(not validate_card(item) and item['config_sha256']==canonical_sha(c)
          and item['single_axis']['seeds']==[c['seed']]
          and item['single_axis']['budget_steps']==math.ceil(n/c['batch'])*c['epochs'],'configuration')
    write(path/'structure_gate.json',dict(config_sha256=canonical_sha(c),judgment_sha256=sha(dest)))

if __name__=='__main__':
    dest=ROOT/'freeze.json'
    check(not dest.exists(),'freeze already exists')
    data=freeze()
    write(dest,data)
    print('registered',len(verify()['tasks']),sha(dest))
