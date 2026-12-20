"""Fit FORCE controls and isolated local folds, or predict without labels."""
import time
started=time.monotonic()
from basin import *
from contract import views
import fcntl,pickle

def jobs(stage):
    check(stage in ('source3','zero','local'),'stage')
    local=stage=='local'
    for drop in (('DT_RESD',) if stage=='source3' else DROPS):
        for tag,c in configs(local,drop):
            yield tag,c

def predpath(tag,t):
    return E/'predictions'/f'{tag}_t{t}.npz'

def read_pred(tag,c,t):
    p=predpath(tag,t)
    rec=read(p.with_suffix('.json'))
    check(rec['protocol']==sha(P) and rec['model']==sha(modeldir(tag)/'done.json') and rec['t']==t
          and rec['tag']==tag and rec['prediction']==sha(p),'artifact binding')
    return rec

def infer(c,d,tr,b,device):
    check('y' not in b and b['names']==tr['names'] and b['split']=='held','prediction isolation')
    if c['model']=='XGBoost':
        from controls import design
        x,cols=design(b,c['mode'])
        check(cols==read(d/'done.json')['features'],'XGBoost features')
        with (d/'model.pkl').open('rb') as fp:m=pickle.load(fp)
        return {'point':m.predict(x)}
    import torch
    from model import Recovery
    net=Recovery(c['model'],c['arm'],tr)
    net.load_state_dict(torch.load(d/'best.pt',weights_only=True,map_location='cpu'),strict=True)
    net.to(device).eval()
    with torch.inference_mode():
        x=torch.from_numpy(b['x']).to(device)
        mask=torch.from_numpy(b['active']).to(device)
        point=c['arm']=='point'
        ids=b['points'] if point else b['starts']
        pieces=[]
        offset=torch.arange(b['t'],device=device)
        for i in torch.from_numpy(ids).to(device).split(c['batch']):
            q=i if point else i[:,None]+offset
            pieces.append(net(x[q],mask[q]))
        z=torch.cat(pieces).cpu().numpy()
    return views(b,z,c['arm'])

def make_prediction(tag,c,t,device):
    p=predpath(tag,t)
    if p.with_suffix('.json').exists():
        read_pred(tag,c,t)
        return
    d=modeldir(tag)
    proof=modelproof(tag,c)
    f,drop=c['fold'],c['drop']
    if c['dataset']=='FORCE':
        frozen=read(SOURCE)
        check(proof==frozen['proofs'][tag],'source weights changed')
        tr=batches(f,drop)['train']
        sc=scaler(tr)
        check(sc==frozen['scalers'][f'{f}/{drop}'],'source scaler')
        b=batch(raw(),f,drop,t,sc,'held')
        check(digest(b['id'][b['points']])==read(M)['points_sha'],'P0 support')
    else:
        data=local_batches(f,drop)
        tr,b=data['train'],data['held']
        check(not set(b['well'])&set(np.r_[tr['well'],data['val']['well']]),'well split')
    outputs=infer(c,d,tr,b,device)
    check(all(y.shape==b['points'].shape and np.isfinite(y).all() for y in outputs.values()),'prediction')
    physical={k:y.astype('float64')*tr['scale']+tr['mean'] for k,y in outputs.items()}
    p.parent.mkdir(exist_ok=True)
    tmp=p.with_suffix('.tmp.npz')
    np.savez(tmp,source=b['id'][b['points']],**physical)
    tmp.replace(p)
    write(p.with_suffix('.json'),dict(protocol=sha(P),model=proof,prediction=sha(p),tag=tag,t=t,
          scaler=scaler(tr),device=device,job=os.getenv('SLURM_JOB_ID','cpu')))
    print('PREDICTED',tag,t,flush=True)

def fit(tag,c,device,deadline):
    d=modeldir(tag)
    check(d.parent==E/'runs','refuse source modification')
    if (d/'done.json').exists():
        modelproof(tag,c)
        return True
    f,drop=c['fold'],c['drop']
    split=local_batches(f,drop) if c['dataset']=='Brazil' else batches(f,drop)
    data={k:split[k] for k in ('train','val')}
    d.mkdir(parents=True,exist_ok=True)
    if c['model']=='XGBoost':
        from baseline import run
        run(c,data['train'],data['val'],d,sha(P))
    else:
        import engine
        bind(d,c,data['train'])
        if not engine.train(c,data,d,device,sha(P),deadline):return False
    modelproof(tag,c)
    print('FIT',tag,flush=True)
    return True

def main():
    import argparse,engine,torch
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['source3','zero','local'])
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args()
    authorize()
    check(args.device=='cpu' or torch.cuda.is_available(),'CUDA unavailable')
    engine.deterministic()
    if args.stage=='zero':seal_models()
    if args.stage=='local':ready_zero()
    for tag,c in jobs(args.stage):
        device='cpu' if c['model']=='XGBoost' else args.device
        if args.stage!='zero':
            check(fit(tag,c,device,math.inf),'incomplete fit')
        if args.stage!='source3':
            for t in ([128,98] if args.stage=='zero' else [128]):
                make_prediction(tag,c,t,device)

if __name__=='__main__':main()
