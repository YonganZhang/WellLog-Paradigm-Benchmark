"""One resumable deterministic training path, with separate synthetic replay fixtures."""
from contract import *
from model import Recovery, objective
import copy,time,math
import torch
import pytorch_lightning as pl
from torch.optim.lr_scheduler import SequentialLR,LinearLR,CosineAnnealingLR

def seed_for(c,which):
    return key(c['dataset'],c['fold'],c['seed'],0,which)

def deterministic():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision('highest')

class Data(pl.LightningDataModule):
    def __init__(self,c,batches,device):
        super().__init__()
        self.c,self.b=c,batches
        a,b=batches['train'],batches['val']
        check(set(a['well']).isdisjoint(b['well']),'well leakage')
        check(not np.intersect1d(a['id'],b['id']).size,'depth overlap')
        for k,u in batches.items():
            check(u['split']==k and list(u['names'])==c['features'] and u['target']==c['target']
                  and u['fold']==c['fold'] and u['t']==c['t'] and u['dataset']==c['dataset'],'schema drift')
        self.arr={k:[torch.from_numpy(b[col]).to(device) for col in ('x','active','y','valid')] for k,b in batches.items()}
        self.offset=torch.arange(c['t'],device=device)

    def iterate(self,split,order):
        x,m,y,v=self.arr[split]
        for s in torch.from_numpy(order).to(x.device).split(self.c['batch']):
            ii=s if self.c['arm']=='point' else s[:,None]+self.offset
            yield x[ii],m[ii],y[ii],v[ii],s

class Learner(pl.LightningModule):
    def __init__(self,c,train):
        super().__init__()
        self.c=c
        self.net=Recovery(c['model'],c['arm'],train)
    def forward(self,x,m):
        return self.net(x,m)
    def configure_optimizers(self):
        c=self.c
        groups=[dict(params=[p for p in self.parameters() if (p.ndim>1)==flag],
                     weight_decay=c['decay'] if flag else 0.) for flag in (True,False)]
        opt=torch.optim.AdamW(groups,lr=c['lr'])
        n=c['warmup']
        w=LinearLR(opt,start_factor=.15,total_iters=n)
        cos=CosineAnnealingLR(opt,T_max=c['epochs']-n,eta_min=c['eta_min'])
        return opt,SequentialLR(opt,[w,cos],milestones=[n])

def clip_shared(net):
    """Reduce the identical ordered gradient vector in all arms, excluding the structural zero."""
    params=[param for name,param in net.named_parameters() if name!='net.target_weight']
    return torch.nn.utils.clip_grad_norm_(params,5.)

def save(p,obj):
    tmp=p.with_suffix('.partial')
    torch.save(obj,tmp)
    tmp.replace(p)

@torch.inference_mode()
def predict(data,model):
    model.eval()
    b=data.b['val']
    arm=data.c['arm']
    ids=b['points'] if arm=='point' else b['starts']
    z=torch.cat([model(x,m) for x,m,*_ in data.iterate('val',ids)]).cpu().numpy()
    return views(b,z,arm)

def train(c,batches,path,device,identity,deadline=math.inf,pause_at=None):
    deterministic()
    data=Data(c,batches,device)
    tr,v=data.b['train'],data.b['val']
    gpu=device=='cuda'
    job=os.environ.get('SLURM_JOB_ID','fixture')
    path.mkdir(parents=True,exist_ok=True)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    pl.seed_everything(seed_for(c,'init')%(2**32),workers=True,verbose=False)
    torch.manual_seed(seed_for(c,'init'))
    model=Learner(c,tr).to(device)
    ema=copy.deepcopy(model.net).eval().requires_grad_(False)
    opt,sch=model.configure_optimizers()
    torch.manual_seed(seed_for(c,'dropout'))
    history,spent,peak,steps,best=[],0.,0,0,None
    last=path/'last.pt'
    if last.exists():
        state=torch.load(last,weights_only=True,map_location='cpu')
        check(state['identity']==identity and state['config']==c,'checkpoint identity')
        for obj,name in [(model,'model'),(ema,'ema'),(opt,'optimizer'),(sch,'scheduler')]:
            obj.load_state_dict(state[name])
        history,spent,peak,steps,best=[state[k] for k in ('history','spent','peak','steps','best')]
        check(steps==sum(h['steps'] for h in history),'resume cursor')
        torch.set_rng_state(state['rng'])
        if gpu:
            torch.cuda.set_rng_state(state['cuda_rng'])
    def winner():
        return min(history,key=lambda x:x['score'])
    def stop():
        n=len(history)
        return n>=c['epochs'] or (n>=c['minimum'] and n-winner()['epoch']>=c['patience'])
    def elapsed():
        return spent+time.monotonic()-start
    while not stop():
        e=len(history)+1
        est=max([r['seconds'] for r in history],default=60 if c['model']=='Reformer' else 12)
        if time.monotonic()+est*1.5>=deadline or (ROOT/'HOLD').exists():
            return False
        tick=time.monotonic()
        ids,order=schedule(tr,c['arm'],c['seed'],e,c['stride'])
        model.train()
        seen=[]
        total=torch.zeros((),device=device)
        lr=opt.param_groups[0]['lr']
        for x,m,y,valid,s in data.iterate('train',order):
            opt.zero_grad(set_to_none=True)
            loss=objective(model(x,m),y,valid,c['arm'])
            loss.backward()
            clip_shared(model)
            opt.step()
            steps+=1
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),list(model.net.parameters()),1-c['ema'])
            seen.append(s)
            total+=loss.detach()*len(s)
        cov=receipt(ids,order,[s.cpu().numpy() for s in seen],c['batch'])
        sch.step()
        out=predict(data,ema)
        metrics={name:scores(v,y) for name,y in out.items()}
        row=dict(epoch=e,job=job,**cov,lr=lr,seconds=time.monotonic()-tick,
                 train_mse=float(total.item()/len(order)),score=metrics[c['select']]['well'],
                 views={k:r['well'] for k,r in metrics.items()})
        check(math.isfinite(row['train_mse']),'training divergence')
        history.append(row)
        if winner()['epoch']==e:
            best={k:t.detach().cpu().clone() for k,t in ema.state_dict().items()}
        if gpu:
            peak=max(peak,torch.cuda.max_memory_allocated())
        save(last,dict(config=c,identity=identity,model=model.state_dict(),ema=ema.state_dict(),
            optimizer=opt.state_dict(),scheduler=sch.state_dict(),steps=steps,history=history,
            spent=elapsed(),peak=peak,best=best,rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if gpu else None))
        write(path/'history.json',history)
        if gpu:
            print(path.name,e,row['score'],row['unique'],row['seconds'],flush=True)
        if pause_at==e:
            return False
    write(path/'history.json',history)
    ema.load_state_dict(best)
    out=predict(data,ema)
    scores_v={k:scores(v,y) for k,y in out.items()}
    check(abs(scores_v[c['select']]['well']-winner()['score'])<=1e-7,'best replay')
    save(path/'best.pt',best)
    tmp=path/'partial.npz'
    np.savez(tmp,source=v['id'][v['points']],**out)
    tmp.replace(path/'predictions.npz')
    write(path/'done.json',dict(identity=identity,config=c,metrics=scores_v,steps=steps,epochs=len(history),
          best=winner()['epoch'],seconds=elapsed(),peak_bytes=peak,params=sum(p.numel() for p in model.parameters()),
          device=torch.cuda.get_device_name() if gpu else 'CPU-fixture',split='val',
          files={name:sha(path/name) for name in ['best.pt','history.json','predictions.npz','last.pt']}))
    return True
