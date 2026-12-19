"""Five-input Plan B with paired initialization and an explicit zero-target control."""
from contract import NETS,ARMS,check
from encoders import Encoder,Reversible
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class Local(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.kernels=nn.ModuleList([nn.Conv1d(d,d,k,groups=d,bias=False) for k in (3,9)])

    def forward(self,h):
        z=h.transpose(1,2)
        return h+.5*sum(layer(F.pad(z,(layer.kernel_size[0]-1,0))) for layer in self.kernels).transpose(1,2)

class Recovery(nn.Module):
    def __init__(self,name,arm,train):
        super().__init__()
        check(train['split']=='train','knots must be training-only')
        check((name in NETS and arm in ARMS) or (name=='SwiGLU' and arm in ('point','Reg-Seq2Seq')),'model-arm')
        self.name,self.arm,self.features=name,arm,train['names']
        d=52 if name=='RNN' else 60
        n=len(self.features)
        edges=[]
        for i in range(n):
            v=train['x'][train['active'][:,i],i]
            check(len(v)>0,'dormant channel')
            edges.append(np.quantile(v,np.linspace(.005,.995,10)))
        t=torch.tensor(np.stack(edges),dtype=torch.float32)
        self.register_buffer('left',t[:,:-1].contiguous())
        self.register_buffer('delta',t.diff().clamp_min(1e-5))
        self.proj=nn.Linear(10*n,d)
        self.mask_token=nn.Parameter(torch.zeros(n,d))
        self.up=nn.Linear(d,44)
        self.down=nn.Linear(22,d)
        self.point=nn.Linear(d,1)
        if name=='SwiGLU':
            return
        self.gate=nn.Parameter(torch.zeros(()))
        self.local=Local(d)
        self.drop=nn.Dropout(.1)
        self.readout=nn.Linear(d,1)
        if name in ('RNN','GRU','LSTM','BiLSTM'):
            bi=name=='BiLSTM'
            cls=getattr(nn,'LSTM' if bi else name)
            self.rnn=nn.ModuleList([cls(d,d//2 if bi else d,batch_first=True,bidirectional=bi) for _ in range(2)])
        else:
            self.pos=nn.Parameter(torch.randn(1,512,d)*.02)
            self.blocks=nn.ModuleList()
            for _ in range(2):
                block=Reversible(d,4) if name=='Reformer' else Encoder(name,d,4,.1)
                ff=block.g if name=='Reformer' else block.ff
                ff[1],ff[-1]=nn.Linear(d,256),nn.Linear(256,d)
                self.blocks.append(block)
            self.norm=nn.LayerNorm(d)
        if arm=='Imp-Masked':
            self.target_weight=nn.Parameter(torch.zeros(d,1))

    def pointwise(self,x,m):
        check(x.shape==m.shape and x.shape[-1]==len(self.features),'bad channels')
        z=x.masked_fill(~m,0)
        basis=((z.unsqueeze(-1)-self.left)/self.delta).clamp(0,1)-.5
        h=self.proj(torch.cat([(basis*m.unsqueeze(-1)).flatten(-2),m.float()],-1))
        h=h+(~m).float()@self.mask_token
        if self.arm=='Imp-Masked':
            h=h+F.linear(torch.zeros_like(x[...,:1]),self.target_weight)
        a,b=self.up(h).chunk(2,-1)
        return F.silu(h+self.down(F.silu(a)*b))

    def context(self,h):
        if hasattr(self,'rnn'):
            for layer in self.rnn:
                h=layer(self.drop(h))[0]
            return h
        h=self.drop(h+self.pos[:,:h.shape[1]])
        if self.name=='Reformer':
            a,b=h,h
            for layer in self.blocks:
                a,b=layer(a,b)
            h=(a+b)*.5
        else:
            for layer in self.blocks:
                h=layer(h)
        return self.norm(h)

    def forward(self,x,m):
        h=self.pointwise(x,m)
        p=self.point(h).squeeze(-1)
        if self.name=='SwiGLU':
            return p
        correction=self.readout(self.context(self.local(h))).squeeze(-1)
        return p+self.gate.tanh()*m.any(-1)*correction

def objective(pred,y,valid,arm):
    if arm in ARMS[:2]:
        j=-1 if arm=='Reg-Terminal' else (y.shape[1]-1)//2
        pred,y,valid=pred[:,j],y[:,j],valid[:,j]
    err=(pred.float()-y.float()).masked_fill(~valid,0)
    return err.square().sum()/valid.sum().clamp_min(1)
