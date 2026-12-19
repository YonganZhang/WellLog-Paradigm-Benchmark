import pytest,copy,torch
from engine import *
from registry import config
from model import Recovery,objective

@pytest.mark.parametrize('model',NETS)
def test_forward_gradient_and_update(samples,model):
    a=samples['train']
    x=torch.from_numpy(a['x'][:256].reshape(2,128,5))
    m=torch.from_numpy(a['active'][:256].reshape(2,128,5))
    y=torch.from_numpy(a['y'][:256].reshape(2,128))
    valid=torch.ones_like(y,dtype=torch.bool)
    states=[]
    for arm in DENSE:
        torch.manual_seed(123)
        net=Recovery(model,arm,a)
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        with torch.no_grad():net.gate.fill_(.15)
        torch.manual_seed(456)
        p=net(x,m)
        loss=objective(p,y,valid,arm)
        loss.backward()
        if arm=='Imp-Masked':assert net.target_weight.grad.count_nonzero()==0
        grads={k:v.grad.clone() for k,v in net.named_parameters() if k!='target_weight'}
        opt.step()
        states.append([p,grads,net.state_dict()])
    l,r=states
    assert torch.equal(l[0],r[0])
    for i in (1,2):
        for k in l[i]:assert torch.equal(l[i][k],r[i][k]),k

def equal_tree(x,y):
    if isinstance(x,torch.Tensor):
        assert torch.equal(x,y)
    elif isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:equal_tree(x[k],y[k])
    elif isinstance(x,(list,tuple)):
        assert len(x)==len(y)
        for u,v in zip(x,y):equal_tree(u,v)
    else:assert x==y

@pytest.mark.parametrize('model,arm',[('GRU',ARMS[0]),('BiLSTM',ARMS[1]),('Transformer',ARMS[2]),
                                      ('Transformer',ARMS[3]),('SwiGLU','point')])
def test_resume(samples,tmp_path,model,arm):
    c=config(model,arm)
    c.update(batch=32,epochs=3,warmup=1,minimum=3)
    # Short synthetic fixtures only. No FORCE model fitting on CPU.
    for b in samples.values():
        b['points']=b['points'][:10]
        # Both required anchors must remain addressable; retain full start list.
        b['starts']=layout(b['segment'],128)[0][:79]
    d=tmp_path/'one'
    e=tmp_path/'two'
    assert train(c,samples,d,'cpu','fixture')
    assert not train(c,samples,e,'cpu','fixture',pause_at=1)
    with pytest.raises(ValueError):train(c,samples,e,'cpu','wrong')
    assert train(c,samples,e,'cpu','fixture')
    l,r=[torch.load(p/'last.pt',weights_only=True) for p in (d,e)]
    for k in ('model','ema','optimizer','scheduler','steps','rng','best'):
        equal_tree(l[k],r[k])
    u,v=[read(p/'done.json') for p in (d,e)]
    assert u['metrics']==v['metrics'] and u['best']==v['best']
    with np.load(d/'predictions.npz') as x,np.load(e/'predictions.npz') as y:
        for k in x.files:np.testing.assert_array_equal(x[k],y[k])
    from evaluate import audit,export
    rows=audit(e,c,'fixture',list(samples.values()))
    assert export(rows,tmp_path/'replay.csv')==len(rows)
    wrong=dict(c,seed=45)
    with pytest.raises(ValueError):audit(e,wrong,'fixture',list(samples.values()))
    data=Data(c,samples,'cpu')
    net=Recovery(model,arm,samples['train'])
    net.load_state_dict(l['best'])
    old=predict(data,net)
    data.arr['val'][2].fill_(1000)
    for k,z in predict(data,net).items():np.testing.assert_array_equal(old[k],z)

def test_single_point_and_mask(samples):
    b=samples['train']
    net=Recovery('SwiGLU','point',b)
    x=torch.from_numpy(b['x']).unsqueeze(0)
    m=torch.from_numpy(b['active']).unsqueeze(0)
    y=net(x,m)
    assert torch.equal(y,net(x.masked_fill(~m,100),m))
    x[:,10:]=100
    assert torch.equal(y[:,:10],net(x,m)[:,:10])
    z=torch.ones((1,128))
    v=z.bool()
    v[:,4]=False
    z[:,4]=9999
    assert objective(z,torch.zeros_like(z),v,ARMS[2])==1
