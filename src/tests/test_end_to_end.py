from contract import *
from registry import config,controls,matrix,label,card,bind,verify
from evaluate import audit,export
import torch,pytest
from engine import train
from model import Recovery
from collections import Counter
import baseline

def test_classical_receipts(samples,tmp_path):
    a,v=samples.values()
    v['x_mean']=[90.,0.,0.,0.,0.]
    v['x_scale']=[1.]*5
    rows=[]
    for k,c in controls().items():
        if c['fold']==0 and c['seed']==42:
            path=tmp_path/k
            baseline.run(c,a,v,path,'fixture',trees=4)
            rows+=audit(path,c,'fixture',[a,v])
    assert len(rows)==18
    assert export(rows,tmp_path/'cpu.csv')==len(rows)

@pytest.mark.parametrize('name',['Informer','GRU'])
def test_paired_ema_and_resume(samples,tmp_path,name):
    for arm in DENSE:
        c=config(name,arm)
        c.update(epochs=2,minimum=2,warmup=1,batch=16)
        for b in samples.values():
            b['starts']=b['starts'][:79]
            b['points']=b['points'][:10]
        p=tmp_path/arm
        assert not train(c,samples,p,'cpu','fixture',pause_at=1)
        assert train(c,samples,p,'cpu','fixture')
    a,b=[torch.load(tmp_path/k/'last.pt',weights_only=True) for k in DENSE]
    for k in ('model','ema','best'):
        for j,x in a[k].items():
            torch.testing.assert_close(x,b[k][j],atol=1e-6,rtol=1e-6)
    with np.load(tmp_path/DENSE[0]/'predictions.npz') as x,np.load(tmp_path/DENSE[1]/'predictions.npz') as y:
        for k in x.files:np.testing.assert_allclose(x[k],y[k],atol=1e-6,rtol=1e-6)

def test_registry(tmp_path):
    cells=list(matrix())
    assert len(set(label(c) for _,c in cells))==len(cells)
    main=[c for s,c in cells if s in ('pilot','core') and c['model'] in NETS]
    assert Counter(c['arm'] for c in main)=={arm:105 for arm in ARMS}
    assert all(c['features']==list(FIVE) and c['allow_test'] is False for c in main)
    assert len(controls())==55
    c=main[0]
    bind(tmp_path,dict(config=c,card=card(c)))
    if (ROOT/'freeze.json').exists():
        reg=verify()
        from structure_gate import validate_card,canonical_sha
        for k,entry in reg['tasks'].items():
            assert not validate_card(entry['card'])
            assert entry['card']['config_sha256']==canonical_sha(entry['config'])

def test_force_manifest():
    from audit_data import screen
    assert screen()==read(ROOT/'p0/force.json')

def test_actual_shapes():
    for t in (50,98,128):
        b=load('train',t=t)
        x,m=(torch.from_numpy(b[k][:2*t].reshape(2,t,-1)) for k in ('x','active'))
        for model in NETS:
            net=Recovery(model,ARMS[0],b).eval()
            with torch.no_grad():
                assert torch.equal(net(x,m),net.point(net.pointwise(x,m)).squeeze(-1))
                net.gate.fill_(.1)
                assert net(x,m).shape==(2,t)
                if model in ('RNN','GRU','LSTM'):
                    q=x.clone()
                    q[:,t//2:]+=5
                    torch.testing.assert_close(net(x,m)[:,:t//2],net(q,m)[:,:t//2],atol=0,rtol=0)
    for _,c in matrix():
        if c['fold'] or c['seed']!=42 or c['model'] not in ['GRU','Transformer','SwiGLU']:continue
        b=load('train',t=c['t'],target=c['target'],drop=c['drop'])
        model=Recovery(c['model'],c['arm'],b)
        n=c['t']
        x,m=(torch.from_numpy(b[k][:n]).unsqueeze(0) for k in ('x','active'))
        assert torch.isfinite(model(x,m)).all()
