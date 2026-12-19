import numpy as np,pytest,hashlib,itertools
from contract import *
from controls import design,bounds,fit_tree,MODES,shapley
from brazil import build

def test_all_rng_streams():
    domain=list(itertools.product(('FORCE','Brazil'),range(5),SEEDS,range(1,41)))
    hashes=set()
    for args in domain:
        rng=np.random.Generator(np.random.PCG64(key(*args)))
        hashes.add(digest(rng.permutation(161814)))
    assert len(hashes)==len(domain)==1200
    keys=[key(*q,r) for q in domain for r in ['order','init','dropout']]
    assert len(set(keys))==len(keys)
    assert key('FORCE',0,42,3)!=key('FORCE',0,43,2)
    assert key('FORCE',0,42,3)==key('FORCE',0,42,3)

def test_coverage():
    for fold in range(5):
        a=load('train',fold)
        ids,o=schedule(a,ARMS[0],42,1)
        for arm in ARMS:
            assert np.array_equal(o,schedule(a,arm,42,1)[1])
        assert np.array_equal(np.sort(o),a['starts'])
        seen=list(np.split(o,np.arange(512,len(o),512)))
        r=receipt(ids,o,seen,512)
        if fold==0:
            assert (r['visits'],r['steps'],r['last'])==(161814,317,22)
        with pytest.raises(ValueError):receipt(ids,o,seen[:-1],512)
        bad=o.copy()
        bad[0]=bad[1]
        with pytest.raises(ValueError):receipt(ids,o,[bad],len(o))
        u,q=schedule(a,ARMS[0],42,1,8)
        assert len(q)==len(o) and np.array_equal(np.sort(q[:len(u)]),u)
        assert len(u)<len(o) and np.array_equal(np.unique(q),u)

def test_blind_and_brazil(tmp_path):
    for kwargs in [dict(split='test'),dict(split='train',allow_test=True),
                   dict(split='val',dataset='Brazil'),dict(split='test',dataset='Brazil',allow_test=True)]:
        with pytest.raises(PermissionError):load(**kwargs)
    build(tmp_path)
    assert sha(tmp_path/'manifest.json')==sha(ROOT/'p0/manifest.json')
    for f,h in read(tmp_path/'manifest.json')['files'].items():
        assert h==sha(ROOT/'p0'/f)==sha(tmp_path/f)
    meta=read(tmp_path/'quality.json')
    assert meta['duplicate_rows']==117 and meta['duplicate_groups']==53 and meta['nested']
    assert meta['nonempty_nphi_wells']==97 and meta['inference_locked'] and not meta['dt_resd_release']
    for name,n,k in [('main',18,30931),('sensitivity',86,250804)]:
        z=read(tmp_path/(name+'.json'))
        assert len(set(r['well'] for r in z['wells']))==n and sum(r['points'] for r in z['wells'])==k

@pytest.mark.parametrize('target',TARGETS)
def test_no_target_in_any_feature(target):
    for drop in ('','CALI','PEF','DT_RESD'):
        b=load('val',target=target,drop=drop)
        assert target not in b['names']
        assert len(b['names'])==5-(2 if drop=='DT_RESD' else int(bool(drop)))
        x,labels=design(b,'point')
        assert all(s.split('.')[0]!=target for s in labels)
        if drop in ('PEF','CALI'):
            assert drop not in b['names']
        assert b['valid'][b['points']].all()
        assert np.array_equal(x[:,len(b['names']):],b['active'][b['points']])

@pytest.mark.parametrize('t',[50,98,128])
def test_alignment(samples,t):
    a=samples['train']
    s,p=layout(a['segment'],t)
    a.update(t=t,starts=s,points=p)
    ids=s[:,None]+np.arange(t)
    for arm in ARMS:
        output=views(a,ids,arm)
        for z in output.values():
            np.testing.assert_array_equal(z,p)
        if arm in DENSE:assert set(output)=={'terminal','center','overlap'}
    votes=np.bincount(ids.ravel())[p]
    for mode in MODES:
        x,labels=design(a,mode)
        l,r=bounds(a,mode)
        for j,i in enumerate(p):
            if mode=='overlap':
                rows=ids[(s<=i)&(s+t>i)]
                assert len(rows)==votes[j]
                assert l[j]==rows.min() and r[j]==rows.max()+1
            if mode=='past':assert l[j]==i+1-t and r[j]==i+1
            if mode=='centered':assert l[j]==i-(t-1)//2 and r[j]==l[j]+t
            if mode=='point':continue
            for c in range(5):
                w=np.arange(l[j],r[j])
                w=w[a['active'][w,c]]
                v=a['x'][w,c].astype('float64')
                expected=[v.mean() if len(v) else 0,v.std() if len(v) else 0,
                          np.polyfit(w,v,1)[0] if len(v)>1 else 0,len(v)]
                np.testing.assert_allclose(x[j,10+c::5],expected,atol=2e-6,rtol=1e-6)
    a['x'][p[0]+1:]+=77
    assert np.array_equal(views(a,ids,ARMS[0])['terminal'],p)

def test_shap_and_xgb(samples):
    a,v=samples.values()
    for mode in MODES:
        model,y,labels,grid=fit_tree(a,v,mode,[(2,.1),(3,.1)],trees=4)
        assert len(grid)==2 and min(r['score']['well'] for r in grid)==scores(v,y)['well']
        x,_=design(v,mode)
        assert labels[3]=='CALI.value' and labels[4]=='RDEP.value'
        seen=[]
        def pred(z):
            seen.append(1)
            return model.predict(z)
        assert list(shapley(pred,x,np.zeros_like(x),labels,FIVE))==list(FIVE)
        assert len(seen)==32
        phi=shapley(lambda z:z[:,3],x,np.zeros_like(x),labels,FIVE)
        assert np.allclose(phi['CALI'],x[:,3]) and not phi['RDEP'].any()
        new=dict(v,y=-v['y']+100)
        np.testing.assert_array_equal(model.predict(design(new,mode)[0]),y)
    x,_=design(v,'past')
    i=v['points'][0]
    v['x'][i+1:]+=99
    np.testing.assert_array_equal(design(v,'past')[0][0],x[0])
