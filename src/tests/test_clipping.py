from engine import *
from registry import config
import pytest

@pytest.mark.parametrize('name',NETS)
def test_clipping_shared_order(samples,name):
    norms=[]
    vectors=[]
    for arm in DENSE:
        torch.manual_seed(74)
        net=Learner(config(name,arm),samples['train'])
        g=torch.Generator().manual_seed(521)
        rows=[]
        for k,p in net.named_parameters():
            if k=='net.target_weight':
                p.grad=torch.zeros_like(p)
            else:
                p.grad=torch.randn(p.shape,generator=g)
                rows.append(p.grad)
        norms.append(clip_shared(net))
        vectors.append(torch.cat([p.flatten() for p in rows]))
    assert norms[0]>5 and norms[0].item()==norms[1].item()
    assert torch.equal(*vectors)
    assert torch.isclose(vectors[0].norm(),torch.tensor(5.),atol=1e-4)
