from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
from contract import *

@pytest.fixture
def samples():
    def make(split,offset):
        rng=np.random.default_rng(offset)
        n=426
        seg=np.repeat([0,1],[206,220])
        s,p=layout(seg,128)
        m=rng.uniform(size=(n,5))>.15
        m[:190,4]=False
        x=np.where(m,rng.standard_normal((n,5)),0).astype('float32')
        return dict(x=x,active=m,y=rng.normal(size=n).astype('float32'),valid=np.ones(n,bool),
                    names=FIVE,starts=s,points=p,well=seg+offset,segment=seg,id=np.arange(n)+1000*offset,
                    t=128,split=split,target='RHOB',mean=2.,scale=.25,fold=0,dataset='FORCE')
    return dict(train=make('train',1),val=make('val',5))
