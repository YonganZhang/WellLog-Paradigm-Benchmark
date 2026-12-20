"""Exact five-player prediction contributions relative to training column medians."""
from outer import *
from controls import shapley
import pandas as pd
import torch
from collections import defaultdict

@torch.inference_mode()
def calculate():
    records=[]
    for f in range(5):
        b=batch(f,'RHOB')
        tr=load('train',f)
        p=b['points']
        wells=b['well'][p]
        for model,mode in [('XGBoost','point'),('XGBoost','overlap'),('SwiGLU','point')]:
            tokens=[k for k,c in alljobs.items() if c['model']==model and c['fold']==f and
                    c['target']=='RHOB' and c['arm']=='point' and c.get('mode','point')==mode]
            check(len(tokens)==(3 if model=='SwiGLU' else 1),'model count')
            x,labels=design(b,mode)
            ref=np.median(design(tr,mode)[0],axis=0).astype(np.float32)
            if model=='SwiGLU':
                nets=[network(k,tr,'cpu') for k in tokens]
                def predict(a):
                    x=torch.from_numpy(a)
                    return np.mean([net(x[:,:5],x[:,5:].bool()).numpy().astype(float) for net in nets],axis=0)
            else:
                with weight(tokens[0]).open('rb') as file: est=pickle.load(file)
                def predict(a):
                    return est.predict(a).astype(float)
            base=predict(ref[None,:])[0]
            yhat=predict(x)
            phi=shapley(predict,x,ref,labels,FIVE)
            residual=np.max(np.abs(sum(phi.values())-(yhat-base)))*b['scale']
            check(residual<2e-6,'Shapley additivity')
            expected=yhat*b['scale']+b['mean']
            np.savez(OUT/'cache'/f'shap-{model}-{mode}-{f}.npz',source=b['id'][p],prediction=expected,
                     **{k:v*b['scale'] for k,v in phi.items()})
            for w in np.unique(wells):
                mask=wells==w
                for field in FIVE:
                    v=phi[field][mask]*b['scale']
                    records.append(dict(fold=f,well=w,model=model,context=mode,curve=field,n=mask.sum(),
                          mean_abs=np.abs(v).mean(),signed=v.mean(),max_additivity_error=residual,
                          reference_prediction=base*b['scale']+b['mean']))
            print(f,model,mode,len(p),residual,flush=True)
    df=pd.DataFrame(records)
    df.to_csv(OUT/'outer_test_shapley_wells.csv',index=False)
    key=['model','context','curve']
    g=df.groupby(key)
    out=g.agg(mean_abs=('mean_abs','mean'),signed=('signed','mean'),well_sd=('mean_abs','std'),
              wells=('well','size'),n=('n','sum'),max_additivity_error=('max_additivity_error','max'))
    out['fold_sd']=df.groupby(key+['fold']).mean(numeric_only=True).groupby(key).mean_abs.std()
    out=out.reset_index()
    groups=out.groupby(key[:2]).mean_abs
    out['share']=out.mean_abs/groups.transform('sum')
    out['rank']=groups.rank(ascending=False).astype(int)
    out['coalitions']=32
    out['unit']='g/cm3'
    out['reference']='fold_train_design_column_median'
    out=out.sort_values(['model','context','rank'])
    out.to_csv(OUT/'outer_test_shapley_5curves.csv',index=False)
    print(out[['model','context','curve','mean_abs','share']].to_string(index=False))
if __name__=='__main__':calculate()
