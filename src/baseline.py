"""Classical comparators on common depth IDs. Train/validation only."""
from contract import *
from controls import design,fit_tree
import pickle,time
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import LinearSVR

def run(c,a,v,path,identity,trees=128):
    check(c['features']==list(a['names'])==list(v['names']) and c['target']=='RHOB','baseline schema')
    check(a['split']=='train' and v['split']=='val' and set(a['well']).isdisjoint(v['well']),'split')
    path.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    name=c['model']
    seed=c['seed']
    if name=='XGBoost':
        model,y,labels,trials=fit_tree(a,v,c['mode'],seed=seed,trees=trees)
    else:
        x,labels=design(a,'point')
        z,_=design(v,'point')
        options={
            'Ridge':[Ridge(alpha=alpha) for alpha in (.001,.01,.1,1.,10.,100.)],
            'LinearSVR':[LinearSVR(C=u,epsilon=e,dual=False,loss='squared_epsilon_insensitive',
                                    random_state=seed,max_iter=10000) for u in (.01,.1,1) for e in (.01,.1)],
            'RF':[RandomForestRegressor(max_depth=d,min_samples_leaf=l,n_estimators=trees,n_jobs=1,
                    random_state=seed) for d in (8,16,None) for l in (2,12)],
            'Persistence':[None],'Gardner':[None]}
        best=float('inf')
        trials=[]
        for est in options[name]:
            if name=='Persistence':
                pred=np.zeros(len(z))
            elif name=='Gardner':
                i=v['names'].index('DTC')
                dt=z[:,i].astype(float)*v['x_scale'][i]+v['x_mean'][i]
                check((dt>0).all(),'sonic')
                pred=(.23*(1e6/dt)**.25-v['mean'])/v['scale']
            else:
                pred=est.fit(x,a['y'][a['points']]).predict(z)
            score=scores(v,pred)
            trials.append(dict(params=est.get_params() if est is not None else {},score=score))
            if score['well']<best:
                best,model,y=score['well'],est,pred
    score=scores(v,y)
    check(score['well']==min(r['score']['well'] for r in trials),'criterion')
    with (path/'model.pkl').open('wb') as f:
        pickle.dump(model,f)
    write(path/'trials.json',trials)
    np.savez(path/'predictions.npz',source=v['id'][v['points']],point=y)
    write(path/'done.json',dict(identity=identity,config=c,split='val',metrics={'point':score},features=labels,
          seconds=time.monotonic()-t,device='CPU',train_points=len(a['points']),
          files={k:sha(path/k) for k in ('model.pkl','predictions.npz','trials.json')}))
