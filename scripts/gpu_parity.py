import sys, time, json, numpy as np
sys.path.insert(0,'/home/vn4k/claude/obvious_trees_mars/src')
from pelmeni import PelmeniRegressor, PelmeniClassifier
from sklearn.datasets import make_regression, make_classification, fetch_california_housing
from sklearn.model_selection import train_test_split
out={}

X,y=make_regression(n_samples=350,n_features=8,n_informative=5,noise=4.0,random_state=0)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=0)
kw=dict(tree_type='simplex',n_estimators=12,learning_rate=.08,max_depth=4,lam=.1,h_init=.08,n_outer=2,n_inner=6,lr_gate=.05,n_candidates=2,subsample=.9,colsample_bytree=.7,oblique_lr=.02,oblique_decay=.05,affine=True,affine_lam=5.0,linear_base=True,linear_lam=10.0,early_stopping_rounds=4,random_state=0)
t=time.time(); mc=PelmeniRegressor(**kw,device='cpu').fit(Xtr,ytr,eval_set=(Xte,yte)); tc=time.time()-t
t=time.time(); mg=PelmeniRegressor(**kw,device='cuda',dtype='float64').fit(Xtr,ytr,eval_set=(Xte,yte)); tg=time.time()-t
out['regression_parity']=dict(hist_maxdiff=float(np.max(np.abs(np.array(mc.history_['val'])-np.array(mg.history_['val'])))), pred_maxdiff=float(np.max(np.abs(mc.predict(Xte)-mg.predict(Xte)))), cpu_s=float(tc), gpu_s=float(tg))

X,y=make_classification(n_samples=500,n_features=10,n_informative=6,random_state=0)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=0,stratify=y)
kwc=dict(tree_type='simplex',n_estimators=10,learning_rate=.08,max_depth=4,lam=.1,h_init=.08,n_outer=1,n_inner=6,lr_gate=.05,n_candidates=1,subsample=None,colsample_bytree=None,linear_base=True,linear_lam=1.0,calibrate=True,val_smoothing=.02,early_stopping_rounds=4,random_state=0)
t=time.time(); mc=PelmeniClassifier(**kwc,device='cpu').fit(Xtr,ytr,eval_set=(Xte,yte)); tc=time.time()-t
t=time.time(); mg=PelmeniClassifier(**kwc,device='cuda',dtype='float64').fit(Xtr,ytr,eval_set=(Xte,yte)); tg=time.time()-t
out['binary_parity']=dict(hist_maxdiff=float(np.max(np.abs(np.array(mc.history_['val'])-np.array(mg.history_['val'])))), proba_maxdiff=float(np.max(np.abs(mc.predict_proba(Xte)-mg.predict_proba(Xte)))), temperature=float(mg.core_.temperature_), cpu_s=float(tc), gpu_s=float(tg))

X,y=make_classification(n_samples=400,n_features=8,n_informative=6,n_classes=4,n_clusters_per_class=1,random_state=0)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=0,stratify=y)
kwm=dict(tree_type='simplex',n_estimators=6,learning_rate=.08,max_depth=3,lam=.05,h_init=.08,n_outer=1,n_inner=4,lr_gate=.05,n_candidates=1,subsample=None,colsample_bytree=None,linear_base=True,linear_lam=.1,calibrate=True,val_smoothing=0.0,early_stopping_rounds=3,random_state=0)
t=time.time(); mc=PelmeniClassifier(**kwm,device='cpu').fit(Xtr,ytr,eval_set=(Xte,yte)); tc=time.time()-t
t=time.time(); mg=PelmeniClassifier(**kwm,device='cuda',dtype='float64').fit(Xtr,ytr,eval_set=(Xte,yte)); tg=time.time()-t
out['multiclass_parity']=dict(hist_maxdiff=float(np.max(np.abs(np.array(mc.history_['val'])-np.array(mg.history_['val'])))), proba_maxdiff=float(np.max(np.abs(mc.predict_proba(Xte)-mg.predict_proba(Xte)))), cpu_s=float(tc), gpu_s=float(tg))

X,y=fetch_california_housing(return_X_y=True); Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=0)
kws=dict(tree_type='simplex',n_estimators=30,learning_rate=.1,max_depth=6,lam=.1,h_init=.05,n_outer=2,n_inner=6,lr_gate=.05,random_state=0)
t=time.time(); mc=PelmeniRegressor(**kws,device='cpu').fit(Xtr,ytr); tc=time.time()-t
t=time.time(); mg=PelmeniRegressor(**kws,device='cuda',dtype='float64').fit(Xtr,ytr); tg=time.time()-t
t=time.time(); mg32=PelmeniRegressor(**kws,device='cuda',dtype='float32').fit(Xtr,ytr); t32=time.time()-t
out['california_speed_30trees_D6']=dict(n=int(len(ytr)),cpu_s=float(tc),gpu64_s=float(tg),gpu32_s=float(t32),speedup64=float(tc/tg),speedup32=float(tc/t32),pred_vs_cpu64=float(np.max(np.abs(mg.predict(Xte)-mc.predict(Xte)))),pred_vs_cpu32=float(np.max(np.abs(mg32.predict(Xte)-mc.predict(Xte)))))
print(json.dumps(out,indent=1))
json.dump(out,open('/home/vn4k/claude/obvious_trees_mars/results/gpu_report.json','w'),indent=1)
