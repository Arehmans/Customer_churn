import numpy as np, pandas as pd, json, sys
from sklearn.metrics import average_precision_score
RUN=(sys.argv[1].rstrip('/')+'/') if len(sys.argv)>1 else 'runs/study_full/cache/'
m=np.load(RUN+'meta.npz'); y=m['y_mar']; ret=m['returning'].astype(bool); g=m['g_mar']
S=[11,22,33,44,55]
def P(mod):
    ss=S if mod!='logreg' else [11]
    zs=[np.load(RUN+f'{mod}_seed{s}.npz') for s in ss]
    return np.mean([z['pm'] for z in zs],0).astype(float), np.mean([z['ps'] for z in zs],0).astype(float)
BLOCKEND={}
def wap(order, yy, w, sc=None):
    ys=yy[order]; ws=w[order]
    tp=np.cumsum(ws*ys); al=np.cumsum(ws)
    end=BLOCKEND[id(order)]
    tpe=tp[end]; ale=al[end]
    dtp=np.diff(np.concatenate([[0.0],tpe]))
    return np.sum(dtp*tpe/np.maximum(ale,1e-12))/tp[-1]
rng=np.random.default_rng(4242); B=200
rows=[]
for mod in ['xgboost','catboost','lightgbm','ft_transformer','logreg']:
    pf,ps=P(mod)
    for name,msk in [('all',np.ones(len(y),bool)),('returning',ret),('unseen',~ret),('new_by_tenure',g==1),('established',g==0)]:
        yy=y[msk]; a=pf[msk]; b=ps[msk]; n=len(yy)
        oa=np.argsort(-a,kind='stable'); ob=np.argsort(-b,kind='stable')
        for o_,v_ in [(oa,a),(ob,b)]:
            sv=v_[o_]; BLOCKEND[id(o_)]=np.concatenate([np.nonzero(np.diff(sv)!=0)[0],[len(sv)-1]])
        apa=average_precision_score(yy,a); apb=average_precision_score(yy,b)
        one=np.ones(n); chk=(wap(oa,yy,one),wap(ob,yy,one))
        d=[]
        for _ in range(B):
            w=np.bincount(rng.integers(0,n,n),minlength=n).astype(float)
            d.append(wap(oa,yy,w)-wap(ob,yy,w))
        d=np.array(d)
        rows.append(dict(model=mod,subgroup=name,n=n,prev=yy.mean(),ap_fresh=apa,ap_stale=apb,delta=apa-apb,
                         ci_lo=np.quantile(d,0.025),ci_hi=np.quantile(d,0.975),chk_fresh=chk[0],chk_stale=chk[1]))
        print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(sys.argv[2] if len(sys.argv)>2 else 'freshness_subgroups.csv',index=False)
