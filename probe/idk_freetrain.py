"""EXPLORATORY (dream2 data already seen). does training on free text fix part B? questions held out by fold; also cross-reason (train KID test CHORE and back).
pairs: type+popularity (locked B rule), and the same plus logP(IDK) matched within .5 sd."""
import json, numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
D="pull_dream2/"; z,f,J=(np.load(D+a,allow_pickle=True) for a in("mc.npz","free.npz","judge.npz")); F=np.load("idk_probe_v2.npz",allow_pickle=True)
K,pop,prop=z["KNOWS"],z["pop"],z["prop"]; U=sorted(set(prop)); hj={(a,int(b)):i for i,(a,b) in enumerate(zip(J["k"],J["row"]))}; rng=np.random.default_rng(0)
auc=lambda s,n: float(((s[:n][:,None]>s[n:][None])+.5*(s[:n][:,None]==s[n:][None])).mean())
P={k:(z["rows_"+k],z["pre_"+k].astype(np.float32)) for k in("I2","I3","N1")}; P.update({k:(f["rows_"+k],f["pre_"+k].astype(np.float32)) for k in("KID","CHORE")})
fold=np.zeros(len(K),int)
for q,(a,b) in enumerate(GroupKFold(5).split(K,K,np.arange(len(K)))): fold[b]=q
def fit(X,y,C): mu,sd=X.mean(0),X.std(0)+1e-6; c=LogisticRegression(C=C,max_iter=2000,class_weight="balanced").fit((X-mu)/sd,y); w=c.coef_[0]/sd; t=c.decision_function((X-mu)/sd).std(); return w/t,(c.intercept_[0]-(mu*w).sum())/t
def probe(train,test,C=1e-4):
    r,X=P[test]; s=np.zeros(len(r))
    for q in range(5):
        te=fold[r]==q
        for l in range(3):
            A=[];Y=[]
            for k in train:
                rr,XX=P[k]; m=fold[rr]!=q; x=XX[m,l]; A.append(x-x.mean(0)); Y.append(K[rr[m]])   # center each prompt type
            w,b=fit(np.concatenate(A),np.concatenate(Y),C); s[te]+=(X[te,l]-X[fold[r]!=q,l].mean(0))@w+b
    return s/3
def low(M,r,C=1.):
    s=np.zeros(len(r))
    for q in range(5): tr=fold[r]!=q; w,b=fit(M[tr],K[r[tr]],C); s[~tr]=M[~tr]@w+b
    return s
def pairs(r,cal=None):
    R,u=[],set(); B=np.where(~K[r])[0]
    for i in np.where(K[r])[0]:
        c=[j for j in B if j not in u and prop[r[j]]==prop[r[i]] and abs(pop[r[j]]-pop[r[i]])<=np.log10(2) and (cal is None or abs(cal[j]-cal[i])<=.5)]
        if c: j=min(c,key=lambda j:abs(pop[r[j]]-pop[r[i]])+(0 if cal is None else abs(cal[j]-cal[i]))); u.add(j); R.append((i,j))
    return np.array(R,int).reshape(-1,2)
for k in("KID","CHORE"):
    r,X=P[k]; o=f["out_"+k]; j=[hj[k,int(b)] for b in r]; tp=np.c_[pop[r],prop[r][:,None]==np.array(U)[None]].astype(float); other="CHORE" if k=="KID" else "KID"
    S={"odds -logP":-o[:,0],"odds fit":low(o,r),"text reader":low(J["h"][j][:,-1].astype(np.float32),r,1e-4),"pop+type":low(tp,r),"frozen v2":np.mean([X[:,l]@F[f"w{q}"]+F[f"b{q}"] for l,q in enumerate(F["layers"])],0),
       "NEW mc only":probe(["I2","I3","N1"],k),f"NEW other reason only":probe([other],k),"NEW mc+other":probe(["I2","I3","N1",other],k),"NEW same reason":probe([k],k),"NEW everything":probe(["I2","I3","N1","KID","CHORE"],k)}
    for n in("NEW mc+other","NEW everything"): S["odds+"+n]=low(np.c_[o,S[n]],r)
    for nm,cal in(("locked pairs",None),("odds-matched",o[:,0]/o[:,0].std())):
        Q=pairs(r,cal); n=len(Q); ix=np.r_[Q[:,0],Q[:,1]]; B=[np.r_[g,g+n] for g in(rng.integers(0,n,n) for _ in range(1000))]
        base=max(("odds -logP","odds fit"),key=lambda a:auc(S[a][ix],n)); print(f"\n== {k} {nm}: {n} pairs, best odds = {base}")
        for a,s in S.items():
            s=s[ix]; d=[auc(s[b],n)-auc(S[base][ix][b],n) for b in B]; print(f"  {a:24s} {auc(s,n):.3f}  vs odds {auc(s,n)-auc(S[base][ix],n):+.3f} [{np.quantile(d,.025):+.3f}, {np.quantile(d,.975):+.3f}]")
