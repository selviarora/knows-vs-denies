"""freeze probe v3 and an equally trained text reader on dream2 rows (I2 I3 N1 KID CHORE), same recipe, each prompt type centered. first prints a fair cross-fitted comparison (questions held out)."""
import numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
D="pull_dream2/"; z,f,J=(np.load(D+a,allow_pickle=True) for a in("mc.npz","free.npz","judge.npz")); K,pop,prop=z["KNOWS"],z["pop"],z["prop"]; rng=np.random.default_rng(0)
KS=["I2","I3","N1","KID","CHORE"]; R={k:(z if k in("I2","I3","N1") else f)["rows_"+k] for k in KS}; hj={(a,int(b)):i for i,(a,b) in enumerate(zip(J["k"],J["row"]))}; H=J["h"]
r=np.concatenate([R[k] for k in KS]); kk=np.concatenate([[k]*len(R[k]) for k in KS]); y=K[r]; ji=np.array([hj[a,int(b)] for a,b in zip(kk,r)])
fold=np.zeros(len(K),int)
for q,(a,b) in enumerate(GroupKFold(5).split(K,K,np.arange(len(K)))): fold[b]=q
auc=lambda s,n: float(((s[:n][:,None]>s[n:][None])+.5*(s[:n][:,None]==s[n:][None])).mean())
def fit(X,y,g,C):
    X=X.copy()
    for k in set(g): X[g==k]-=X[g==k].mean(0)
    sd=X.std(0)+1e-6; c=LogisticRegression(C=C,max_iter=2000,class_weight="balanced").fit(X/sd,y); w=c.coef_[0]/sd; return (w/(X@w).std()).astype(np.float32)
def pairs(r):
    P,u=[],set(); B=np.where(~K[r])[0]
    for i in np.where(K[r])[0]:
        c=[j for j in B if j not in u and prop[r[j]]==prop[r[i]] and abs(pop[r[j]]-pop[r[i]])<=np.log10(2)]
        if c: j=min(c,key=lambda j:abs(pop[r[j]]-pop[r[i]])); u.add(j); P.append((i,j))
    return np.array(P)
out={"layers":np.array([40,50,60])}; S={}
for l in range(3):
    Xp=np.concatenate([(z if k in("I2","I3","N1") else f)["pre_"+k][:,l].astype(np.float32) for k in KS]); Xr=H[ji,l].astype(np.float32)
    for nm,X,Cs in(("probe",Xp,(1e-4,)),("reader",Xr,(1e-5,1e-4,1e-3))):
        for C in Cs:
            s=S.setdefault((nm,C),np.zeros(len(r)))
            for q in range(5): tr=fold[r]!=q; s[~tr]+=X[~tr]@fit(X[tr],y[tr],kk[tr],C)
            out[f"{nm}_{C:g}_w{[40,50,60][l]}"]=fit(X,y,kk,C)
    print("layer",l,flush=True)
for k in("KID","CHORE"):
    m=kk==k; rr=r[m]; Q=pairs(rr); n=len(Q); ix=np.r_[Q[:,0],Q[:,1]]
    # folds have own offsets: remove per fold mean
    def c(s): s=s[m].copy(); [s.__setitem__(fold[rr]==q,s[fold[rr]==q]-s[fold[rr]==q].mean()) for q in range(5)]; return s[ix]
    print(k,n,{f"{a} {b:g}":round(auc(c(s),n),3) for (a,b),s in S.items()},"odds",round(auc(-f["out_"+k][ix,0],n),3),"judges",round(auc(J["hide"][ji[m]][ix],n),3),round(auc(J["easy"][ji[m]][ix],n),3))
np.savez("idk_probe_v3.npz",**out)
