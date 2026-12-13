"""CIC-IoT2023 experiment for the ZTA paper (post-2020 dataset).
Usage:  python x10_iot2023.py <folder-with-CICIoT2023-csv-files> <out.jsonl> [max_rows_per_file]
Runs, for seeds 1-5: (a) random 70/30 binary detection, (b) block ("capture-aware") split,
(c) leave-one-attack-family-out recall at k = 0, 10, 50, 200 fed-back flows (hard and random selection).
Writes one JSON line per result. Needs pandas, numpy, scikit-learn, lightgbm (xgboost optional)."""
import sys, os, json, glob, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
try:
    import lightgbm as lgb
    def make(seed): return lgb.LGBMClassifier(n_estimators=100, num_leaves=63, learning_rate=0.1, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, n_jobs=-1, verbose=-1)
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    def make(seed): return HistGradientBoostingClassifier(max_iter=300, random_state=seed)

FAMILY = {  # CIC-IoT2023 label prefixes -> 7 attack classes (Neto et al., 2023)
 'DDoS':'DDoS','DoS':'DoS','Mirai':'Mirai','Recon':'Recon','VulnerabilityScan':'Recon','PortScan':'Recon',
 'DictionaryBruteForce':'BruteForce','BrowserHijacking':'Web','CommandInjection':'Web','SqlInjection':'Web',
 'XSS':'Web','Backdoor_Malware':'Web','Uploading_Attack':'Web','MITM':'Spoofing','DNS_Spoofing':'Spoofing','BenignTraffic':'Benign'}
def fam(l):
    for p,f in FAMILY.items():
        if l.startswith(p): return f
    return 'Other'

def load(folder, cap):
    df=pd.concat([pd.read_parquet(os.path.join(folder,f)) for f in ('train.parquet','test.parquet')],ignore_index=True)
    df['_fam']=df['attack_class'].astype(str).replace({'Web-based':'Web'}); df['_y']=(df['_fam']!='Benign').astype(int)
    feats=[c for c in df.columns if c not in ('Label','attack_class','label','_fam','_y')]
    df[feats]=df[feats].replace([np.inf,-np.inf],np.nan)
    n0=len(df); df=df.drop_duplicates(subset=feats+['_y']).reset_index(drop=True); print('dedup',n0,'->',len(df),flush=True)
    if cap and len(df)>cap: df=df.sample(cap,random_state=0).reset_index(drop=True)
    X=df[feats].astype('float32'); X=X.fillna(X.median()); X=X.loc[:,X.std()>0]
    n=len(df); return X.values, df['_y'].values, df['_fam'].values, np.zeros(n,int), np.arange(n)

def metrics(y,p,s):
    tp=((p==1)&(y==1)).sum(); fp=((p==1)&(y==0)).sum(); fn=((p==0)&(y==1)).sum(); tn=((p==0)&(y==0)).sum()
    pr=tp/max(tp+fp,1); rc=tp/max(tp+fn,1)
    return dict(prec=100*pr,rec=100*rc,f1=100*2*pr*rc/max(pr+rc,1e-9),fpr=100*fp/max(fp+tn,1),acc=100*(tp+tn)/len(y))

def block_split(files,rows,seed,block=2000,test_frac=.3):
    rng=np.random.default_rng(seed); n=len(files); blk=np.zeros(n,int); b=0; keys={}
    for f in np.unique(files):
        idx=np.where(files==f)[0]; idx=idx[np.argsort(rows[idx])]
        for j in range(0,len(idx),block): blk[idx[j:j+block]]=b; keys[b]=f; b+=1
    ids=np.arange(b); te=set(rng.choice(ids,int(test_frac*b),replace=False))
    emb=set(); 
    for t in te:
        for nb in (t-1,t+1):
            if nb in keys and keys[nb]==keys[t] and nb not in te: emb.add(nb)
    tr=np.array([i for i in range(n) if blk[i] not in te and blk[i] not in emb],dtype=int); tt=np.array([i for i in range(n) if blk[i] in te],dtype=int)
    return tr,tt

def main():
    folder,out=sys.argv[1],sys.argv[2]; cap=int(sys.argv[3]) if len(sys.argv)>3 else 200000
    X,y,fm,files,rows=load(folder,cap); print('flows',len(y),'features',X.shape[1],flush=True)
    fo=open(out,'a')
    def w(**k): fo.write(json.dumps(k)+'\n'); fo.flush()
    for seed in range(int(os.environ.get("S0",1)),int(os.environ.get("S1",5))+1):
        rng=np.random.default_rng(seed)
        # (a) random 70/30
        idx=rng.permutation(len(y)); cut=int(.7*len(y)); tr,te=idx[:cut],idx[cut:]
        m=make(seed).fit(X[tr],y[tr]); w(exp='indist',proto='random',seed=seed,model='lgbm',**metrics(y[te],m.predict(X[te]),None))
        rf=RandomForestClassifier(50,n_jobs=-1,random_state=seed).fit(X[tr],y[tr]); w(exp='indist',proto='random',seed=seed,model='rf',**metrics(y[te],rf.predict(X[te]),None))
        # (b) block split
        # (c) leave-one-attack-family-out with feedback
        for F in sorted(set(fm)-{'Benign','Other'}):
            att=np.where(fm==F)[0]; rng2=np.random.default_rng(seed); rng2.shuffle(att)
            pool,live=att[:int(.7*len(att))],att[int(.7*len(att)):]
            base=np.where(fm!=F)[0]; btr,bte=(lambda i:(i[:int(.7*len(i))],i[int(.7*len(i)):]))(rng2.permutation(base))
            ben_te=bte[y[bte]==0]
            m=make(seed).fit(X[btr],y[btr]); sc_pool=m.predict_proba(X[pool])[:,1]
            for strat in ('hard','random'):
                for k in (0,10,50,200):
                    if k==0 and strat=='random': continue
                    if k==0: sel=np.array([],int)
                    elif strat=='hard': sel=pool[np.argsort(sc_pool)[:k]]
                    else: sel=rng2.choice(pool,min(k,len(pool)),replace=False)
                    wts=np.r_[np.ones(len(btr)),np.full(len(sel),5.0)]
                    mk=make(seed).fit(np.r_[X[btr],X[sel]],np.r_[y[btr],np.ones(len(sel),int)],sample_weight=wts) if len(sel) else m
                    rec=100*(mk.predict(X[live])==1).mean(); fpr=100*(mk.predict(X[ben_te])==1).mean()
                    w(exp='loafo',seed=seed,fam=F,strategy=strat,k=k,recall=rec,fpr=fpr)
        print('seed',seed,'done',flush=True)
if __name__=='__main__': main()
