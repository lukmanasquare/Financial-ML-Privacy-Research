import numpy as np,pandas as pd,zipfile,io,sys,time
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,accuracy_score,roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
D=Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data'); O=Path(__file__).parent

def datasets():
 z=zipfile.ZipFile(D/'bank+marketing.zip'); b=zipfile.ZipFile(io.BytesIO(z.read('bank.zip'))); x=pd.read_csv(b.open('bank-full.csv'),sep=';'); y=x.pop('y').eq('yes'); x=x.drop(columns='duration'); yield 'Bank',x,y
 z=zipfile.ZipFile(D/'default+of+credit+card+clients(1).zip'); x=pd.read_excel(io.BytesIO(z.read(z.namelist()[0])),header=1); y=x.pop(x.columns[-1]); x=x.drop(columns='ID'); yield 'Card',x,y
 cols=['loan_status','loan_amnt','term','int_rate','installment','grade','emp_length','home_ownership','annual_inc','purpose','dti','delinq_2yrs','fico_range_low','fico_range_high','open_acc','pub_rec','revol_bal','revol_util','total_acc','issue_d']; parts=[]
 for c in pd.read_csv(D/'accepted_2007_to_2018Q4.csv.gz',usecols=cols,chunksize=100000,low_memory=False):
  c=c[c.loan_status.isin(['Fully Paid','Charged Off'])]; parts.append(c.sample(frac=.04,random_state=42))
 x=pd.concat(parts).sample(n=30000,random_state=42); y=x.pop('loan_status').eq('Charged Off'); x=x.drop(columns='issue_d'); yield 'LendingClub',x,y

def ece(p,y):
 c=np.maximum(p,1-p); a=(p>=.5)==y; return sum(m.mean()*abs(c[m].mean()-a[m].mean()) for i in range(10) if (m:=(c>i/10)&(c<=(i+1)/10)).any())
def defend(p,e,method):
 q=np.where((p>=.5).sum(1,keepdims=True)>=3,p,1-p); avg=p.mean(1); 
 if method=='Mean':return avg
 if method=='Rounded':return np.round(avg,1)
 if method=='MCE':s=q
 if method=='CDE':s=abs(q-q.mean(1,keepdims=True))
 if method=='HCE':s=q*(1+e)
 if method=='KLD':
  a=np.clip(p,1e-8,1-1e-8); b=np.clip(avg[:,None],1e-8,1-1e-8); s=a*np.log(a/b)+(1-a)*np.log((1-a)/(1-b))
 return (p.sum(1)-p[np.arange(len(p)),s.argmax(1)])/4

def features(p,y):
 t=np.where(y,p,1-p); return np.column_stack([p,np.maximum(p,1-p),t,-np.log(np.clip(t,1e-8,1)),(p>=.5)==y,y])
def metrics(y,s):
 f,t,_=roc_curve(y,s); return roc_auc_score(y,s),max(t-f),max(t[f<=.01])
rows=[]
for name,x,y in datasets():
 x=pd.get_dummies(x,dummy_na=True).astype(float).to_numpy(); y=np.asarray(y,dtype=int); print(name,len(y),y.mean(),flush=True)
 for seed in [11,22,33]:
  ids=np.random.default_rng(seed).permutation(len(y)); n=min(5000,len(y)//6); tr,nt,cal,st,sn,sc=[ids[i*n:(i+1)*n] for i in range(6)]
  for family in ['RF','LR']:
   def ensemble(train,cal,test):
    ps=[]; es=[]; start=time.perf_counter()
    for j,idx in enumerate(np.array_split(train,5)):
     model=RandomForestClassifier(n_estimators=50,min_samples_leaf=1,n_jobs=2,random_state=seed+j) if family=='RF' else make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(max_iter=500))
     model=make_pipeline(SimpleImputer(),model); model.fit(x[idx],y[idx]); es.append(ece(model.predict_proba(x[cal])[:,1],y[cal])); ps.append(model.predict_proba(x[test])[:,1])
    return np.array(ps).T,np.array(es),time.perf_counter()-start
   ti=np.r_[tr,nt]; si=np.r_[st,sn]; m=np.r_[np.ones(n),np.zeros(n)]; p,e,sec=ensemble(tr,cal,ti); sp,se,_=ensemble(st,sc,si)
   for method in ['Mean','MCE','CDE','HCE','KLD','Rounded']:
    a=defend(p,e,method); b=defend(sp,se,method); clf=LogisticRegression(max_iter=500).fit(features(b,y[si]),m); scores={'Confidence':np.maximum(a,1-a),'Loss':np.where(y[ti],a,1-a),'Shadow':clf.predict_proba(features(a,y[ti]))[:,1]}
    for attack,s in scores.items():
     auc,adv,tpr=metrics(m,s); rows.append(dict(dataset=name,seed=seed,model=family,defense=method,attack=attack,attack_auc=auc,advantage=adv,tpr01=tpr,predictive_auc=roc_auc_score(y[nt],a[n:]),accuracy=accuracy_score(y[nt],a[n:]>=.5),n=n,fit_predict_seconds=sec))
   pd.DataFrame(rows).to_csv(O/'results.csv',index=False)
