"""Per-plant calibration, as the pilot would do it. Grid and metric fixed before running.
Fit Jan-Mar, choose alarm limits on Apr-Jun, refit Jan-Jun, score once on Jul-Dec."""
import itertools
from fifty_plants import *
GRID=[dict(zk=z,dmin=d,idk=i) for z,d,i in itertools.product([1,1.5,2],[0,16],[15,25,40])]
def score(tr,te,t0,b,seeds,n,kw):
    def ev(f):
        e=det(pd.concat([tr,f]).reset_index(drop=True),b,**kw)
        return e if e.empty else e[(e.start>=t0)&(e.kind!='pf')].reset_index(drop=True)
    hit=lambda E,x:[] if E.empty else E.index[(E.kind==x['kind'])&(E.start<x['end']+pd.Timedelta(hours=2))&(E.end>x['start'])].tolist()
    cl=ev(te); A={k:[] for k in('drift','idle','drift_ov','idle_ov','rec','ov','prec')}
    for s in seeds:
        inj,T=K.inject_faults(te,np.random.default_rng(s),n); T=[x for x in T if x['kind']!='pf']; E=ev(inj); h=[hit(E,x) for x in T]; c=[bool(hit(cl,x)) for x in T]
        ok=sum(map(bool,h)); fa=len(E)-len({i for q in h for i in q})
        for k in('drift','idle'): A[k].append(np.mean([bool(q) for q,x in zip(h,T) if x['kind']==k])); A[k+'_ov'].append(np.mean([q for q,x in zip(c,T) if x['kind']==k]))
        A['rec'].append(ok/len(T)); A['ov'].append(np.mean(c)); A['prec'].append(ok/max(1,ok+fa))
    r={k:float(np.mean(v)) for k,v in A.items()}; r['adj']=(r['rec']-r['ov'])/(1-r['ov']+1e-9); r['f']=2*max(r['adj'],0)*r['prec']/(max(r['adj'],0)+r['prec']+1e-9); r['clean']=len(cl); return r
def one2(a):
    n,(s,p,y)=a; k=REF/p; t0=pd.Timestamp(f'{y}-07-01'); t1=pd.Timestamp(f'{y}-04-01')
    d=K.add_derived(pd.DataFrame(dict(ts=s.index,kwh=s.values*k/4,kvarh_lag=0.,kvarh_lead=0.)))
    A,B=d[d.ts<t1].reset_index(drop=True),d[(d.ts>=t1)&(d.ts<t0)].reset_index(drop=True); b=K.Baseline().fit(A)
    best=max(GRID,key=lambda g:score(A,B,t1,b,[1001,1002],10,g)['f'])
    tr,te=d[d.ts<t0].reset_index(drop=True),d[d.ts>=t0].reset_index(drop=True); b=K.Baseline().fit(tr)
    return dict(plant=n,**best,**{'fix_'+q:v for q,v in score(tr,te,t0,b,SEEDS,20,{}).items()},**{'cal_'+q:v for q,v in score(tr,te,t0,b,SEEDS,20,best).items()})
if __name__=='__main__':
    P,_=load(); rows=[]
    with Pool(2) as q:
        for r in q.imap_unordered(one2,list(P.items())): rows.append(r); pd.DataFrame(rows).to_csv('cal.csv',index=False)
    R=pd.DataFrame(rows); print(R.drop(columns='plant').astype(float).describe().loc[['mean','50%']].T.round(3).to_string()); print('better f',(R.cal_f>R.fix_f).sum(),'of',len(R)); print(R[['zk','dmin','idk']].value_counts().head(6))
