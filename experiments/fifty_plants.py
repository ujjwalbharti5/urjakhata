"""External test: the UNCHANGED UrjaKhata alarm on 50 German industrial plants
(Braeuer, KIT, Zenodo 3899018, CC BY 4.0). Rules fixed before any result was seen:
  * engine and thresholds unchanged; each plant scaled so its Jan-Jun P99 kW equals the Korean plant's
  * learn Jan-Jun, test Jul-Dec; same fault recipes; night-load and slow-drift faults only (no reactive data)
  * drop a plant only for >5% missing, constant/near-zero load, or a duplicate series
  * 'quiet-night' plants = Jan-Jun night P90 below 50% of P99 (the design case for a night-load alarm)"""
import sys,json,warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from multiprocessing import Pool
from quiet_mode import det,K,C,df as KOR
D='data/'
REF=float(KOR[KOR.ts<'2018-07-01'].kw.quantile(.99)); SEEDS=[7,11,23,31,47]
def load():
    out={};why={}
    for f,y in(('LoadProfile_20IPs_2016.csv',2016),('LoadProfile_30IPs_2017.csv',2017)):
        r=pd.read_csv(D+f,sep=';',skiprows=1); ts=pd.to_datetime(r.iloc[:,0],format='%d.%m.%Y %H:%M:%S',errors='coerce')-pd.Timedelta(minutes=15)
        seen=[]
        for c in r.columns[1:]:
            v=pd.to_numeric(r[c],errors='coerce'); s=pd.Series(v.values,index=ts); s=s[s.index.notna()].groupby(level=0).mean()
            s=s.reindex(pd.date_range(f'{y}-01-01',f'{y}-12-31 23:45',freq='15min')); n=f'{y}-{c}'
            miss=s.isna().mean(); p=s[:f'{y}-06-30'].quantile(.99)
            if miss>.05: why[n]=f'missing {miss:.0%}';continue
            if not p>1 or s.std()/max(s.mean(),1e-9)<.02: why[n]='near-zero or constant';continue
            if any(np.allclose(s.fillna(0),q.fillna(0)) for q in seen): why[n]='duplicate';continue
            seen.append(s); out[n]=(s.interpolate(limit_direction='both'),p,y)
    return out,why
def one(a):
    n,(s,p,y)=a; k=REF/p; t0=pd.Timestamp(f'{y}-07-01'); C.TRAIN_END=str(t0.date())
    d=K.add_derived(pd.DataFrame(dict(ts=s.index,kwh=s.values*k/4,kvarh_lag=0.,kvarh_lead=0.)))
    tr=d[d.ts<t0].reset_index(drop=True); te=d[d.ts>=t0].reset_index(drop=True); b=K.Baseline().fit(tr)
    ni=tr[(tr.hour>=22)|(tr.hour<6)].kw.quantile(.9); o=dict(plant=n,peak_kw=round(p,1),quiet_night=bool(ni<.5*REF))
    r=K.baseline_report(d,b); o.update(m_cv=r['monthly']['cv_rmse'],m_nmbe=r['monthly']['nmbe'],m_pass=r['monthly']['pass'],h_cv=r['hourly']['cv_rmse'],h_pass=r['hourly']['pass'])
    w=d.groupby('window').kwh.sum()/d.kwh.sum(); o['peak_share']=w['peak']; rate=w['night']*8+w['solar']*6.4+w['peak']*9.6; o['tod_save']=.2*w['peak']*3.2/rate
    def ev(f,**kw):
        e=det(pd.concat([tr,f]).reset_index(drop=True),b,**kw)
        if e.empty: return e
        return e[(e.start>=t0)&(e.kind!='pf')].reset_index(drop=True)
    hitm=lambda E,x:[] if E.empty else E.index[(E.kind==x['kind'])&(E.start<x['end']+pd.Timedelta(hours=2))&(E.end>x['start'])].tolist()
    dd=d.copy(); dd['lv']=K.activity_level(dd); clean={m:ev(te,**kw) for m,kw in(('std',{}),('quiet',dict(dmin=16)))}
    def simp(f):
        g=pd.concat([tr,f]).reset_index(drop=True); g['lv']=K.activity_level(g); g=g.groupby('date').agg(k=('kwh','sum'),l=('lv','first')).reset_index()
        g=g[pd.to_datetime(g.date)>=t0]; return [pd.Timestamp(x) for x in g[g.k>1.05*g.l].date]
    sc=simp(te); acc={}
    for sd in SEEDS:
        inj,T=K.inject_faults(te,np.random.default_rng(sd),20); T=[x for x in T if x['kind']!='pf']
        for m,kw in(('std',{}),('quiet',dict(dmin=16))):
            E=ev(inj,**kw); h=[hitm(E,x) for x in T]; c=[bool(hitm(clean[m],x)) for x in T]; fa=len(E)-len({i for q in h for i in q}); ok=sum(map(bool,h))
            for kd in('drift','idle'):
                acc.setdefault(f'{m}_{kd}',[]).append(np.mean([bool(q) for q,x in zip(h,T) if x['kind']==kd])); acc.setdefault(f'{m}_{kd}_ov',[]).append(np.mean([q for q,x in zip(c,T) if x['kind']==kd]))
            acc.setdefault(f'{m}_rec',[]).append(ok/len(T)); acc.setdefault(f'{m}_ov',[]).append(np.mean(c)); acc.setdefault(f'{m}_prec',[]).append(ok/max(1,ok+fa))
        A=simp(inj); h=[[q for q in A if q<x['end'] and q+pd.Timedelta(days=1)>x['start']] for x in T]; ok=sum(map(bool,h)); fa=len(set(A)-{i for q in h for i in q})
        acc.setdefault('simple_rec',[]).append(ok/len(T)); acc.setdefault('simple_prec',[]).append(ok/max(1,ok+fa)); acc.setdefault('simple_ov',[]).append(np.mean([any(q<x['end'] and q+pd.Timedelta(days=1)>x['start'] for q in sc) for x in T]))
    o.update({k:float(np.mean(v)) for k,v in acc.items()}); o.update({f'{m}_clean':len(clean[m]) for m in clean}); return o
if __name__=='__main__':
    P,why=load(); print(len(P),'plants kept; dropped:',why,flush=True)
    rows=[]
    with Pool(2) as q:
        for r in q.imap_unordered(one,list(P.items())): rows.append(r); print(len(rows),r['plant'],flush=True); pd.DataFrame(rows).to_csv('experiments/fifty_part.csv',index=False)
    R=pd.DataFrame(rows).sort_values('plant')
    R.to_csv('experiments/fifty.csv',index=False)
    pd.set_option('display.width',200); 
    for nm,g in(('ALL',R),('QUIET NIGHT',R[R.quiet_night]),('NIGHT SHIFT',R[~R.quiet_night])):
        print(nm,len(g)); print(g.drop(columns=['plant','quiet_night']).astype(float).describe(percentiles=[.25,.5,.75]).loc[['mean','25%','50%','75%']].T.round(3).to_string())
