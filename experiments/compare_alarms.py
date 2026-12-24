from quiet_mode import *
T=pd.Timestamp
tr=df[df.ts<T('2018-07-01')].reset_index(drop=True); te=df[df.ts>=T('2018-07-01')].reset_index(drop=True)
a=df[df.ts<T('2018-04-01')].reset_index(drop=True); b=df[(df.ts>=T('2018-04-01'))&(df.ts<T('2018-07-01'))].reset_index(drop=True)
base=K.Baseline().fit(tr); wk=(te.ts.max()-te.ts.min()).days/7
for name,kw in (('standard',{}),('persist4h',dict(dmin=16))):
    o=[]
    for s in SE:
        inj,t=K.inject_faults(te,np.random.default_rng(s),20)
        ev=det(pd.concat([tr,inj]).reset_index(drop=True),base,**kw); ev=ev[ev.start>=T('2018-07-01')].reset_index(drop=True)
        o.append(K.score_detection(ev,t,wk))
    for f in ('recall','precision','f1','caught','unmatched_alerts','duplicate_alerts'):
        v=[x['overall'][f] for x in o]; print(name,f,round(np.mean(v),3),round(min(v),3),round(max(v),3))
    print(name,'drift recall',[x['drift']['recall'] for x in o],'delay',np.mean([x['drift']['median_hours_to_alert'] or 0 for x in o]))
# sensitivity of the persistence rule on validation AND test
for d in (0,4,8,12,16,20,24):
    v=runs(a,b,T('2018-04-01'),[1001,1002,1003],10,dmin=d); t=runs(tr,te,T('2018-07-01'),SE,20,dmin=d)
    print(d/4,'h val f1 %.3f | test rec %.3f prec %.3f f1 %.3f clean %d'%(v['f1'],t['rec'],t['prec'],t['f1'],t['clean']))
# simple alarm: daily kWh above m x trailing 7-day same-day-type mean; kind-agnostic credit
def naive(train,test,t0,seeds,n,m):
    R=[];P=[]
    for s in seeds:
        inj,t=K.inject_faults(test,np.random.default_rng(s),n); f=pd.concat([train,inj]).reset_index(drop=True)
        f['lv']=K.activity_level(f); g=f.groupby('date').agg(k=('kwh','sum'),l=('lv','first')).reset_index(); g=g[pd.to_datetime(g.date)>=t0]
        al=[pd.Timestamp(x) for x in g[g.k>m*g.l].date]; hit=set(); c=0
        for x in t:
            ok=[q for q in al if q<x['end'] and q+pd.Timedelta(days=1)>x['start']]
            c+=bool(ok); hit|=set(ok)
        fa=len(set(al)-hit); R.append(c/len(t)); P.append(c/max(1,c+fa))
    r,p=np.mean(R),np.mean(P); return r,p,2*r*p/(r+p+1e-9)
ms=np.arange(1.0,1.51,.05); best=max(ms,key=lambda m:naive(a,b,T('2018-04-01'),[1001,1002,1003],10,m)[2])
print('simple alarm multiplier',best,'test',naive(tr,te,T('2018-07-01'),SE,20,best)); print([ (round(m,2),[round(z,2) for z in naive(tr,te,T('2018-07-01'),SE,20,m)]) for m in (1.05,1.1,1.2,1.3)])
