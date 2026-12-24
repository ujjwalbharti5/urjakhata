from quiet_mode import *
T=pd.Timestamp
tr=df[df.ts<T('2018-07-01')].reset_index(drop=True); te=df[df.ts>=T('2018-07-01')].reset_index(drop=True)
base=K.Baseline().fit(tr); full=pd.concat([tr,te]).reset_index(drop=True)
R={}
for name,kw in (('std',{}),('quiet',dict(dmin=16))):
    clean=det(full,base,**kw); clean=clean[clean.start>=T('2018-07-01')]
    c={k:[] for k in('drift','idle','pf','all')}; h={k:[] for k in c}
    for s in SE:
        inj,t=K.inject_faults(te,np.random.default_rng(s),20)
        ev=det(pd.concat([tr,inj]).reset_index(drop=True),base,**kw); ev=ev[ev.start>=T('2018-07-01')]
        def hit(E,x): e=E[E.kind==x['kind']]; return bool(((e.start<x['end']+pd.Timedelta(hours=2))&(e.end>x['start'])).any())
        for E,o in((clean,c),(ev,h)):
            v=[(x['kind'],hit(E,x)) for x in t]
            for k in('drift','idle','pf'): o[k].append(np.mean([b for q,b in v if q==k]))
            o['all'].append(np.mean([b for _,b in v]))
    for k in c: print(name,k,'chance %.3f recall %.3f corrected %.3f'%(np.mean(c[k]),np.mean(h[k]),(np.mean(h[k])-np.mean(c[k]))/(1-np.mean(c[k]))))
f=full.copy(); f['lv']=K.activity_level(f); g=f.groupby('date').agg(k=('kwh','sum'),l=('lv','first')).reset_index(); g=g[pd.to_datetime(g.date)>=T('2018-07-01')]; al=[pd.Timestamp(x) for x in g[g.k>1.05*g.l].date]
ch=[]
for s in SE:
    _,t=K.inject_faults(te,np.random.default_rng(s),20)
    ch.append(np.mean([any(q<x['end'] and q+pd.Timedelta(days=1)>x['start'] for q in al) for x in t]))
print('simple chance',np.mean(ch),'corrected',(0.58-np.mean(ch))/(1-np.mean(ch)),'alerts',len(al))
