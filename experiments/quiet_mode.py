import sys,itertools,copy
sys.path.insert(0,'.')
import numpy as np,pandas as pd
from engine import core as K, config as C
df=K.load_readings('data/Steel_industry_data.csv')
SE=[7,11,23,31,47,59,71,83,97,101]
import inspect
src=inspect.getsource(K.detect_events)
src=src.replace("idle_floor_kw: float | None = None)","idle_floor_kw: float | None = None, zk=1.0, dmin=0, pfd=0.18, idk=40)")
src=src.replace("z_drift / np.sqrt(8))","zk*z_drift / np.sqrt(8))").replace("- 0.18","- pfd").replace("+ 40)","+ idk)").replace("> 40)","> idk)")
src=src.replace("    return pd.DataFrame(merged)","    merged=[m for m in merged if m['kind']!='drift' or m['intervals']>=dmin]\n    if not merged: return pd.DataFrame()\n    return pd.DataFrame(merged)")
ns=dict(K.__dict__); exec(src.replace("def detect_events","def det"),ns); det=ns['det']
def runs(train,test,t0,seeds,n,**kw):
    base=K.Baseline().fit(train); wk=(test.ts.max()-test.ts.min()).days/7; o=[]
    def dt(f):
        ev=det(pd.concat([train,f]).reset_index(drop=True),base,**kw); return ev[ev.start>=t0].reset_index(drop=True)
    for s in seeds:
        inj,tr=K.inject_faults(test,np.random.default_rng(s),n); o.append(K.score_detection(dt(inj),tr,wk))
    r=lambda k,f:np.mean([x[k][f] for x in o])
    return dict(drift=r('drift','recall'),idle=r('idle','recall'),pf=r('pf','recall'),rec=r('overall','recall'),prec=r('overall','precision'),f1=r('overall','f1'),clean=len(dt(test)))
if __name__=='__main__':
    T=pd.Timestamp
    tr=df[df.ts<T('2018-07-01')].reset_index(drop=True); te=df[df.ts>=T('2018-07-01')].reset_index(drop=True)
    print('shipped on test',runs(tr,te,T('2018-07-01'),SE,20))
    # tuning ONLY on Jan-Jun: fit Jan-Mar, validate Apr-Jun
    a=df[df.ts<T('2018-04-01')].reset_index(drop=True); b=df[(df.ts>=T('2018-04-01'))&(df.ts<T('2018-07-01'))].reset_index(drop=True)
    res=[]
    for zk,dm,pfd,idk in itertools.product([.8,1,1.2,1.5,1.8],[0,8,16],[.18,.24],[40]):
        kw=dict(zk=zk,dmin=dm,pfd=pfd,idk=idk); r=runs(a,b,T('2018-04-01'),[1001,1002,1003],10,**kw); res.append((r['f1'],kw,r))
    res.sort(key=lambda x:-x[0])
    for x in res[:6]: print({k:round(v,3) for k,v in x[2].items()},x[1])
    print('default val',[ {k:round(v,3) for k,v in x[2].items()} for x in res if x[1]==dict(zk=1,dmin=0,pfd=.18,idk=40)])
    k=res[0][1]; print('CHOSEN',k,'TEST',runs(tr,te,T('2018-07-01'),SE,20,**k))
