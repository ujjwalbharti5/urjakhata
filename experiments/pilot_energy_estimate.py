"""Pilot energy-saving estimate (slide 12, about 2%). Inputs are published audit figures for two Belgaum foundries;
Glow Cast total kWh is derived from its energy cost and unit rate. An estimate, not a measured result."""
import numpy as np
# ---- two real audited foundries in Belgaum (BEE/TERI audits) ----
plants = {
 # Glow Cast: 1,712 t melted at 633 kWh/t; energy cost Rs 107 lakh at Rs 6.19/kWh; leak saving 45,178 kWh
 "Glow Cast": dict(total=107e5/6.19, furnace=1712*633, sec=633, leak=45178, sold=1051),
 # Vinsavi: 38.7 t/month sold at 1,488 kWh/t; 54 t/month charged at 747 kWh/t; leak+pressure saving 3,194 kWh
 "Vinsavi": dict(total=38.7*12*1488, furnace=54*12*747, sec=747, leak=3194, sold=38.7*12),
}
melt_kwh_t = dict(low=2.35, mid=13.0, high=20.0)   # Kolhapur monitoring case, no-overfilling practice, kWh display
idle_pct = dict(low=0.6, mid=0.6, high=1.3)
print("idle case, Coimbatore: 36,000 kWh on 225 t/month =", round(36000/2700,1), "kWh/t sold ->",
      [round(100*36000/(2700*s),2) for s in (900,1000,1200)], "% at 900/1000/1200 kWh/t")
for n,p in plants.items():
    fs=p["furnace"]/p["total"]; leak=100*p["leak"]/p["total"]
    print(f"\n{n}: total {p['total']:,.0f} kWh, furnace share {fs:.0%}, leaks {leak:.2f}% of plant, per tonne sold {p['total']/p['sold']:.0f} kWh")
    for k in ("low","mid","high"):
        m=100*melt_kwh_t[k]/p["sec"]*fs; pot=m+leak+idle_pct[k]
        print(f"   {k:4s} melting {m:.2f}%  potential {pot:.2f}%  half of melting+leaks acted on: {0.5*(m+leak)+idle_pct[k]:.2f}%")
# ---- spread ----
r=np.random.default_rng(3); n=400000; T=lambda a,b,c:r.triangular(a,b,c,n)
m=T(.3,1.2,2.4); l=T(.45,1.3,2.6); i=T(.3,.6,1.3); f=r.uniform(.40,.60,n)
pot=m+l+i; real=(m+l)*f+i
q=lambda x:[round(float(v),2) for v in (x.mean(),*np.percentile(x,[5,10,50,90,95]))]
print("\npotential mean,p5,p10,p50,p90,p95",q(pot),"max",round(pot.max(),2)); print("realised ",q(real),"max",round(real.max(),2))
print("melting realised",q(m*f),"leaks realised",q(l*f),"idle",q(i))
print("all-low realised",.3*.4+.45*.4+.3,"| everything acted on, high end",2.4+2.6+1.3)
for sd in (5,8,10): print("heat-to-heat spread",sd,"% -> smallest furnace change provable with 225 heats each side:",round(sd*np.sqrt(2*7.84/225),2),"%")
