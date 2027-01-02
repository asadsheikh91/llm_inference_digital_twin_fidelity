"""Second-round analyses: Vidur comparison (C1), disagreement bounds (C3), session shift (C4), A2 test discrepancy (C6), overload break-even (C7).
Usage: python round2_analysis.py <phase2_t4 folder> <Experiment 3 folder>   Writes round2_results.txt next to this file."""
import sys, json, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import beta, spearmanr
P2, E3 = Path(sys.argv[1]), Path(sys.argv[2]); OUT = Path(__file__).resolve().parent; lines = []
def say(*a): s = " ".join(str(x) for x in a); print(s); lines.append(s)
REF, A4 = "V3_dense_full", "A4_sparse_profile"; W = ["model_tag","trace","qps"]; K = W+["tier"]; M = ["p99_ttft_ms","p99_tpot_ms","p99_e2e_s"]; B = 10000
SP = ["sim_p99_ttft_ms","sim_p99_tpot_ms","sim_p99_e2e_s"]
slo = {"exp2": json.loads((E3/"7b/results/protocol_frozen.json").read_text())["slo_limits_ms"],
       "exp1": {"qwen05b":{"tight":(100,8.5),"medium":(350,10),"loose":(1000,12)},"tinyllama1b":{"tight":(150,15),"medium":(500,18),"loose":(2500,25)},"qwen7b_awq":{"tight":(350,40),"medium":(1200,55),"loose":(8000,85)}}}
gt3 = pd.concat([pd.read_csv(E3/p/"results/gt_runs.csv") for p in ("7b","small")]); mean3 = gt3.groupby(["model_tag","cfg_id","trace","qps"],as_index=False)[M].mean()
meas = {"exp2": pd.read_csv(P2/"experiment2_reachable/results/gt_summary.csv"), "exp1": pd.read_csv(P2/"experiment1_overload/results/gt_summary.csv"), "exp3": mean3}
C = ["variant","model_tag","trace","qps","cfg_id","gpu_cost_per_hr"]+SP
own = {"exp2": pd.concat([pd.read_csv(E3/p/"results/sim_predictions_locked.csv") for p in ("7b","small")])[C], "exp1": pd.read_csv(P2/"experiment1_overload/results/sim_predictions_all.csv")[C]}
vall = pd.concat([pd.read_csv(f) for f in sorted((OUT/"vidur").glob("predictions_*.csv"))]); vid = vall[vall.seed==42]   # seed 42 is Vidur's default and the reported run; the others show the spread
pred = {e: pd.concat([own[e], vid[vid.exp==e][C]], ignore_index=True) for e in ("exp1","exp2")}; pred["exp3"] = pred["exp2"]
CFG = [f"r{r}_s{s}_b{b}" for r in (1,2) for s in (4,16,64) for b in (512,2048)]
def loss(tt,tp,c,a,b): return c/.70+10*(np.maximum(0,(tt-a)/a)+np.maximum(0,(tp-b)/b))
def scen(e):
    d = pred[e].merge(meas[e][["model_tag","cfg_id","trace","qps"]+M],on=["model_tag","cfg_id","trace","qps"]); rows = []
    for (v,m,t,q),x in d.groupby(["variant"]+W):
        x = x.set_index("cfg_id").reindex(CFG); assert x.p99_e2e_s.notna().all() and len(x)==12; c = x.gpu_cost_per_hr.values; ape = (abs(x.sim_p99_e2e_s-x.p99_e2e_s)/x.p99_e2e_s).mean()*100
        for tier,(a,b) in slo["exp1" if e=="exp1" else "exp2"][m].items():
            g = loss(x.p99_ttft_ms.values,x.p99_tpot_ms.values,c,a,b); p = loss(x[SP[0]].values,x[SP[1]].values,c,a,b); r = g-g.min(); i,o = int(np.argmin(p)),int(np.argmin(g)); tie = np.isclose(p,p.min(),rtol=1e-9,atol=1e-9)
            ok = (x.p99_ttft_ms.values<=a)&(x.p99_tpot_ms.values<=b); rows.append(dict(variant=v,model_tag=m,trace=t,qps=q,tier=tier,pick=CFG[i],oracle=CFG[o],R=r[i],Rt=r[tie].mean(),miss=100*int(ok[o] and not ok[i]),top1=100*int(i==o),zero=100*int(r[i]<1e-9),rho=spearmanr(g,p).statistic,mape=ape))
    return pd.DataFrame(rows)
S = {e: scen(e) for e in ("exp1","exp2","exp3")}
S["exp3_cc"], S["exp3_chat"] = S["exp3"][S["exp3"].trace!="chat"], S["exp3"][S["exp3"].trace=="chat"]
def cmp(s,v,ref,col="R"):
    w = s.pivot(index=K,columns="variant",values=col); d = w[v]-w[ref]; c = d.groupby(level=W).mean().values; n = len(c); bs = c[np.random.default_rng(0).integers(0,n,(B,n))].mean(1)
    sg = ((np.arange(2**n)[:,None]>>np.arange(n))&1)*2-1; p = float(np.mean(abs(sg@c/n)>=abs(c.mean())-1e-12)); q = np.percentile(bs,[2.5,97.5,5,95]).round(3).tolist()
    return dict(diff=round(c.mean(),4),ci95=q[:2],ci90=q[2:],p_uncorrected=round(p,5),worse=int((d>1e-9).sum()),better=int((d<-1e-9).sum()),n=len(d),workloads_nonzero=int((abs(c)>1e-9).sum()),equiv=bool(q[2]>-.1 and q[3]<.1))
say("== own variants reproduce the paper, and Vidur (C1)")
for e,s in S.items(): say(f"\n{e}: {s[s.variant==REF].shape[0]} scenarios\n",s.groupby("variant")[["mape","rho","top1","zero","miss","R","Rt"]].mean().round(3).to_string())
say("\nVidur MAPE and regret per model, Experiment 2\n",S["exp2"][S["exp2"].variant.str.contains("Vidur_31pt$|Vidur_4pt|V3|A4")].groupby(["variant","model_tag"])[["mape","R"]].mean().unstack().round(3).to_string())
say("\nregret per trace\n",pd.concat({e:S[e].groupby(["variant","trace"]).R.mean().unstack() for e in ("exp1","exp2","exp3")},axis=1).round(3).to_string())
for e in ("exp2","exp3","exp3_cc","exp3_chat","exp1"):
    for v,r in (("Vidur_31pt",REF),("Vidur_4pt",REF),("Vidur_4pt","Vidur_31pt"),("Vidur_31pt_linear",REF),("Vidur_31pt_dispatch",REF),("Vidur_31pt_raw",REF),("Vidur_31pt","V0_analytical"),("Vidur_4pt","V0_analytical")):
        if v in set(S[e].variant): say(e,v,"minus",r,cmp(S[e],v,r))
for e in ("exp2","exp3"):
    w = S[e].pivot(index=K,columns="variant",values="R"); pk = S[e].pivot(index=K,columns="variant",values="pick"); o = S[e].drop_duplicates(K).set_index(K).oracle
    for v in ("Vidur_31pt","Vidur_4pt"):
        m = abs(w[v]-w[REF])>1e-9; say(f"\n{e}: scenarios where {v} and V3 differ in regret\n",pd.DataFrame({"oracle":o[m],"Vidur":pk[v][m],"V3":pk[REF][m],"R_vidur":w[v][m],"R_V3":w[REF][m]}).round(3).to_string())
say("\n== Vidur: spread over the random seeds of its predictor")
def one(e,pr):                                # regret, MAPE, misses and scenarios worse/better than V3 for one prediction set
    d = pr[C].merge(meas[e][["model_tag","cfg_id","trace","qps"]+M],on=["model_tag","cfg_id","trace","qps"]); out = []
    w = S[e][S[e].variant==REF].set_index(K).R
    for (m,t,q),x in d.groupby(W):
        x = x.set_index("cfg_id").reindex(CFG); ape = (abs(x.sim_p99_e2e_s-x.p99_e2e_s)/x.p99_e2e_s).mean()*100
        for tier,(a,b) in slo["exp1" if e=="exp1" else "exp2"][m].items():
            g = loss(x.p99_ttft_ms.values,x.p99_tpot_ms.values,x.gpu_cost_per_hr.values,a,b); i = int(np.argmin(loss(x[SP[0]].values,x[SP[1]].values,x.gpu_cost_per_hr.values,a,b))); out.append((g[i]-g.min(),ape,g[i]-g.min()-w[(m,t,q,tier)]))
    o = np.array(out); return dict(R=round(o[:,0].mean(),3),MAPE=round(o[:,1].mean(),1),worse=int((o[:,2]>1e-9).sum()),better=int((o[:,2]<-1e-9).sum()))
for v in ("Vidur_31pt","Vidur_4pt"):
    for e in ("exp2","exp3","exp1"): say(v,e,{int(s):one(e,vall[(vall.variant==v)&(vall.seed==s)&(vall.exp==("exp1" if e=="exp1" else "exp2"))]) for s in sorted(vall[vall.variant==v].seed.unique())})
say("\n== C3 disagreement bounds (Clopper-Pearson, one-sided 95% upper limit on the share of workloads or scenarios)")
up = lambda k,n: 1. if k==n else beta.ppf(.95,k+1,n-k)
for e in ("exp2","exp3","exp1"):
    w = S[e].pivot(index=K,columns="variant",values="R"); pk = S[e].pivot(index=K,columns="variant",values="pick")
    for v in (A4,"V2_medium_cb"):
        d = w[v]-w[REF]; c = d.groupby(level=W).agg([lambda z:(z>1e-9).any(),lambda z:(abs(z)>1e-9).any()]); n = len(c); a,b = int(c.iloc[:,0].sum()),int(c.iloc[:,1].sum())
        say(e,v,f"scenarios: equal {int((abs(d)<=1e-9).sum())}, better {int((d<-1e-9).sum())}, worse {int((d>1e-9).sum())} of {len(d)}; same config {int((pk[v]==pk[REF]).sum())} | workloads worse {a}/{n} upper {up(a,n):.3f}; workloads different {b}/{n} upper {up(b,n):.3f} | scenario-level upper worse {up(int((d>1e-9).sum()),len(d)):.3f}, different {up(int((abs(d)>1e-9).sum()),len(d)):.3f}")
say("\n== C6 A2 minus V3, Experiment 3: per-workload means")
for col in ("R","Rt"):
    w = S["exp3"].pivot(index=K,columns="variant",values=col); c = (w["A2_no_batch_cont"]-w[REF]).groupby(level=W).mean(); nz = c[abs(c)>1e-9].sort_values(); say(col,nz.round(3).to_dict())
    x = c.values; n = len(x); sg = ((np.arange(2**n)[:,None]>>np.arange(n))&1)*2-1; z = nz.values; k = len(z); s2 = ((np.arange(2**k)[:,None]>>np.arange(k))&1)*2-1
    bs = x[np.random.default_rng(0).integers(0,n,(B,n))].mean(1); say("  nonzero",k,"positive",int((z>0).sum()),"raw permutation p",np.mean(abs(sg@x/n)>=abs(x.mean())-1e-12),"smallest possible p with this many nonzero",2/2**k,"bootstrap skew",round(float(pd.Series(bs).skew()),2),"top-2 share of sum",round(float(np.sort(x)[-2:].sum()/x.sum()),3),"share of resamples without the top 2",round(float((1-2/n)**n),3))
say("\n== C4 same requests, Experiment 3 against Experiment 2")
rows = []
for r in gt3[gt3.trace!="chat"].itertuples():
    p = "7b" if r.model_tag=="qwen7b_awq" else "small"; f = f"{r.model_tag}_{r.cfg_id}_{r.trace}_{r.load}.csv"; a = pd.read_csv(E3/p/f"results/gt_requests/rep{r.rep}_{f}").sort_values("req_id"); b = pd.read_csv(P2/f"experiment2_reachable/results/gt_requests/{f}").sort_values("req_id")
    assert (a.ctx.values==b.ctx.values).all() and (a.gen.values==b.gen.values).all(); k = a.gen.values>=20; rows.append(dict(model=r.model_tag,trace=r.trace,load=r.load,s=int(r.cfg_id.split("_")[1][1:]),rep=r.rep,tpot=np.median(a.tpot_s.values[k]/b.tpot_s.values[k])))
d = pd.DataFrame(rows); pct = lambda s: ((s-1)*100).round(1).to_dict()
say("median change in TPOT of the same request, %:",pct(d.groupby("model").tpot.median()),"| share of runs slower",d.assign(x=d.tpot>1).groupby("model").x.mean().round(3).to_dict())
for g in ("rep","s",["trace","load"]): say("  by",g,pct(d.groupby(["model"]+([g] if isinstance(g,str) else g)).tpot.median()))
a,b = [S[e][S[e].variant==A4].set_index(K).R for e in ("exp2","exp3_cc")]; x = (b-a).sort_values(); say("A4 regret change / 36:",round(x.sum()/36,4),"largest two:",x.tail(2).round(3).to_dict(),"sum/36",round(x.tail(2).sum()/36,4)); e_ = b.drop(x.tail(2).index).mean(),a.drop(x.tail(2).index).mean(); say("mean A4 regret without these two: Exp3",round(e_[0],4),"Exp2",round(e_[1],4))
for v in (REF,):
    p,q = [S[e][S[e].variant==v].set_index(K).R.drop(x.tail(2).index).mean() for e in ("exp3_cc","exp2")]; say("  V3 without these two: Exp3",round(p,4),"Exp2",round(q,4))
envs = {"Exp 1":P2/"experiment1_overload/logs/environment.txt","Exp 2 session 1":P2/"experiment2_reachable/logs/environment.txt","Exp 2 session 2":P2/"experiment2_reachable/logs/environment_session2.txt","Exp 3 7B":E3/"7b/logs/environment.txt","Exp 3 small":E3/"small/logs/environment.txt"}
fz = {k:dict(l.split("==",1) for l in p.read_text(encoding="utf-8").splitlines() if "==" in l and not l.startswith("#")) for k,p in envs.items()}; allk = set().union(*fz.values())
say("packages per session",{k:len(v) for k,v in fz.items()},"| differing:",{n:[v.get(n) for v in fz.values()] for n in sorted(allk) if len({v.get(n) for v in fz.values()})>1})
say("same in all sessions:",{n:fz["Exp 1"].get(n) for n in ("vllm","torch","transformers","triton","nvidia-cuda-runtime","nvidia-cudnn-cu13","nvidia-cublas")}); say("distinct GPU ids",len({u for p in envs.values() for u in __import__("re").findall(r"GPU-[0-9a-f-]+",p.read_text(encoding="utf-8"))}),"of 10")
import types
fs = types.ModuleType("fs"); exec((P2/"frozen_simulator.py").read_text(encoding="utf-8"),fs.__dict__); D = E3/"small/data"; prof = pd.read_csv(D/"exp2_t4_profile_grid.csv"); tr = pd.read_csv(D/"trace_conv_120.csv")
def amp(f): p = prof.copy(); p.latency_ms *= f; fs.configure(p,pd.read_csv(D/"exp2_t4_profile_costs.csv"),json.loads((D/"exp2_kv_capacity_tokens.json").read_text())); return fs.simulate_config("qwen05b",tr,6.093,1,16,512)["sim_p99_ttft_ms"]
z = {f:amp(f) for f in (1,1.03,1.05,1.1)}; say("simulated P99 TTFT of qwen05b conv full r1_s16_b512 when every step is slower:",{k:(round(v,1),f"{100*(v/z[1]-1):+.1f}%") for k,v in z.items()})
say("\n== C7 overload: A4 against V3"); w = S["exp1"].pivot(index=K,columns="variant",values="R"); z = (w[A4]-w[REF]); z = z[abs(z)>1e-9]; say(z.round(3).to_dict())
h = lambda D,g=(429.0-138.7): g*.35/3600/(D*.70)*60; dd = z.sum()/36; say("mean extra regret",round(dd,4),"extra loss $/h",round(dd*.7,3),"minutes",round(h(dd),2),"using Exp 2 saving",round(h(dd,288.0),2)); ci = cmp(S["exp1"],A4,REF); say(ci,"minutes at upper 95%",round(h(ci["ci95"][1]),2))
(OUT/"round2_results.txt").write_text("\n".join(lines),encoding="utf-8")
