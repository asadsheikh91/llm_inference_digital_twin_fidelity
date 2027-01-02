"""Scores the repeated runs and the BurstGPT trace (revision experiment). No GPU needed.
Usage: python repeats_analysis.py <runs folder with 7b/ and small/>   Writes repeats_results.txt/.json next to this file."""
import sys, json, hashlib, itertools
from pathlib import Path
import numpy as np, pandas as pd
ROOT, OUT = Path(sys.argv[1]), Path(__file__).resolve().parent
REF, A4, EPS, B = "V3_dense_full", "A4_sparse_profile", 0.1, 10000
ORDER = ["V0_analytical","V1_sparse_coarse","V2_medium_cb",REF,"A1_no_phase_sep","A2_no_batch_cont","A3_no_queue_sim",A4]
M = ["p99_ttft_ms","p99_tpot_ms","p99_e2e_s"]; W = ["model_tag","trace","qps"]; K = W+["tier"]
lines, J = [], {}
def say(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
parts = {p: ROOT/p for p in ("7b","small")}
pr = {p: json.loads((d/"results/protocol_frozen.json").read_text()) for p,d in parts.items()}

say("== integrity")
gt = []
for p,d in parts.items():
    g = pd.read_csv(d/"results/gt_runs.csv"); gt.append(g); bad = 0; tok = 0; delta = 0; delays = []
    tr = {t: pd.read_csv(d/f"data/trace_{t}_120.csv") for t in ("conv","code","chat")}
    for r in g.itertuples():
        q = pd.read_csv(d/f"results/gt_requests/rep{r.rep}_{r.model_tag}_{r.cfg_id}_{r.trace}_{r.load}.csv")
        bad += int(len(q)!=120 or not q.ok.all()); tok += int((q.prompt_tokens.values!=tr[r.trace].ContextTokens.values).any() or (q.completion_tokens.values!=tr[r.trace].GeneratedTokens.values).any())
        delta = max(delta, abs(q.ttft_s.quantile(.99)*1e3-r.p99_ttft_ms), abs(q.tpot_s.quantile(.99)*1e3-r.p99_tpot_ms)); delays.append(q.send_delay_s.max()*1e3)
    say(p,"runs",len(g),"duplicates",int(g.duplicated(["rep","model_tag","cfg_id","trace","load"]).sum()),"incomplete",bad,"token mismatch",tok,"attempts>1:",int((g.attempts>1).sum()),"max P99 recompute diff",round(delta,4),
        "max send delay ms",round(max(delays),1),"| simulator",sha(d/"data/frozen_simulator.py")==pr[p]["simulator_sha256"],"recs locked",sha(d/"results/recommendations_locked.csv")==pr[p]["recommendations_sha256"],"chat trace",sha(d/"data/trace_chat_120.csv")==pr[p]["chat_trace_sha256"],"last start h",g.started_h.max())
gt = pd.concat(gt,ignore_index=True)
PRED = pd.concat([pd.read_csv(d/"results/sim_predictions_locked.csv") for d in parts.values()],ignore_index=True)
e2 = pd.read_csv(parts["7b"]/"data/exp2_gt_summary.csv"); SLO = pr["7b"]["slo_limits_ms"]
CFG = list(dict.fromkeys(PRED.cfg_id)); assert len(CFG)==12
say("throughput range",gt.throughput_rps.min(),gt.throughput_rps.max(),"| requests",len(gt)*120)

def loss(tt,tp,c,a,b): return c/.70+10*(np.maximum(0,(tt-a)/a)+np.maximum(0,(tp-b)/b))
def scen(meas):
    d = PRED[["variant","model_tag","cfg_id","trace","qps","gpu_cost_per_hr","sim_p99_ttft_ms","sim_p99_tpot_ms","sim_p99_e2e_s"]].merge(meas[["model_tag","cfg_id","trace","qps"]+M],on=["model_tag","cfg_id","trace","qps"]); rows = []
    for (v,m,t,q),x in d.groupby(["variant"]+W):
        x = x.set_index("cfg_id").reindex(CFG); assert x.p99_e2e_s.notna().all(); c = x.gpu_cost_per_hr.values
        mape = (abs(x.sim_p99_e2e_s-x.p99_e2e_s)/x.p99_e2e_s).mean()*100
        for tier,(a,b) in SLO[m].items():
            g = loss(x.p99_ttft_ms.values,x.p99_tpot_ms.values,c,a,b); p = loss(x.sim_p99_ttft_ms.values,x.sim_p99_tpot_ms.values,c,a,b)
            r = g-g.min(); i,o = int(np.argmin(p)),int(np.argmin(g)); tie = np.isclose(p,p.min(),rtol=1e-9,atol=1e-9); ok = (x.p99_ttft_ms.values<=a)&(x.p99_tpot_ms.values<=b)
            rows.append(dict(variant=v,model_tag=m,trace=t,qps=q,tier=tier,pick=CFG[i],oracle=CFG[o],R=r[i],Rt=r[tie].mean(),miss=100*int(ok[o] and not ok[i]),top1=100*int(i==o),reach=int(ok.any()),mape=mape,rand=r.mean()))
    return pd.DataFrame(rows)
def compare(S,v,col,ref=REF):
    w = S.pivot(index=K,columns="variant",values=col); d = w[v]-w[ref]; c = d.groupby(level=W).mean().values; n = len(c)
    bs = c[np.random.default_rng(0).integers(0,n,(B,n))].mean(1)
    signs = ((np.arange(2**n)[:,None]>>np.arange(n))&1)*2-1; p = np.mean(abs(signs@c/n)>=abs(c.mean())-1e-12)
    lo,hi = np.percentile(bs,[2.5,97.5]); l9,h9 = np.percentile(bs,[5,95])
    return dict(diff=c.mean(),lo=lo,hi=hi,lo90=l9,hi90=h9,p=p,worse=int((d>1e-9).sum()),better=int((d<-1e-9).sum()),nz=int((abs(c)>1e-9).sum()),n=n,equiv=bool(l9>-EPS and h9<EPS))
def holm(ps):
    o = np.argsort(ps); a = np.empty(len(ps)); run = 0
    for r,i in enumerate(o): run = max(run,(len(ps)-r)*ps[i]); a[i] = min(1,run)
    return a

say("\n== T1 spread between repeats (percent)")
g = gt.groupby(["model_tag","cfg_id","trace","load"])[M]; rng = (g.max()-g.min())/g.mean()*100; cv = g.std()/g.mean()*100
say("range:\n",rng.describe(percentiles=[.5,.9,.95]).round(2).to_string()); say("sd/mean:\n",cv.describe(percentiles=[.5,.9,.95]).round(2).to_string())
say("median range by model:\n",rng.groupby(level=0).median().round(2).to_string())
J["range"] = rng.describe(percentiles=[.5,.9]).to_dict()

mean = gt.groupby(["model_tag","cfg_id","trace","qps"],as_index=False)[M].mean()
sets = {f"rep{r}":gt[gt.rep==r] for r in (1,2,3)}; sets["mean"] = mean; sets["exp2"] = e2
S = {k:scen(v) for k,v in sets.items()}
say("\n== mean regret by trace and measurement set (rep3 has the two small models only)")
for col in ("R","Rt"):
    T = pd.concat({k:s.groupby(["trace","variant"])[col].mean().unstack()[ORDER] for k,s in S.items()}); say(col+"\n",T.round(3).to_string()); J[col] = {f"{a}|{b}":r.to_dict() for (a,b),r in T.iterrows()}
def table(s): 
    t = s.groupby("variant")[["R","Rt","miss","top1","mape"]].mean().loc[ORDER]; t["xR"] = t.R/t.R[REF]; t["xRt"] = t.Rt/t.Rt[REF]; return t
X = S["mean"]
for t in ("chat","conv","code","all"):
    s = X if t=="all" else X[X.trace==t]; T = table(s); one = s[s.variant==REF]
    say(f"\n-- mean of repeats, {t}: {len(one)} scenarios, reachable {one.reach.sum()}, two-GPU oracle {one.oracle.str.startswith('r2').sum()}, random {one.rand.mean():.3f}\n",T.round(3).to_string()); J["table_"+t] = T.to_dict("index")
    for col in ("R","Rt"):
        vs = [v for v in ORDER if v!=REF]; C = {v:compare(s,v,col) for v in vs}
        for v,h in zip(vs,holm([C[v]["p"] for v in vs])): C[v]["holm"] = h
        say(f"{col} minus V3\n",pd.DataFrame(C).T.to_string(float_format=lambda z:f"{z:.4f}")); J[f"cmp_{t}_{col}"] = C
say("\nchat R per model\n",X[X.trace=="chat"].groupby(["model_tag","variant"]).R.mean().unstack()[ORDER].round(3).to_string())
say("\n== A4-V3 in each set")
for k,s in S.items():
    for t in ["all"]+sorted(s.trace.unique()):
        z = s if t=="all" else s[s.trace==t]; c = compare(z,A4,"R"); say(k,t,"n",c["n"]*3,{a:round(float(c[a]),4) for a in ("diff","lo","hi","lo90","hi90","worse","better","equiv")}); J[f"a4_{k}_{t}"] = c
for v in (A4,"V2_medium_cb","A2_no_batch_cont"):
    w = X.pivot(index=K,columns="variant",values="R"); pk = X.pivot(index=K,columns="variant",values="pick"); m = abs(w[v]-w[REF])>1e-9
    say(f"\nscenarios (mean of repeats) where {v} and V3 differ in regret\n",pd.DataFrame(dict(oracle=X[X.variant==REF].set_index(K).oracle[m],pick=pk[v][m],pickV3=pk[REF][m],R=w[v][m],R3=w[REF][m])).round(3).to_string())
say("\nremaining A4 regret\n",X[(X.variant==A4)&(X.R>1e-9)].drop(columns=["variant","mape","rand"]).round(3).to_string(index=False))

say("\n== oracle stability")
O = {k:s[s.variant==REF].set_index(K).oracle for k,s in S.items()}
for n,ks in (("reps1-2, all models",["rep1","rep2"]),("reps1-3, small models",["rep1","rep2","rep3"]),("mean vs exp2",["mean","exp2"])):
    d = pd.DataFrame({k:O[k] for k in ks}).dropna(); same = d.nunique(axis=1)==1; gpu = d.apply(lambda c:c.str[:2]).nunique(axis=1)==1
    say(n,"same config",int(same.sum()),"same GPU count",int(gpu.sum()),"of",len(d)); say(d[~same].to_string()); J["oracle "+n] = [int(same.sum()),int(gpu.sum()),len(d)]
    if "small" not in n: q = d.index.get_level_values(0)=="qwen7b_awq"; say("   7b only: config",int(same[q].sum()),"GPU",int(gpu[q].sum()),"of",int(q.sum()))
# regret of the Experiment 2 oracle measured in the repeats
say("\nregret, in the repeats, of the configuration Experiment 2 called best:")
z = []
for (m,t,q),x in mean.merge(e2[W].drop_duplicates()).groupby(W):
    x = x.set_index("cfg_id").reindex(CFG); c = np.array([.35*int(i[1]) for i in CFG])
    for tier,(a,b) in SLO[m].items(): l = loss(x.p99_ttft_ms.values,x.p99_tpot_ms.values,c,a,b); z.append(l[CFG.index(O["exp2"][(m,t,q,tier)])]-l.min())
say("mean",round(np.mean(z),4),"max",round(max(z),4)); J["exp2_oracle_regret"] = [float(np.mean(z)),float(max(z))]

say("\n== T7: change from Experiment 2")
s2 = set(json.loads((OUT/"session2_runs.json").read_text())); d = mean.merge(e2,on=["model_tag","cfg_id","trace","qps"],suffixes=("","_e2")); load = gt.drop_duplicates(W).set_index(W).load
d["key"] = [f"{r.model_tag}_{r.cfg_id}_{r.trace}_{load[(r.model_tag,r.trace,r.qps)]}" for r in d.itertuples()]; d["grp"] = np.where(d.key.isin(s2),"7b, session 2",np.where(d.model_tag=="qwen7b_awq",np.where(d.cfg_id.str.startswith("r2"),"7b, session 1, two GPUs","7b, session 1, one GPU"),"small models"))
for c in M:
    r = (d[c]/d[c+"_e2"]-1)*100; say(c,"all: median",round(r.median(),2),"median abs",round(abs(r).median(),2),"p90 abs",round(abs(r).quantile(.9),2)); say(r.groupby(d.grp).agg(["count","median","min","max"]).round(2).to_string())
for t in ("conv","code"): pass
s7 = X[(X.model_tag=="qwen7b_awq")]; say("7b mean regret, one session, by trace\n",s7.groupby(["trace","variant"]).R.mean().unstack()[ORDER].round(3).to_string()); say("7b conv+code:",s7[s7.trace!="chat"].groupby("variant").R.mean()[ORDER].round(3).to_dict())

say("\n== selection rule and fixed configurations")
cv_ = X[X.trace=="conv"].groupby("variant").R.mean(); say("conv regret in repeats: A4-V3",round(cv_[A4]-cv_[REF],4),"V1-V3",round(cv_["V1_sparse_coarse"]-cv_[REF],3))
F = []
for name,ms in (("exp2",e2),("mean",mean)):
    for (m,t,q),x in ms.groupby(W):
        x = x.set_index("cfg_id").reindex(CFG); c = np.array([.35*int(i[1]) for i in CFG])
        for tier,(a,b) in SLO[m].items(): l = loss(x.p99_ttft_ms.values,x.p99_tpot_ms.values,c,a,b); F += [dict(set=name,trace=t,cfg=i,R=r) for i,r in zip(CFG,l-l.min())]
F = pd.DataFrame(F).groupby(["set","trace","cfg"]).R.mean().unstack(); say(F.round(3).to_string())
b = F.loc[("exp2","conv")]; b = b[b<b.min()+1e-3].index; say("fixed best on Exp2 conv:",list(b),"-> chat",F.loc[("mean","chat"),b].round(3).to_dict(),"avg",round(F.loc[("mean","chat"),b].mean(),3),"| best possible fixed on chat",round(F.loc[("mean","chat")].min(),3)); J["fixed_chat"] = F.loc[("mean","chat"),b].to_dict()

say("\n== conv+code only (the 36 Experiment 2 scenarios), per measurement set")
for k in ("exp2","rep1","rep2","mean"):
    s = S[k][S[k].trace!="chat"]; T = table(s); say(k,"\n",T.round(3).to_string()); J["cc_"+k] = T.to_dict("index")
    for v in (A4,"A2_no_batch_cont","A1_no_phase_sep","A3_no_queue_sim"): c = compare(s,v,"R"); say("  ",v,{a:round(float(c[a]),4) for a in ("diff","lo","hi","lo90","hi90","p","worse","better")})
say("\n== sensitivity: first request on each replica dropped (cold start)")
rows = []
for p,d_ in parts.items():
    for r in pd.read_csv(d_/"results/gt_runs.csv").itertuples():
        q = pd.read_csv(d_/f"results/gt_requests/rep{r.rep}_{r.model_tag}_{r.cfg_id}_{r.trace}_{r.load}.csv").sort_values("req_id"); w = q.iloc[r.replicas:]
        rows.append(dict(rep=r.rep,model_tag=r.model_tag,cfg_id=r.cfg_id,trace=r.trace,load=r.load,qps=r.qps,first=q.ttft_s[:r.replicas].max()*1e3,p99_ttft_ms=w.ttft_s.quantile(.99)*1e3,p99_tpot_ms=w.tpot_s.quantile(.99)*1e3,p99_e2e_s=w.e2e_s.quantile(.99)))
Q = pd.DataFrame(rows); mw = Q.groupby(["model_tag","cfg_id","trace","qps"],as_index=False)[M].mean(); Z = scen(mw)
say("P99 TTFT changed by >10%:",int((abs(Q.p99_ttft_ms/gt.merge(Q[["rep","model_tag","cfg_id","trace","load"]],how="right").p99_ttft_ms-1)>.1).sum()),"of",len(Q))
say(Z.groupby(["trace","variant"]).R.mean().unstack()[ORDER].round(3).to_string()); g = Q.groupby(["model_tag","cfg_id","trace","load"])[M]; rr = (g.max()-g.min())/g.mean()*100; say("range % median/p90/max",rr.median().round(2).to_dict(),rr.quantile(.9).round(2).to_dict(),rr.max().round(1).to_dict())
J["warm"] = dict(R=Z.groupby("variant").R.mean().to_dict(),range_max=rr.max().to_dict())
say("oracle unchanged by dropping them:",int((Z[Z.variant==REF].set_index(K).oracle==O["mean"]).sum()),"of 54")
say("\n== A4 minus the fixed configurations tied on Experiment 2 conv")
L = {}
for (m,t,q),x in mean.groupby(W):
    x = x.set_index("cfg_id").reindex(CFG); c = np.array([.35*int(i[1]) for i in CFG])
    for tier,(a_,b_) in SLO[m].items(): l = loss(x.p99_ttft_ms.values,x.p99_tpot_ms.values,c,a_,b_); L[(m,t,q,tier)] = np.mean([l[CFG.index(i)] for i in b])-l.min()
L = pd.Series(L); L.index.names = K
for t in ("chat","all"):
    a4 = X[X.variant==A4].set_index(K).R; d = (L-a4); d = d if t=="all" else d[d.index.get_level_values("trace")==t]; c = d.groupby(level=W).mean().values; n = len(c)
    bs = c[np.random.default_rng(0).integers(0,n,(B,n))].mean(1); sg = ((np.arange(2**n)[:,None]>>np.arange(n))&1)*2-1
    say(t,"fixed-A4",round(c.mean(),3),"95%",np.percentile(bs,[2.5,97.5]).round(3).tolist(),"p",round(float(np.mean(abs(sg@c/n)>=abs(c.mean())-1e-12)),4),"per workload",c.round(3).tolist()); J["fixed_minus_a4_"+t] = [float(c.mean())]+np.percentile(bs,[2.5,97.5]).tolist()
say("\n== lambda sensitivity, all 54, R for A4/V3/A2")
for lam in (1,3,30,100):
    out = {v:[] for v in (A4,REF,"A2_no_batch_cont")}
    for (v,m,t,q),x in PRED[PRED.variant.isin(out)].merge(mean,on=["model_tag","cfg_id","trace","qps"]).groupby(["variant"]+W):
        x = x.set_index("cfg_id").reindex(CFG); c = x.gpu_cost_per_hr.values
        for a_,b_ in SLO[m].values():
            f = lambda tt,tp: c/.70+lam*(np.maximum(0,(tt-a_)/a_)+np.maximum(0,(tp-b_)/b_)); g_ = f(x.p99_ttft_ms.values,x.p99_tpot_ms.values); out[v].append(g_[int(np.argmin(f(x.sim_p99_ttft_ms.values,x.sim_p99_tpot_ms.values)))]-g_.min())
    say(lam,{k:round(np.mean(v),3) for k,v in out.items()})
for p,d_ in parts.items():   # cross-check with the notebook's own scores
    n = pd.read_csv(d_/"results/summary_by_repeat.csv"); n = n[n.measurements=="mean of repeats"]; mine = X[X.model_tag=="qwen7b_awq"] if p=="7b" else X[X.model_tag!="qwen7b_awq"]
    q = mine.groupby(["trace","variant"]).R.mean(); say("cross-check with notebook",p,"max diff",round(max(abs(q[(r.trace,r.variant)]-r.regret) for r in n.itertuples()),5))
(OUT/"repeats_results.txt").write_text("\n".join(lines),encoding="utf-8")
(OUT/"repeats_results.json").write_text(json.dumps(J,indent=1,default=lambda o:o.item() if hasattr(o,"item") else str(o)),encoding="utf-8")
