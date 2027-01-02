"""Extra analyses for the revision. Uses only the saved measurements (no GPU).
Usage: python revision_analysis.py <phase2_t4 folder>   Writes revision_results.txt/.json next to this file.
All of this was specified AFTER the results were known."""
import sys, json, types, itertools
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(sys.argv[1]); OUT = Path(__file__).resolve().parent
REF = "V3_dense_full"; EPS = 0.1; B = 10000
lines, J = [], {}
def say(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)
SRC = (ROOT/"frozen_simulator.py").read_text(encoding="utf-8")

def load(exp):
    d = ROOT/exp; s = types.ModuleType("s"); exec(SRC, s.__dict__)
    pr = json.loads((d/"results/protocol_frozen.json").read_text())
    s.SLO_REGIMES = {m:{k:tuple(v) for k,v in t.items()} for m,t in pr["slo_limits_ms"].items()}
    s.configure(pd.read_csv(d/"results/t4_profile_grid.csv"), pd.read_csv(d/"results/t4_profile_costs.csv"), json.loads((d/"results/kv_capacity_tokens.json").read_text()))
    gt = {t: pd.read_csv(d/f"results/gt_summary_{t}.csv") for t in ("conv","code")}
    tr = {t: pd.read_csv(d/f"data/trace_{t}_120.csv") for t in ("conv","code")}
    return d, s, gt, tr

def loss(tt, tp, cost, a, b, lam=10.):
    return cost/.70 + lam*(np.maximum(0,(tt-a)/a)+np.maximum(0,(tp-b)/b))

def scen(s, pred):
    """One row per variant x scenario: chosen index, tied indices, measured regrets."""
    rows = []
    for (v,m,t,q),x in pred.groupby(["variant","model_tag","trace","qps"]):
        x = x.reset_index(drop=True)
        for tier,(a,b) in s.SLO_REGIMES[m].items():
            g = loss(x.gt_p99_ttft_ms.values,x.gt_p99_tpot_ms.values,x.gpu_cost_per_hr.values,a,b)
            p = loss(x.sim_p99_ttft_ms.values,x.sim_p99_tpot_ms.values,x.gpu_cost_per_hr.values,a,b)
            tie = np.isclose(p,p.min(),rtol=1e-9,atol=1e-9); r = g-g.min(); i = int(np.argmin(p)); o = int(np.argmin(g))
            ok = lambda k: x.gt_p99_ttft_ms[k]<=a and x.gt_p99_tpot_ms[k]<=b
            rows.append(dict(variant=v,model=m,trace=t,qps=q,tier=tier,pick=x.cfg_id[i],oracle=x.cfg_id[o],R=r[i],Rt=r[tie].mean(),
                             miss=int(ok(o) and not ok(i)),top1=int(i==o),pi=i,tie=tie))
    return pd.DataFrame(rows)

def compare(S, v, col, scope=None, ref=REF, seed=0):
    k = ["model","trace","qps","tier"]; X = S if scope is None else S[S.trace==scope]
    w = X.pivot(index=k,columns="variant",values=col); d = w[v]-w[ref]
    c = d.groupby(level=["model","trace","qps"]).mean().values; n = len(c)   # equal cluster sizes (3 tiers)
    bs = c[np.random.default_rng(seed).integers(0,n,(B,n))].mean(1)
    signs = np.array(list(itertools.product((1,-1),repeat=n))); p = np.mean(np.abs((signs*c).mean(1)) >= abs(c.mean())-1e-12)
    lo,hi = np.percentile(bs,[2.5,97.5]); l9,h9 = np.percentile(bs,[5,95])
    return dict(diff=c.mean(),lo=lo,hi=hi,lo90=l9,hi90=h9,p=p,worse=int((d>1e-9).sum()),better=int((d<-1e-9).sum()),nz=int((abs(c)>1e-9).sum()),n=n,
                maxabs=float(d.abs().max()),equiv=bool(l9>-EPS and h9<EPS))
def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r,i in enumerate(o): run = max(run,(len(ps)-r)*ps[i]); adj[i] = min(1,run)
    return adj

# extra calibrations for T6 (post hoc; simulator loop untouched)
def refit(s, mode):
    orig = s.fit_profile_model
    def f(model_tag, density="dense", batch_contention=True):
        sub = s.prof_df[s.prof_df.model_tag==model_tag]; pf = sub[sub.phase=="prefill"]; dc = sub[sub.phase=="decode"]
        if mode.startswith("6pt") or mode=="4pt_pf_dense_dc": pf = pf[pf.ctx_tokens.isin([64,1024])&(pf.batch_size==1)]
        if mode.startswith("6pt"): dc = dc[dc.ctx_tokens.isin([128,1024])&dc.batch_size.isin([1,64])]
        x = (pf.ctx_tokens*pf.batch_size).values.astype(float)
        slope = max(1e-4,float(np.linalg.lstsq(np.vstack([np.ones_like(x),x]).T,pf.latency_ms.values,rcond=None)[0][1]))
        bs,cx,y = dc.batch_size.values.astype(float),dc.ctx_tokens.values.astype(float),dc.latency_ms.values
        cols = [np.ones_like(bs),bs]+([bs*cx/1024] if not mode.endswith("noctx") else [])
        k = np.linalg.lstsq(np.vstack(cols).T,y,rcond=None)[0]; a,b,c = max(1.,k[0]),max(0.,k[1]),(max(0.,k[2]) if len(k)>2 else 0.)
        g = float(pf.profile_gpu_s.sum()+dc.profile_gpu_s.sum())
        return dict(pf_slope=slope,decode_fn=lambda n,ctx:a+b*n+c*(n*ctx/1024),grid_gpu_s=g,total_gpu_s=g)
    return orig, f

for exp,name in (("experiment2_reachable","E2"),("experiment1_overload","E1")):
    d,s,gt,tr = load(exp); say(f"\n================ {name} {exp}")
    pred = pd.concat([s.predict(gt[t],tr[t]) for t in ("conv","code")],ignore_index=True)
    allv = dict(s.VARIANTS)
    for mode in ("dense_noctx","6pt_ctx"):
        orig,f = refit(s,mode); s.fit_profile_model = f; s.VARIANTS = {mode:allv[REF]}
        pred = pd.concat([pred]+[s.predict(gt[t],tr[t]) for t in ("conv","code")],ignore_index=True); s.fit_profile_model = orig
    s.VARIANTS = allv
    S = scen(s,pred); J[name] = {}
    say("\n-- summary (R, tie-averaged R, miss%, top1%, MAPE%, grid s, code R, code Rt)")
    mp = pred.groupby("variant").e2e_ape.mean()*100; gs = pred.groupby("variant").grid_gpu_s.mean()
    g = S.groupby("variant"); T = pd.DataFrame(dict(R=g.R.mean(),Rt=g.Rt.mean(),miss=g.miss.mean()*100,top1=g.top1.mean()*100,mape=mp,grid=gs))
    for t in ("conv","code"): T["R_"+t] = S[S.trace==t].groupby("variant").R.mean(); T["Rt_"+t] = S[S.trace==t].groupby("variant").Rt.mean()
    T["xR"] = T.R/T.R[REF]; T["xRt"] = T.Rt/T.Rt[REF]; say(T.round(3).to_string()); J[name]["summary"] = T.to_dict("index")
    vs = [v for v in s.ORDER if v!=REF]
    for scope in (None,"code"):
        for col in ("R","Rt"):
            C = {v:compare(S,v,col,scope) for v in vs}; h = holm([C[v]["p"] for v in vs])
            for v,a in zip(vs,h): C[v]["holm"] = a
            for v in ("dense_noctx","6pt_ctx"): C[v] = compare(S,v,col,scope)
            say(f"\n-- {col} minus V3, scope={scope or 'all'}; cluster bootstrap CIs; exact sign-flip p; Holm over 7; equivalence |d|<{EPS} by 90% CI")
            say(pd.DataFrame(C).T.to_string(float_format=lambda z:f"{z:.4f}")); J[name][f"{col}_{scope or 'all'}"] = C
    c = compare(S,"A4_sparse_profile","R",None,ref="A2_no_batch_cont"); say("A4 minus A2, R:",{k:(round(float(v),4)) for k,v in c.items()})
    c = compare(S,"A4_sparse_profile","R",None,ref="dense_noctx"); say("A4 minus dense_noctx, R:",{k:(round(float(v),4)) for k,v in c.items()})
    k = ["model","trace","qps","tier"]; W = S.pivot(index=k,columns="variant",values="R"); PK = S.pivot(index=k,columns="variant",values="pick"); OR = S[S.variant==REF].set_index(k).oracle
    for v in ("A2_no_batch_cont","A4_sparse_profile","V2_medium_cb","dense_noctx","6pt_ctx"):
        m = (W[v]-W[REF]).abs()>1e-9; say(f"\n-- scenarios where {v} differs from V3"); say(pd.DataFrame(dict(oracle=OR[m],pick=PK[v][m],pickV3=PK[REF][m],R=W[v][m],R_V3=W[REF][m])).round(3).to_string())

    # ---- measurement noise: recommendations are fixed, only the measured P99s move
    G = pd.concat(gt.values(),ignore_index=True); files = {}
    for r in G.itertuples():
        for tag in (getattr(r,"load",None),r.qps,int(r.qps)):
            for pat in (f"{r.model_tag}_{r.cfg_id}_{r.trace}_{tag}.csv",f"{r.model_tag}_{r.cfg_id}_{r.trace}_qps{tag}.csv"):
                p = d/"results/gt_requests"/pat
                if p.exists(): files[(r.model_tag,r.cfg_id,r.trace,r.qps)] = p
    assert len(files)==144
    groups = {}
    for (m,t,q),x in pred[pred.variant==REF].groupby(["model_tag","trace","qps"]):
        x = x.reset_index(drop=True); q_ = [pd.read_csv(files[(m,c,t,q)]) for c in x.cfg_id]
        groups[(m,t,q)] = (x.gt_p99_ttft_ms.values,x.gt_p99_tpot_ms.values,x.gpu_cost_per_hr.values,np.array([z.ttft_s.values*1e3 for z in q_]),np.array([z.tpot_s.values*1e3 for z in q_]),list(x.cfg_id))
    vv = ["A4_sparse_profile","V2_medium_cb",REF,"A2_no_batch_cont","A1_no_phase_sep","A3_no_queue_sim"]
    lk = {(r.variant,r.model,r.trace,r.qps,r.tier):(r.pi,r.tie) for r in S.itertuples() if r.variant in vv}
    def rescore(meas):
        out = {v:[] for v in vv}; same = []; zero = []
        for (m,t,q),(tt,tp) in meas.items():
            cost = groups[(m,t,q)][2]; t0,p0 = groups[(m,t,q)][:2]
            for tier,(a,b) in s.SLO_REGIMES[m].items():
                l = loss(tt,tp,cost,a,b); r = l-l.min(); l0 = loss(t0,p0,cost,a,b); o = int(np.argmin(l0)); same.append(int(np.argmin(l))==o); zero.append(r[o])
                for v in vv: out[v].append(r[lk[(v,m,t,q,tier)][0]])
        return [np.mean(out[v]) for v in vv]+[np.mean(same),np.mean(zero)]
    base = rescore({k:v[:2] for k,v in groups.items()}); say("\nnoise check, no noise:",np.round(base,4)); rng = np.random.default_rng(1); J[name]["noise"] = {}
    def report(tag,R):
        R = np.array(R); D = R[:,0]-R[:,2]; q = lambda z:np.percentile(z,[2.5,50,97.5]).round(3).tolist()
        o = {v:dict(mean=round(R[:,i].mean(),3),ci=q(R[:,i])) for i,v in enumerate(vv)}
        o.update(A4_minus_V3=dict(mean=round(D.mean(),4),ci=q(D),p_within_eps=float((abs(D)<EPS).mean()),p_A4_worse=float((D>1e-9).mean())),V2_minus_V3=q(R[:,1]-R[:,2]),A2_minus_V3=q(R[:,3]-R[:,2]),A1_min=float(R[:,4].min()),A3_min=float(R[:,5].min()),
                 oracle_same=round(R[:,6].mean(),3),oracle_self_regret=round(R[:,7].mean(),4))
        J[name]["noise"][tag] = o; say(f"\n[{tag}] "+json.dumps(o))
    NB = 2000
    rel = []
    for blk in (1,10):
        R = []; P = {k:[] for k in groups}
        for _ in range(NB):
            st = rng.integers(0,120,(120+blk-1)//blk); ix = ((st[:,None]+np.arange(blk))%120).ravel()[:120]
            me = {k:(np.quantile(v[3][:,ix],.99,axis=1),np.quantile(v[4][:,ix],.99,axis=1)) for k,v in groups.items()}
            R.append(rescore(me)); [P[k].append(me[k]) for k in groups]
        hw = {n:[] for n in ("ttft","tpot")}
        for k,z in P.items():
            z = np.array(z)
            for i,n in enumerate(("ttft","tpot")): l,h = np.percentile(z[:,i],[2.5,97.5],axis=0); hw[n] += list((h-l)/2/groups[k][i]*100)
        say(f"request resampling block={blk}: median (p90) half-width of 95% interval on P99, % : "+", ".join(f"{n} {np.median(v):.1f} ({np.percentile(v,90):.1f})" for n,v in hw.items()))
        J[name][f"p99_halfwidth_blk{blk}"] = {n:[float(np.median(v)),float(np.percentile(v,90))] for n,v in hw.items()}
        report(f"request bootstrap, block {blk}",R)
    for sd in (.05,.10,.20):
        R = [rescore({k:(v[0]*np.exp(rng.normal(0,sd,12)),v[1]*np.exp(rng.normal(0,sd,12))) for k,v in groups.items()}) for _ in range(NB)]
        report(f"independent run noise sd={sd}",R)

    if name=="E2":   # ---- T7: bias on the 14 session-2 runs
        s2 = json.loads((OUT/"session2_runs.json").read_text()); say("\n-- session-2 runs:",len(s2)); J[name]["session"] = {}
        for f in (.8,.9,.95,1.05,1.1,1.2):
            me = {}
            for (m,t,q),v in groups.items():
                ld = G[(G.model_tag==m)&(G.trace==t)&(G.qps==q)].load.iloc[0]; w = np.array([f if f"{m}_{c}_{t}_{ld}" in s2 else 1. for c in v[5]]); me[(m,t,q)] = (v[0]*w,v[1]*w)
            r = rescore(me); ch = []
            for (m,t,q),(tt,tp) in me.items():
                for tier,(a,b) in s.SLO_REGIMES[m].items():
                    o0 = int(np.argmin(loss(*groups[(m,t,q)][:3],a,b))); o1 = int(np.argmin(loss(tt,tp,groups[(m,t,q)][2],a,b)))
                    if o0!=o1: ch.append((t,q,tier,groups[(m,t,q)][5][o0],groups[(m,t,q)][5][o1]))
            nr = sum(a[3][:2]!=a[4][:2] for a in ch); say(f"session-2 latencies x{f}: R A4 {r[0]:.4f} V2 {r[1]:.4f} V3 {r[2]:.4f}; oracle config changes {len(ch)}/12, replica-count changes {nr}: {ch}")
            J[name]["session"][str(f)] = dict(A4=r[0],V2=r[1],V3=r[2],changes=len(ch),replica_changes=nr)
        x = S[S.model!="qwen7b_awq"]; say("without qwen7b_awq (24 scenarios):",x.groupby("variant")[["R","Rt"]].mean().round(3).to_dict("index"))
        J[name]["no7b"] = x.groupby("variant")[["R","Rt"]].mean().to_dict("index")
        x = s.prof_df
        for m in s.SLO_REGIMES:
            f = s.fit_profile_model(m,"sparse")["decode_fn"]; y = x[(x.model_tag==m)&(x.phase=="decode")]
            say("A4 decode-fit error % at profiled points",m,{f"ctx{c}": {int(b):round((f(b,c)/l-1)*100) for b,l in zip(z.batch_size,z.latency_ms)} for c,z in y.groupby("ctx_tokens")})
    # ---- S2 break-even
    sv = T.grid[REF]-T.grid["A4_sparse_profile"]; usd = sv/3600*.35; dR = T.R["A4_sparse_profile"]-T.R[REF]; say(f"\nbreak-even: saves {sv:.1f} GPU-s = ${usd:.4f}; dR={dR:.4f}; cost ${dR*.7:.4f}/h; horizon {usd/(dR*.7)*60:.1f} min" if dR>0 else f"\nbreak-even: saves {sv:.1f} GPU-s = ${usd:.4f}; dR={dR:.4f} (no crossover)")
(OUT/"revision_results.txt").write_text("\n".join(lines),encoding="utf-8")
(OUT/"revision_results.json").write_text(json.dumps(J,indent=1,default=lambda o:o.item() if hasattr(o,"item") else str(o)),encoding="utf-8")
