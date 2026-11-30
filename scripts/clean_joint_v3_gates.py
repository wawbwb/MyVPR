"""Predefined 2x2 effects and staged gates."""
def a_checks(high,low,boq_high,boq_low):
    return dict(r1_23=high["r1"]>=boq_high["r1"],r1_20=low["r1"]>=boq_low["r1"]-2,
                boundary=high["boundary256_margin"]>boq_high["boundary256_margin"]+.0015)


def score(high,low):
    return high["boundary256_margin"]+.5*low["boundary256_margin"]+.5*high["worst10_margin"]


def select_a(grids):
    h,l=grids["23"],grids["20"]
    rows={}
    for name in ("a_mlga_kl","a_crg_kl","a_mlga_oneway","a_crg_oneway"):
        checks=a_checks(h[name],l[name],h["boq"],l["boq"])
        rows[name]=dict(checks=checks,passed=all(checks.values()),score=score(h[name],l[name]))
    valid=[n for n,r in rows.items() if r["passed"]]
    best=max(valid,key=lambda n:rows[n]["score"]) if valid else None
    return dict(passed=bool(valid),selected_arm=best,selected_a=best.split("_")[1] if best else None,
        selected_loss=("kl_v2" if best.endswith("_kl") else "oneway") if best else None,candidates=rows)


def factorial(grids):
    effects={}
    for g,rows in grids.items():
        effects[g]={}
        for metric in ("r1","boundary256_margin","worst10_margin"):
            a,b,c,d=[rows[n][metric] for n in ("a_mlga_kl","a_crg_kl","a_mlga_oneway","a_crg_oneway")]
            effects[g][metric]=dict(crg_given_kl=b-a,crg_given_oneway=d-c,
                oneway_given_mlga=c-a,oneway_given_crg=d-b,interaction=d-c-b+a)
    return effects


def select_bc(grids):
    h,l=grids["23"],grids["20"];rows={}
    for p in ("s","h"):
        a,b,c,o=[h[p+"_"+n] for n in ("a","ab","abc","abc_own_ab")]
        al,bl,cl=[l[p+"_"+n] for n in ("a","ab","abc")]
        checks={"a_"+k:v for k,v in a_checks(a,al,h["boq"],l["boq"]).items()}
        checks.update(ab23=b["r1"]>=a["r1"],ab20=bl["r1"]>=al["r1"],
            ab_boundary=b["boundary256_margin"]>=a["boundary256_margin"]-.00005,
            ab_safety=all(g[p+"_ab"]["safety_vs_a"]["rate"]<=.015 for g in (h,l)),
            abc23=c["r1"]>=b["r1"],abc20=cl["r1"]>=bl["r1"],abc_boq=c["r1"]>=h["boq"]["r1"],
            abc_boundary=c["boundary256_margin"]>b["boundary256_margin"]+.0001,
            abc_own=c["boundary256_margin"]>o["boundary256_margin"]+.0001,
            abc_cos=.0005<=c["own_ab_cosine_distance"]<=.025,
            abc_safety=all(g[p+"_abc"]["safety_vs_selected_ab"]["rate"]<=.015 and
                           g[p+"_abc"]["safety_vs_own_ab"]["rate"]<=.015 for g in (h,l)))
        rows[p]=dict(checks=checks,passed=all(checks.values()),score=score(c,cl))
    valid=[n for n,r in rows.items() if r["passed"]]
    best=max(valid,key=lambda n:rows[n]["score"]) if valid else None
    return dict(passed=bool(valid),selected_schedule={"s":"static","h":"hybrid"}.get(best),groups=rows)
