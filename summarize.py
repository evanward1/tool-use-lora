import json, random
from collections import defaultdict
def boot(v,n=10000):
    r=random.Random(0); m=sorted(sum(r.choice(v) for _ in v)/len(v) for _ in range(n)); return m[int(.025*n)],m[int(.975*n)]
out={}
for lab in ("base","tuned"):
    rows=json.load(open(f"results/{lab}.json"))["rows"]; d={}
    for name in ("original_24","heldout_36","all_60"):
        rs=[r for r in rows if name=="all_60" or r["set"]==name]; v=[int(r["correct"]) for r in rs]; lo,hi=boot(v)
        cats=defaultdict(list)
        for r in rs: cats[r["cat"]].append(int(r["correct"]))
        fl=[r for r in rs if r["flaky"]]; nt=[r for r in rs if r["cat"]=="no_tool"]
        d[name]=dict(n=len(v),correct=sum(v),acc=round(sum(v)/len(v),3),ci95=[round(lo,3),round(hi,3)],by_cat={c:f"{sum(x)}/{len(x)}" for c,x in cats.items()},
          tool_calls=sum(len(r["calls"]) for r in rs),format_errors=sum(r["format_errors"] for r in rs),
          recovered=f'{sum(bool(r.get("recovered")) for r in fl)}/{len(fl)}',tool_on_no_tool=f'{sum(r["used_tool"] for r in nt)}/{len(nt)}')
    out[lab]=d
json.dump(out,open("results/summary.json","w"),indent=1); print(json.dumps(out,indent=1))
