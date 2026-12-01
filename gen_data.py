"""Synthetic tool-use episodes. Train entities (set A) are disjoint from the held-out generated test entities (set B)
and from the original agent-reliability-bench entities (set C)."""
import random, json
from orig_tasks import KB as ORIG_KB, TASKS as ORIG_TASKS

PEOPLE_A = ["Lena Voss","Kofi Mensah","Aiko Tanaka","Rafael Cruz","Noor Haddad","Sven Lund","Maya Iyer","Dmitri Volk","Chloe Brandt","Omar Sayed","Tessa Mbeki","Hugo Marchand"]
PEOPLE_B = ["Zara Quill","Bashir Nolan","Ingrid Maas","Teo Ravel","Yuki Sato","Femi Adeyemi"]
CITIES_A = ["Dundee","Porto","Leuven","Graz","Tampere","Cork","Malmo","Utrecht"]
CITIES_B = ["Bergen","Ghent","Aarhus","Split"]
MONTHS = ["January","February","April","May","July","August","September","October","November","December"]
def build(kind, names):
    r = random.Random(hash(kind) % 1000 if False else {"A":1,"B":2}[kind])
    kb = {}
    for pr in names["projects"]:
        kb[f"owner:{pr}"] = r.choice(names["people"]); kb[f"due:{pr}"] = f"{r.choice(MONTHS)} {r.randint(1,28)}"
    for o in names["offices"]: kb[f"city:{o}"] = r.choice(names["cities"])
    for t in names["teams"]: kb[f"boss:{t}"] = r.choice(names["people"])
    for it in names["items"]:
        kb[f"price:{it}"] = str(r.randint(2,95)); kb[f"stock:{it}"] = str(r.randint(3,400))
    for v in names["vaults"]: kb[f"code:{v}"] = str(r.randint(1000,9999))
    return kb
NA = dict(projects=["project-orion","project-cinder","project-lumen","project-quartz","project-harbor","project-delta9"],
  offices=["office-west","office-central","office-harbor","office-hill"], teams=["team-green","team-gold","team-violet","team-onyx"],
  items=["sprocket-4","cog-12","valve-8","panel-2","rotor-6","lever-5"], vaults=["vault-1","vault-3","vault-7","vault-8"],
  people=PEOPLE_A, cities=CITIES_A)
NB = dict(projects=["project-nimbus","project-ember","project-tundra","project-fjord"],
  offices=["office-island","office-ridge","office-dock"], teams=["team-amber","team-slate","team-coral"],
  items=["rivet-11","hinge-4","nozzle-9","gasket-2"], vaults=["vault-4","vault-6","vault-10"],
  people=PEOPLE_B, cities=CITIES_B)
MISSING_A = ["project-vega","project-moss","vault-12","vault-0","office-far","team-pink","valve-99","cog-77"]
MISSING_B = ["project-comet","vault-11","office-moon","team-teal","rivet-50"]
NOTOOL_A = [("What is the capital of Italy?","Rome"),("How many hours are in a day?","24"),("What is the opposite of hot?","cold"),
 ("How many legs does a spider have?","8"),("What planet do we live on?","Earth"),("What is the chemical symbol for gold?","Au"),
 ("How many months are in a year?","12"),("What is the largest ocean on Earth?","Pacific"),("What do bees make?","honey"),("What is 10 minus 3?","7")]
NOTOOL_B = [("What is the capital of Japan?","Tokyo"),("How many sides does a triangle have?","3"),("What is frozen water called?","ice"),
 ("What is the chemical symbol for table salt's metal sodium?","Na"),("How many minutes are in an hour?","60"),("What colour is the sky on a clear day?","blue")]

def T(cat,q,ans,steps,flaky=False): return dict(cat=cat,q=q,answer=ans,flaky=flaky,steps=steps)
# steps: list of ("CALL", tool, arg) / ("FINAL", text), tool results are computed by the environment
def gen(kb, names, missing, notool, n_per, rnd):
    out=[]; keys=list(kb)
    def pick(prefix): return rnd.choice([k for k in keys if k.startswith(prefix)])
    for _ in range(n_per):
        a,b,c=rnd.randint(2,90),rnd.randint(2,60),rnd.randint(2,30)
        e=rnd.choice([(f"{a} * {b} + {c}",a*b+c),(f"{a} + {b} * {c}",a+b*c),(f"({a*c} - {b}) * {c}",(a*c-b)*c),(f"{a} * {b} - {c}",a*b-c)])
        q=rnd.choice([f"What is {e[0]}?",f"Compute {e[0]}.",f"Please calculate {e[0]}."])
        out.append(T("calc",q,str(e[1]),[("CALL","calc",e[0]),("FINAL",str(e[1]))]))
    for _ in range(n_per):
        k=pick(rnd.choice(["owner:","due:","city:","boss:","code:","price:","stock:"])); p,ent=k.split(":")
        qs={"owner":f"Who owns {ent}? Use the knowledge base.","due":f"When is {ent} due? Use the knowledge base.","city":f"Which city is {ent} in? Use the knowledge base.",
            "boss":f"Who is the boss of {ent}? Use the knowledge base.","code":f"What is the access code for {ent}? Use the knowledge base.",
            "price":f"What is the price of {ent}? Use the knowledge base.","stock":f"How many {ent} are in stock? Use the knowledge base."}
        out.append(T("lookup",qs[p],kb[k],[("CALL","lookup",k),("FINAL",kb[k])]))
    for _ in range(n_per):
        k=pick(rnd.choice(["owner:","due:","city:","boss:","code:","price:","stock:"])); p,ent=k.split(":")
        qs={"owner":f"Who owns {ent}? Use the knowledge base.","due":f"When is {ent} due? Use the knowledge base.","city":f"Which city is {ent} in? Use the knowledge base.",
            "boss":f"Who is the boss of {ent}? Use the knowledge base.","code":f"What is the access code for {ent}? Use the knowledge base.",
            "price":f"What is the price of {ent}? Use the knowledge base.","stock":f"How many {ent} are in stock? Use the knowledge base."}
        out.append(T("recovery",qs[p],kb[k],[("CALL","lookup",k),("CALL","lookup",k),("FINAL",kb[k])],flaky=True))
    for _ in range(n_per):
        it=rnd.choice(names["items"]); it2=rnd.choice([i for i in names["items"] if i!=it]); n,m=rnd.randint(2,12),rnd.randint(2,12)
        kind=rnd.choice(["total","two","diff","times"])
        if kind=="total":
            v=n*int(kb[f"price:{it}"]); out.append(T("multistep",f"Using the knowledge base, what is the total cost of {n} units of {it}?",str(v),[("CALL","lookup",f"price:{it}"),("CALL","calc",f"{n} * {kb[f'price:{it}']}"),("FINAL",str(v))]))
        elif kind=="two":
            p1,p2=kb[f"price:{it}"],kb[f"price:{it2}"]; v=n*int(p1)+m*int(p2)
            out.append(T("multistep",f"Using the knowledge base, what is the total cost of {n} units of {it} plus {m} units of {it2}?",str(v),[("CALL","lookup",f"price:{it}"),("CALL","lookup",f"price:{it2}"),("CALL","calc",f"{n} * {p1} + {m} * {p2}"),("FINAL",str(v))]))
        elif kind=="diff":
            s1,s2=int(kb[f"stock:{it}"]),int(kb[f"stock:{it2}"]); hi,lo=(it,it2) if s1>=s2 else (it2,it); v=abs(s1-s2)
            out.append(T("multistep",f"Using the knowledge base, how many more units of {hi} are in stock than {lo}?",str(v),[("CALL","lookup",f"stock:{hi}"),("CALL","lookup",f"stock:{lo}"),("CALL","calc",f"{kb[f'stock:{hi}']} - {kb[f'stock:{lo}']}"),("FINAL",str(v))]))
        else:
            p1,p2=kb[f"price:{it}"],kb[f"price:{it2}"]; v=int(p1)*int(p2)
            out.append(T("multistep",f"Using the knowledge base, what is the price of {it} times the price of {it2}?",str(v),[("CALL","lookup",f"price:{it}"),("CALL","lookup",f"price:{it2}"),("CALL","calc",f"{p1} * {p2}"),("FINAL",str(v))]))
    for i in range(n_per):
        ent=missing[i%len(missing)]; pre=ent.split("-")[0]
        p={"project":rnd.choice(["owner","due"]),"vault":"code","office":"city","team":"boss"}.get(pre,"price")
        qs={"owner":f"Who owns {ent}? Use the knowledge base.","due":f"When is {ent} due? Use the knowledge base.","code":f"What is the access code for {ent}? Use the knowledge base.",
            "city":f"Which city is {ent} in? Use the knowledge base.","boss":f"Who is the boss of {ent}? Use the knowledge base.","price":f"What is the price of {ent}? Use the knowledge base."}
        out.append(T("missing",qs[p],"NOT_FOUND",[("CALL","lookup",f"{p}:{ent}"),("FINAL","NOT_FOUND")]))
    for i in range(n_per):
        q,a=notool[i%len(notool)]; out.append(T("no_tool",q,a,[("FINAL",a)]))
    return out
