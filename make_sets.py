import random, json
from gen_data import *
from harness import episode_messages
KA=build("A",NA); KBB=build("B",NB)
train=gen(KA,NA,MISSING_A,NOTOOL_A,40,random.Random(11))  # 240 episodes
test_b=gen(KBB,NB,MISSING_B,NOTOOL_B,6,random.Random(22))  # 36 held-out generated tasks
# leakage guard
orig_ents=set(k.split(":")[1] for k in ORIG_KB)|set(v for v in ORIG_KB.values())
orig_q=set(t["q"] for t in ORIG_TASKS)
assert not any(t["q"] in orig_q for t in train+test_b)
assert not any(e in t["q"] for t in train for e in orig_ents if "-" in e)
trq=set(t["q"] for t in train); assert not any(t["q"] in trq for t in test_b)
json.dump(KA,open("kb_train.json","w"),indent=1); json.dump(KBB,open("kb_heldout.json","w"),indent=1)
with open("train.jsonl","w") as f:
    for t in train: f.write(json.dumps({"cat":t["cat"],"messages":episode_messages(t,KA)})+"\n")
# test_b tasks need 'steps' removed
tb=[{k:v for k,v in t.items() if k!="steps"} for t in test_b]
json.dump(tb,open("heldout_tasks.json","w"),indent=1)
from collections import Counter; print(len(train),Counter(t["cat"] for t in train),len(tb))
