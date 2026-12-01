import sys, json, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from harness import run_task, ORIG_KB, ORIG_TASKS
BASE="Qwen/Qwen2.5-0.5B-Instruct"
label, adapter, out = sys.argv[1], sys.argv[2], sys.argv[3]
torch.set_num_threads(2)
tok=AutoTokenizer.from_pretrained(BASE); model=AutoModelForCausalLM.from_pretrained(BASE,torch_dtype=torch.bfloat16)
if adapter!="none":
    from peft import PeftModel; model=PeftModel.from_pretrained(model,adapter); model=model.merge_and_unload()
model.eval()
def gen(msgs):
    ids=tok.apply_chat_template(msgs,add_generation_prompt=True,return_tensors="pt",return_dict=True)
    with torch.no_grad(): o=model.generate(**ids,max_new_tokens=40,do_sample=False)
    return tok.decode(o[0,ids["input_ids"].shape[1]:],skip_special_tokens=True)
KB_B=json.load(open("kb_heldout.json")); TB=json.load(open("heldout_tasks.json"))
sets=[("original_24",ORIG_TASKS,ORIG_KB),("heldout_36",TB,KB_B)]
rows=[]; t0=time.time()
for name,tasks,kb in sets:
    for i,t in enumerate(tasks):
        r=run_task(gen,t,kb); rows.append({"set":name,"i":i,**{k:t[k] for k in ("cat","q","answer","flaky")},**r})
        json.dump({"label":label,"rows":rows},open(out,"w"),indent=1); print(name,i,t["cat"],r["correct"],round(time.time()-t0),flush=True)
