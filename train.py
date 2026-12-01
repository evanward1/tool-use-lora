import json, time, random, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
BASE="Qwen/Qwen2.5-0.5B-Instruct"; torch.set_num_threads(2); torch.manual_seed(0); random.seed(0)
tok=AutoTokenizer.from_pretrained(BASE); model=AutoModelForCausalLM.from_pretrained(BASE,torch_dtype=torch.bfloat16)
cfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],task_type="CAUSAL_LM")
model=get_peft_model(model,cfg)
for n,p in model.named_parameters():
    if p.requires_grad: p.data=p.data.float()
model.print_trainable_parameters(); model.gradient_checkpointing_enable(); model.enable_input_require_grads()
def encode(msgs):
    ids=[];labels=[]
    for i,m in enumerate(msgs):
        if m["role"]!="assistant": continue
        pre=tok.apply_chat_template(msgs[:i],add_generation_prompt=True,tokenize=False)
        full=tok.apply_chat_template(msgs[:i+1],tokenize=False)
        # assistant turn tokens = full[len(pre):]; drop trailing newline after <|im_end|>
        seg=full[len(pre):].rstrip("\n")
        ids.append((len(pre),seg))
    text=tok.apply_chat_template(msgs,tokenize=False).rstrip("\n")
    enc=tok(text,return_offsets_mapping=True); lab=[-100]*len(enc["input_ids"])
    for start,seg in ids:
        s=start; e=start+len(seg)
        for j,(a,b) in enumerate(enc["offset_mapping"]):
            if a>=s and b<=e and b>a: lab[j]=enc["input_ids"][j]
    return enc["input_ids"],lab
data=[json.loads(l) for l in open("train.jsonl")]
# note: prefix lengths are measured on re-rendered text; assert it matches by checking supervised token count
random.shuffle(data); EPOCHS=1; ACC=8; LR=2e-4
opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=LR,weight_decay=0.0)
total=EPOCHS*len(data)//ACC; step=0; t0=time.time(); log=[]
model.train(); run=0
for ep in range(EPOCHS):
    for k,ex in enumerate(data):
        ids,lab=encode(ex["messages"])
        inner=model.base_model.model
        h=inner.model(input_ids=torch.tensor([ids])).last_hidden_state[0]
        pos=[j for j in range(1,len(lab)) if lab[j]!=-100]
        logits=inner.lm_head(h[[j-1 for j in pos]]).float()
        loss=torch.nn.functional.cross_entropy(logits,torch.tensor([lab[j] for j in pos]))
        (loss/ACC).backward(); run+=loss.item()
        if (k+1)%ACC==0:
            for g in opt.param_groups: g["lr"]=LR*(1-step/total)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); opt.zero_grad(); step+=1
            log.append({"step":step,"loss":run/ACC,"elapsed_s":round(time.time()-t0)}); print(log[-1],flush=True); run=0
            json.dump(log,open("results/train_log.json","w"))
model.save_pretrained("adapter")
print("done",round(time.time()-t0))
