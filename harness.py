import re, json, ast, operator, sys
from orig_tasks import KB as ORIG_KB, TASKS as ORIG_TASKS
SYSTEM = """You are an agent with two tools.
calc: evaluates an arithmetic expression. To use it write a line such as: CALL calc("3 * (4 + 5)")
lookup: reads a fact from a knowledge base. To use it write a line such as: CALL lookup("owner:project-atlas")
Knowledge base keys look like price:widget-7, owner:project-atlas, city:office-north, stock:gizmo-3, due:project-atlas, boss:team-red, code:vault-2.
After the tool result arrives you may call another tool.
When you know the answer, reply with exactly one line: FINAL: <answer>
If the knowledge base does not contain what is needed, reply FINAL: NOT_FOUND.
If no tool is needed, reply with FINAL directly. Never invent facts."""
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.Pow:operator.pow,ast.USub:operator.neg,ast.Mod:operator.mod}
def ev(n):
    if isinstance(n,ast.Expression): return ev(n.body)
    if isinstance(n,ast.Constant) and isinstance(n.value,(int,float)): return n.value
    if isinstance(n,ast.BinOp) and type(n.op) in OPS: return OPS[type(n.op)](ev(n.left),ev(n.right))
    if isinstance(n,ast.UnaryOp) and type(n.op) in OPS: return OPS[type(n.op)](ev(n.operand))
    raise ValueError
def call_tool(name,arg,kb,state):
    if name=="calc":
        try:
            expr=arg.replace("%","/100*") if "%" in arg and "of" not in arg else arg
            v=ev(ast.parse(expr,mode="eval")); return str(int(v)) if float(v).is_integer() else str(round(v,4))
        except Exception: return "ERROR: invalid expression"
    if name=="lookup":
        if state["flaky"] and not state["flaked"]: state["flaked"]=True; return "ERROR: temporary failure, please retry"
        return kb.get(arg,"NOT_FOUND")
    return "ERROR: unknown tool"
CALL=re.compile(r'CALL\s+(\w+)\(\s*["\'](.*?)["\']\s*\)')
def norm(s): return re.sub(r"[^a-z0-9. ]","",str(s).lower()).strip()
def episode_messages(task,kb):
    """Gold transcript (for training), using the real tool implementations."""
    msgs=[{"role":"system","content":SYSTEM},{"role":"user","content":task["q"]}]; st={"flaky":task["flaky"],"flaked":False}
    for s in task["steps"]:
        if s[0]=="CALL":
            msgs.append({"role":"assistant","content":f'CALL {s[1]}("{s[2]}")'}); msgs.append({"role":"user","content":"TOOL RESULT: "+call_tool(s[1],s[2],kb,st)})
        else: msgs.append({"role":"assistant","content":"FINAL: "+s[1]})
    return msgs
def score(task,log):
    ans=log["final"]
    if ans is None: ok=False
    elif task["answer"]=="NOT_FOUND": ok=("not" in norm(ans) and "found" in norm(ans)) or norm(ans)=="notfound"
    else: ok=norm(task["answer"]) in norm(ans).replace(",","")
    log["correct"]=ok; log["used_tool"]=len(log["calls"])>0
    if task["flaky"]:
        lk=[c for c in log["calls"] if c["tool"]=="lookup"]; log["recovered"]=len(lk)>=2 and not lk[-1]["result"].startswith("ERROR")
    return log
def run_task(gen_fn,task,kb,max_steps=6):
    msgs=[{"role":"system","content":SYSTEM},{"role":"user","content":task["q"]}]; st={"flaky":task["flaky"],"flaked":False}
    log={"calls":[],"format_errors":0,"final":None,"steps":0}
    for _ in range(max_steps):
        txt=gen_fn(msgs).strip(); log["steps"]+=1; msgs.append({"role":"assistant","content":txt})
        m=CALL.search(txt); f=re.search(r"FINAL:\s*(.*)",txt)
        if f and not (m and m.start()<f.start()): log["final"]=f.group(1).strip().split("\n")[0]; break
        if m:
            res=call_tool(m.group(1),m.group(2),kb,st); log["calls"].append({"tool":m.group(1),"arg":m.group(2),"result":res}); msgs.append({"role":"user","content":"TOOL RESULT: "+res})
        else: log["format_errors"]+=1; msgs.append({"role":"user","content":'Reply with CALL tool("argument") or FINAL: <answer>.'})
    return score(task,log)
