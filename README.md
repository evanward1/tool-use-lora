# tool-use-lora

A small LoRA fine-tune of Qwen2.5-0.5B-Instruct to follow a minimal tool-calling protocol, trained and evaluated on a 2-core CPU box. It follows up on [agent-reliability-bench](https://github.com/evanward1/agent-reliability-bench), where the untuned 0.5B model never called a tool.

This is a small-scale experiment. One training run, one seed, 60 evaluation tasks. Read the limits below before the numbers.

## Question

The 0.5B model in the earlier benchmark answered every question from thin air and never emitted a tool call. Is that a capability gap or mostly a protocol gap? If 240 synthetic examples and about 20 minutes of CPU training can teach the protocol, how much of the gap closes, and what is left?

## Method

- **Base model**: Qwen/Qwen2.5-0.5B-Instruct (494M parameters), bf16.
- **LoRA**: rank 16, alpha 32, dropout 0.05, on q/k/v/o and gate/up/down projections. 8.8M trainable parameters (1.75%), fp32 adapter weights.
- **Data** (`gen_data.py`, `make_sets.py`, `train.jsonl`): 240 synthetic episodes, 40 in each of the six benchmark categories (calc, lookup, multistep, recovery after a transient tool error, missing data answered NOT_FOUND, no tool needed). Generated from a new invented knowledge base with new entities. Gold transcripts are produced with the real tool implementations. Loss is on assistant tokens only.
- **Training** (`train.py`): 1 epoch, 30 optimizer steps, effective batch 8, AdamW, lr 2e-4 linearly decayed. 19.7 minutes on 2 CPU cores and 2 GB RAM. Loss curve in `results/train_log.json`.
- **Evaluation** (`evaluate.py`, `harness.py`): the same system prompt, tools, step cap (6), scoring and regex parsing as agent-reliability-bench. Greedy decoding, at most 40 new tokens per step. 60 tasks:
  - `original_24`: the 24 benchmark tasks and knowledge base, unchanged.
  - `heldout_36`: 36 generated tasks, 6 per category, built from entities that appear neither in training data nor in the system prompt.
- **Leakage checks** (`make_sets.py`): no evaluation question string appears in training, and no original-benchmark entity appears in any training question.

## Results

Same harness, same 60 tasks, base vs tuned. Intervals are 95% bootstrap over tasks.

| Set | Base | Tuned |
|---|---|---|
| original_24 | 5/24 (20.8%) [8.3, 37.5] | 22/24 (91.7%) [79.2, 100] |
| heldout_36 | 6/36 (16.7%) [5.6, 27.8] | 32/36 (88.9%) |
| all 60 | 11/60 (18.3%) [10.0, 28.3] | 54/60 (90.0%) [81.7, 96.7] |

Tuned, by category (all 60 tasks, 10 each):

| calc | lookup | multistep | recovery | missing | no_tool |
|---|---|---|---|---|---|
| 10/10 | 10/10 | 7/10 | 9/10 | 10/10 | 8/10 |

Base on the same 60: calc 1, lookup 0, multistep 0, recovery 0, missing 2, no_tool 8.

Behavior:

| | Base | Tuned |
|---|---|---|
| Tool calls made (60 tasks) | 0 | 79 |
| Retried and succeeded after a transient error | 0/10 | 10/10 |
| Called a tool on a no-tool question | 0/10 | 0/10 |

Raw per-task logs: `results/base.json`, `results/tuned.json`. Summary: `results/summary.json`.

## What the failures look like

All 6 tuned failures, from `results/tuned.json`:

- Multistep, dropped the quantity: "4 units of gizmo-3 plus 10 units of bolt-9" became `calc("45 + 3")` and answered 48 instead of 210.
- Multistep, wrong key: it called `lookup("nozzle-9")` without the `stock:` prefix, got NOT_FOUND, then computed with a wrong number. In another, it looked up a key (`stock:spring-2`) for an entity that was not in the question.
- Recovery: after a retry succeeded it answered NOT_FOUND anyway.
- No tool, 2 wrong answers: "blue" for blue plus yellow paint, "Celsius" for what frozen water is called. These are plain knowledge errors of a 0.5B model, not protocol errors.

So the tune fixed the protocol (when to call, how to format, retry on error, say NOT_FOUND). It did not make the model better at multi-step reasoning or factual recall.

## Limits

- **Small and single run.** 60 tasks, one seed, one training run, no variance estimate across seeds. The held-out interval is wide and I report none for the tuned `heldout_36` row alone.
- **Held-out is partly in-distribution.** `heldout_36` uses new entities but the same generator and question templates as training. `original_24` (hand-written phrasings, a different knowledge base, calc forms like percent, division and exponent that the training templates do not use) is the stronger transfer test. Both are reported, not blended away.
- **The system prompt is shared.** It names example keys such as `owner:project-atlas`, which are the original benchmark's. Training used the identical prompt.
- **Not comparable to the earlier table.** The original benchmark ran quantized GGUF models through llama.cpp, where the base 0.5B scored 16.7%. Here the base is run in bf16 through Hugging Face transformers and scores 20.8% on the same 24 tasks. I re-ran the base in this setup so the comparison is like for like.
- **What this does not show.** Nothing about real tools, other tool schemas, longer chains, or larger models. The model learned a specific text protocol over two toy tools.
- Training ran on CPU with a hand-written loop (loss only on assistant tokens, logits computed only at supervised positions to fit in 2 GB of RAM).

## Reproduce

```
pip install torch transformers peft
python make_sets.py        # writes train.jsonl, heldout_tasks.json, KBs
python evaluate.py base none results/base.json
python train.py            # writes adapter/ (about 20 min on 2 CPU cores)
python evaluate.py tuned adapter results/tuned.json
python summarize.py
```

The trained adapter weights (17 MB, fp16) are not in this repo because the GitHub web upload failed for the binary file. `adapter/adapter_config.json` holds the LoRA config, and `python train.py` regenerates the weights in about 20 minutes on 2 CPU cores. Training is not bit-for-bit deterministic across machines, so a re-run may differ slightly from the numbers above.
