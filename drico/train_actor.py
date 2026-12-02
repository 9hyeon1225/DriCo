"""
train_actor_qdpo.py — Bellman-consistent Q-guided DPO for the Actor LLM.

═══════════════════════════════════════════════════════════════
ARCHITECTURE: Multi-LoRA-adapter Q-guided DPO with Double-Q
              + 3-Phase Curriculum (SFT → Q-pretrain → Q+DPO)
═══════════════════════════════════════════════════════════════

Adapters (all share the same base LLM; only the LoRA weights differ):
  "actor"     — π_θ. Trainable in SFT / DPO phases. lr_actor.
  "q"         — Q LoRA. Trainable in Q-pretrain / DPO phases. lr_q.
  "q_target"  — Q target LoRA. EMA copy of "q". No grad.
  "ref"       — π_ref. Frozen. Copied from "actor" at the end of SFT.

Heads:
  qhead         — MLP head on top of the "q" adapter's hidden state.
                  Trainable in Q phase.
  qhead_target  — EMA copy of qhead. No grad.

═══════════════════════════════════════════════════════════════
3-PHASE CURRICULUM
═══════════════════════════════════════════════════════════════

Phase 1: SFT WARMUP   (steps 1 .. sft_warmup_steps)
    - Trainable: actor LoRA
    - Loss:      L = L_SFT
    - Goal:      stabilize the base policy

  ───── transition ─────
  copy actor → ref         (frozen reference)
  copy q     → q_target    (initial sync; both still randomly init'd)

Phase 2: Q PRE-TRAIN  (steps sft_warmup_steps+1 ..
                              sft_warmup_steps + q_pretrain_steps)
    - Trainable: q LoRA + qhead
    - Frozen:    actor (still used to sample candidates for Bellman targets)
    - Loss:      L = L_Q   (Bellman MSE)
    - Goal:      get Q well-fit to the SFT actor before we start moving
                 the actor.

  ───── transition ─────
  q_target is already tracking q via soft updates. No extra action needed.

Phase 3: Q + DPO      (everything after that)
    - Trainable: actor LoRA + q LoRA + qhead
    - Loss:      L_actor = L_DPO + β_SFT · L_SFT  (actor optimizer)
                 L_q     = L_Q                     (q optimizer)

Per-step updates in Phase 3 (DPO mode):

  ── Q LEARNING (Bellman + Double-Q + max-Q) ─────────────
    1. {a'_1, ..., a'_K} ~ π_θ(·|s')           (actor adapter, K=k_next)
    2. argmax via "q":     k* = argmax_k Q_φ (s', a'_k)
       value via "q_target": V(s') = Q_φ' (s', a'_{k*})
    3. y = r + γ(1-d)·V(s')
    4. L_Q = MSE(Q_φ(s, a_data), y.detach())

  ── DPO (Q-ranked pairs) ─────────────────────────────────
    1. candidates = {a_data} ∪ {a_1, ..., a_K} ~ π_θ(·|s)
    2. score each via "q":    q_i = Q_φ(s, a_i)
    3. a_w = argmax q,  a_l = argmin q
    4. L_DPO = -log σ(β · [log π_θ(a_w|s)/π_ref(a_w|s)
                          - log π_θ(a_l|s)/π_ref(a_l|s)])

  ── SFT ANCHOR ───────────────────────────────────────────
    L_SFT = -log π_θ(a_data|s)

  ── SOFT UPDATE (Phase 2 & 3) ─────────────────────────────
    LoRA "q_target" ← τ · "q" + (1-τ) · "q_target"
    qhead_target    ← τ · qhead + (1-τ) · qhead_target

═══════════════════════════════════════════════════════════════
"""
import re
import os, json, random, argparse
from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, PeftModel

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

import transformers
transformers.logging.set_verbosity_error()
import warnings
warnings.filterwarnings("ignore", message=".*right-padding.*")
warnings.filterwarnings("ignore", message=".*torch_dtype.*")

IGNORE_INDEX = -100

# Adapter names
ADAPTER_ACTOR    = "actor"
ADAPTER_Q        = "q"
ADAPTER_Q_TARGET = "q_target"
ADAPTER_REF      = "ref"

# Phase enum
PHASE_SFT        = "sft"
PHASE_Q_PRETRAIN = "q_pretrain"
PHASE_DPO        = "dpo"


# ──────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────

@dataclass
class Sample:
    prompt: str
    response: str
    reward: float
    done: bool
    has_next: bool
    next_prompt: str = ""
    subgoal: str = ""
    agent: str = ""
    timestep: int = -1


def build_actor_prompt(state, subgoal):
    return (
        f"You are action executor in Overcooked.\n"
        "Given the subgoal and current state, output exactly ONE executable action together with two flags. "
        "Output ONLY the two lines below, in this exact format. No explanation, no extra lines.\n"
        "\n"
        "Valid action functions: pickup(item, utensil), place_obj_on_counter(), "
        "put_obj_in_utensil(utensil), cook(utensil), bake(utensil), cut(utensil), "
        "stir(utensil), fill_dish_with_food(utensil), deliver_soup(), wait(1)\n"
        "\n"
        "=== FLAG DEFINITIONS ===\n"
        "- done: set to true if ANY of the following holds:\n"
        "    (1) The action you are about to execute will change the state such that "
        "the subgoal's success condition becomes satisfied.\n"
        "    (2) For 'Wait for ~' subgoals: the CURRENT STATE already shows the awaited "
        "condition is satisfied (e.g., the item is already on the counter, the utensil "
        "has finished processing, etc.).\n"
        "    (3) The subgoal has been stuck without progress for too long and should be abandoned.\n"
        "  Otherwise, set done to false.\n"
        "\n"
        "=== SUBGOAL ===\n"
        f"{subgoal}\n"
        "\n"
        "=== CURRENT STATE ===\n"
        f"{state}\n"
        "\n"
        "=== OUTPUT FORMAT (exactly 2 lines, lowercase booleans) ===\n"
        "action: <one valid action>\n"
        "done: <true|false>\n"
    )



def actions_to_response(actions):
    if actions is None:
        return "wait(1)"
    if isinstance(actions, str):
        return actions if actions.strip() else "wait(1)"
    if isinstance(actions, list):
        return "\n".join(str(a) for a in actions) if actions else "wait(1)"
    return str(actions) if actions else "wait(1)"


def load_actor_dataset(data_dir, only_actor="all"):
    # Pick up any *actor_clean*.json file under data_dir.
    files = [os.path.join(r, n) for r, _, fs in os.walk(data_dir)
             for n in fs if "actor_clean" in n and n.endswith(".json")]
    if not files:
        raise FileNotFoundError(f"No actor_clean.json under: {data_dir}")

    samples = []
    stats = defaultdict(int)

    for path in sorted(files):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            continue
        for row in data:
            agent = str(row.get("agent", "")).strip()
            if only_actor != "all" and agent.lower() != only_actor.lower():
                continue
            st_text = str(row.get("state", ""))
            sg = str(row.get("subgoal", ""))
            if not st_text or not sg:
                stats["skip"] += 1
                continue

            action_list = row.get("action", [])
            response = actions_to_response(action_list)
            prompt = build_actor_prompt(st_text, sg)

            reward = float(row.get("reward", -1.0))
            done = bool(row.get("true_done", False))
            next_state = str(row.get("next_state", ""))
            next_sg = str(row.get("next_subgoal", "")) or sg
            has_next = bool(next_state.strip()) and not done

            next_prompt = ""
            if has_next:
                next_prompt = build_actor_prompt(next_state,next_sg)

            samples.append(Sample(
                prompt=prompt, response=response, reward=reward, done=done,
                has_next=has_next, next_prompt=next_prompt,
                subgoal=sg, agent=agent, timestep=int(row.get("timestep", -1)),
            ))
            stats["loaded"] += 1

    stats["total"] = len(samples)
    stats["has_next"] = sum(1 for s in samples if s.has_next)
    stats["done"] = sum(1 for s in samples if s.done)

    print(f"\n[load] files={len(files)}")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")
    return samples, dict(stats)


class SysDataset(Dataset):
    def __init__(self, samples): self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, i): return self.samples[i]


# ──────────────────────────────────────────────
# Replay-style sampler
# ──────────────────────────────────────────────

class ReplaySampler:
    def __init__(self, samples, batch_size, seed=42):
        self.samples = samples
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        self.n = len(samples)

    def sample_batch(self):
        if self.batch_size <= self.n:
            indices = self.rng.sample(range(self.n), self.batch_size)
        else:
            indices = [self.rng.randrange(self.n) for _ in range(self.batch_size)]
        return [self.samples[i] for i in indices]


class Collator:
    def __init__(self, tok, max_len=2048, use_chat_template=True):
        self.tok = tok
        self.max_len = max_len
        self.use_chat_template = (
            use_chat_template and
            getattr(tok, "chat_template", None) is not None
        )
        if self.use_chat_template:
            print("[Collator] using model chat template")
        else:
            print("[Collator] no chat template — using raw text format")

    def _format_prompt_only(self, prompt):
        if self.use_chat_template:
            return self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            return prompt + ("" if prompt.endswith("\n") else "\n")

    def _format_full(self, prompt, response):
        if self.use_chat_template:
            return self.tok.apply_chat_template(
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                ],
                tokenize=False,
                add_generation_prompt=False,
            )
        else:
            pt = prompt + ("" if prompt.endswith("\n") else "\n")
            return pt + response + self.tok.eos_token

    def _tokenize_pair(self, prompt, response):
        pt = self._format_prompt_only(prompt)
        full = self._format_full(prompt, response)
        fe = self.tok(full, truncation=True, max_length=self.max_len,
                      add_special_tokens=False)
        pe = self.tok(pt, truncation=True, max_length=self.max_len,
                      add_special_tokens=False)
        ids = fe["input_ids"]
        plen = min(len(pe["input_ids"]), len(ids))
        lb = ids.copy()
        lb[:plen] = [IGNORE_INDEX] * plen
        return (torch.tensor(ids, dtype=torch.long),
                torch.tensor(lb, dtype=torch.long),
                torch.tensor(fe["attention_mask"], dtype=torch.long),
                plen)

    def _tokenize_prompt(self, prompt):
        pt = self._format_prompt_only(prompt)
        e = self.tok(pt, truncation=True, max_length=self.max_len,
                     add_special_tokens=False)
        return (torch.tensor(e["input_ids"], dtype=torch.long),
                torch.tensor(e["attention_mask"], dtype=torch.long))

    def __call__(self, batch):
        iids, labs, atts, plens = [], [], [], []
        p_iids, p_atts = [], []
        np_iids, np_atts = [], []
        rews, dones, hnx = [], [], []

        for s in batch:
            ids, lb, am, pl = self._tokenize_pair(s.prompt, s.response)
            iids.append(ids); labs.append(lb); atts.append(am); plens.append(pl)

            p_ids, p_am = self._tokenize_prompt(s.prompt)
            p_iids.append(p_ids); p_atts.append(p_am)

            if s.has_next:
                np_ids, np_am = self._tokenize_prompt(s.next_prompt)
            else:
                np_ids = torch.zeros(1, dtype=torch.long)
                np_am = torch.zeros(1, dtype=torch.long)
            np_iids.append(np_ids); np_atts.append(np_am)

            rews.append(s.reward)
            dones.append(float(s.done))
            hnx.append(s.has_next)

        pad = self.tok.pad_token_id

        def pad_left(tensor_list, pad_value):
            max_len = max(t.size(0) for t in tensor_list)
            padded = []
            for t in tensor_list:
                pad_len = max_len - t.size(0)
                if pad_len > 0:
                    pad_tensor = torch.full((pad_len,), pad_value, dtype=t.dtype)
                    padded.append(torch.cat([pad_tensor, t], dim=0))
                else:
                    padded.append(t)
            return torch.stack(padded, dim=0)

        return {
            "input_ids": nn.utils.rnn.pad_sequence(iids, True, pad),
            "labels": nn.utils.rnn.pad_sequence(labs, True, IGNORE_INDEX),
            "attention_mask": nn.utils.rnn.pad_sequence(atts, True, 0),
            "prompt_lengths": torch.tensor(plens, dtype=torch.long),
            "prompt_input_ids": pad_left(p_iids, pad),
            "prompt_attention_mask": pad_left(p_atts, 0),
            "next_prompt_input_ids": pad_left(np_iids, pad),
            "next_prompt_attention_mask": pad_left(np_atts, 0),
            "rewards": torch.tensor(rews, dtype=torch.float32),
            "dones": torch.tensor(dones, dtype=torch.float32),
            "has_next": torch.tensor(hnx, dtype=torch.bool),
        }


# ──────────────────────────────────────────────
# Q Head — LayerNorm + GELU
# ──────────────────────────────────────────────
class QHead(nn.Module):
    def __init__(self, d, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or d // 4
        self.linear1 = nn.Linear(d, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.linear2 = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.linear2.weight, std=0.01)
        nn.init.zeros_(self.linear2.bias)

    def forward(self, hidden, attention_mask):
        T = attention_mask.size(1)
        idx_arange = torch.arange(T, device=hidden.device).unsqueeze(0)
        masked_idx = torch.where(
            attention_mask.bool(),
            idx_arange.expand_as(attention_mask),
            torch.full_like(attention_mask, -1, dtype=torch.long),
        )
        last_idx = masked_idx.max(dim=1).values

        batch_idx = torch.arange(hidden.size(0), device=hidden.device)
        last_h = hidden[batch_idx, last_idx].float()

        x = self.linear1(last_h)
        x = self.norm(x)
        x = self.act(x)
        x = self.linear2(x)
        return x.squeeze(-1)


# ──────────────────────────────────────────────
# Action format validator
# ──────────────────────────────────────────────
VALID_VERBS = {
    "pickup", "place_obj_on_counter", "put_obj_in_utensil",
    "cook", "bake", "cut", "stir", "blend", "chop",
    "fill_dish_with_food", "deliver_soup", "wait",
}

DONE_PATTERN = re.compile(r"^done:\s*(true|false)\s*$", re.IGNORECASE)
ACTION_PATTERN = re.compile(r"^action:\s*(.+)$", re.IGNORECASE)


def is_valid_action_format(text: str) -> bool:
    if not text or not text.strip():
        return False
    norm = text.replace(" | ", "\n").replace(" |", "\n").strip()
    lines = [ln.strip() for ln in norm.split("\n") if ln.strip()]

    if len(lines) != 2:
        return False

    action_match = ACTION_PATTERN.match(lines[0])
    if not action_match:
        return False
    action_part = action_match.group(1).strip()

    if not DONE_PATTERN.match(lines[1]):
        return False

    if "(" not in action_part or ")" not in action_part:
        return False
    if action_part.count("(") != action_part.count(")"):
        return False

    verb = action_part.split("(")[0].strip()
    if verb not in VALID_VERBS:
        return False

    try:
        inside = action_part[action_part.index("(") + 1:action_part.rindex(")")]
    except Exception:
        return False

    if action_part[action_part.rindex(")") + 1:].strip():
        return False

    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                  "0123456789_,. ")
    if not all(c in allowed for c in inside):
        return False

    return True


# ──────────────────────────────────────────────
# Multi-adapter helpers
# ──────────────────────────────────────────────

def get_adapter_param_names(model, adapter_name):
    out = []
    for n, p in model.named_parameters():
        if f".{adapter_name}." in n or n.endswith(f".{adapter_name}.weight"):
            out.append(n)
    return out


def get_adapter_params(model, adapter_name):
    names = set(get_adapter_param_names(model, adapter_name))
    return [p for n, p in model.named_parameters() if n in names]


def copy_lora_adapter(model, src_name, tgt_name):
    src_names = get_adapter_param_names(model, src_name)
    name_map = {n: n.replace(f".{src_name}.", f".{tgt_name}.") for n in src_names}
    src_dict = dict(model.named_parameters())
    with torch.no_grad():
        for src_n, tgt_n in name_map.items():
            if tgt_n in src_dict:
                src_dict[tgt_n].data.copy_(src_dict[src_n].data)


def soft_update_lora_adapter(model, src_name, tgt_name, tau):
    src_names = get_adapter_param_names(model, src_name)
    name_map = {n: n.replace(f".{src_name}.", f".{tgt_name}.") for n in src_names}
    pdict = dict(model.named_parameters())
    with torch.no_grad():
        for src_n, tgt_n in name_map.items():
            if tgt_n in pdict:
                pdict[tgt_n].data.mul_(1.0 - tau).add_(pdict[src_n].data, alpha=tau)


def soft_update_module(target_module, source_module, tau):
    with torch.no_grad():
        for tp, sp in zip(target_module.parameters(), source_module.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


def freeze_adapter(model, adapter_name):
    names = set(get_adapter_param_names(model, adapter_name))
    for n, p in model.named_parameters():
        if n in names:
            p.requires_grad = False


def unfreeze_adapter(model, adapter_name):
    names = set(get_adapter_param_names(model, adapter_name))
    for n, p in model.named_parameters():
        if n in names:
            p.requires_grad = True


# ──────────────────────────────────────────────
# Forward helpers (adapter-aware)
# ──────────────────────────────────────────────

def compute_logprob(model, iids, labs, attn, need_hidden=False):
    out = model(input_ids=iids, attention_mask=attn,
                output_hidden_states=need_hidden)
    logits = out.logits
    hid = out.hidden_states[-1] if need_hidden else None
    del out

    sl = logits[:, :-1, :].contiguous()
    slab = labs[:, 1:].contiguous()
    V = sl.size(-1)

    nll_per_tok = F.cross_entropy(
        sl.view(-1, V),
        slab.view(-1),
        ignore_index=IGNORE_INDEX,
        reduction="none",
    ).view(slab.shape)

    seq_logprob = -nll_per_tok.sum(-1)
    del sl, logits, nll_per_tok
    return seq_logprob, hid


def compute_hidden(model, iids, attn):
    out = model(input_ids=iids, attention_mask=attn, output_hidden_states=True)
    hid = out.hidden_states[-1]
    del out
    return hid


def generate_actions_with_adapter(model, tok, prompt_ids, prompt_attn,
                                   adapter_name, max_new_tokens=64,
                                   temperature=0.7, top_k=50, top_p=0.95,
                                   num_return=1):
    prev_adapter = model.active_adapter
    model.set_adapter(adapter_name)
    model.eval()
    prev_use_cache = model.config.use_cache
    model.config.use_cache = True
    try:
        with torch.no_grad():
            gen_out = model.generate(
                input_ids=prompt_ids,
                attention_mask=prompt_attn,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                num_return_sequences=num_return,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                return_dict_in_generate=True,
                use_cache=True,
            )
    finally:
        model.config.use_cache = prev_use_cache
        model.train()
        model.set_adapter(prev_adapter)

    full_ids = gen_out.sequences
    prompt_len = prompt_ids.size(1)
    full_attn = (full_ids != tok.pad_token_id).long()
    if num_return > 1:
        repeated_attn = prompt_attn.repeat_interleave(num_return, dim=0)
        full_attn[:, :prompt_len] = repeated_attn
    else:
        full_attn[:, :prompt_len] = prompt_attn

    labels = full_ids.clone()
    labels[:, :prompt_len] = IGNORE_INDEX
    labels[full_ids == tok.pad_token_id] = IGNORE_INDEX
    return full_ids, full_attn, labels


# ──────────────────────────────────────────────
# Pretty stdout visualizer
# ──────────────────────────────────────────────

class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GREEN = "\033[32m"
    RED = "\033[31m"
    YELLOW = "\033[33m"
    CYAN = "\033[36m"
    MAGENTA = "\033[35m"
    GRAY = "\033[90m"
    BG_GREEN = "\033[42m"
    BG_RED = "\033[41m"


def _trunc(s, n=110):
    s = s.replace("\n", " ↵ ").replace("\t", " ")
    return s if len(s) <= n else s[:n - 1] + "…"


def _q_bar(q, q_min=-5.0, q_max=5.0, width=20):
    q_clamped = max(q_min, min(q_max, q))
    norm = (q_clamped - q_min) / max(1e-6, (q_max - q_min))
    filled = int(round(norm * width))
    zero_pos = int(round(((-q_min) / (q_max - q_min)) * width))
    bar_chars = []
    for i in range(width):
        if i == zero_pos:
            bar_chars.append("│")
        elif i < filled:
            bar_chars.append("█")
        else:
            bar_chars.append("·")
    return "".join(bar_chars)


def print_rejection_sampling(rejection_log, global_step, use_color=True):
    if not rejection_log:
        return
    if use_color:
        col = C
    else:
        class _NoColor:
            def __getattr__(self, name): return ""
        col = _NoColor()

    for i, entry in enumerate(rejection_log):
        d = entry["data"]
        cands = entry["candidates"]
        chosen_slot = entry["chosen_slot"]
        rejected_slot = entry["rejected_slot"]
        K = len(cands)

        print(f"  {col.BOLD}┌─ [b{i}] candidates (K={K}+data){col.RESET}")
        all_rows = [("DATA  ", d, K)]
        for k, c in enumerate(cands):
            all_rows.append((f"cand{k} ", c, k))

        q_values = [d["q"]] + [c["q"] for c in cands]
        q_lo = min(min(q_values) - 0.5, -1.0)
        q_hi = max(max(q_values) + 0.5, 1.0)

        for label, e, slot in all_rows:
            text = _trunc(e["text"], 80)
            q = e["q"]
            valid = e["valid"]
            v_mark = f"{col.GREEN}✓{col.RESET}" if valid else f"{col.RED}✗{col.RESET}"
            bar = _q_bar(q, q_lo, q_hi, width=18)
            if q > 0: q_col = col.GREEN
            elif q < 0: q_col = col.RED
            else: q_col = col.GRAY
            q_str = f"{q_col}Q={q:+.2f}{col.RESET}"
            tail = ""
            if slot == chosen_slot:
                tail = f"  {col.BG_GREEN}{col.BOLD} CHOSEN {col.RESET}"
            elif slot == rejected_slot:
                tail = f"  {col.BG_RED}{col.BOLD} REJECTED {col.RESET}"
            label_col = col.CYAN if label.startswith("DATA") else col.GRAY
            print(f"  {col.BOLD}│{col.RESET} {label_col}{label}{col.RESET} "
                  f"{v_mark} {q_str}  {col.DIM}{bar}{col.RESET}  "
                  f"{text}{tail}")

        if chosen_slot == rejected_slot and chosen_slot >= 0:
            print(f"  {col.BOLD}│{col.RESET} {col.YELLOW}⚠ chosen==rejected, DPO pair skipped{col.RESET}")
        if chosen_slot < 0:
            print(f"  {col.BOLD}│{col.RESET} {col.GRAY}(SFT/Q-pretrain — no DPO ranking){col.RESET}")
        print(f"  {col.BOLD}└─{col.RESET}")


# ──────────────────────────────────────────────
# Q forward via a specific adapter
# ──────────────────────────────────────────────
def q_forward(model, qhead_module, adapter_name, iids, attn, no_grad=False):
    prev_adapter = model.active_adapter
    model.set_adapter(adapter_name)
    try:
        if no_grad:
            with torch.no_grad():
                hid = compute_hidden(model, iids, attn)
                q = qhead_module(hid, attn).detach()
        else:
            hid = compute_hidden(model, iids, attn)
            q = qhead_module(hid, attn)
        del hid
    finally:
        model.set_adapter(prev_adapter)
    return q


# ──────────────────────────────────────────────
# Loss computation — phase-aware
# ──────────────────────────────────────────────

def compute_qdpo_loss(
    model, qhead, qhead_target,
    batch, tok, dev,
    phase=PHASE_DPO,                        # "sft" / "q_pretrain" / "dpo"
    gamma=0.99, beta_dpo=0.1, beta_q=1.0, beta_sft=1.0,
    num_candidates=3,
    actor_gen_max_new=64,
    next_gen_max_new=32,
    gen_temperature=0.7,
    decode_sample=False,
    beta_format_penalty=1.0,
    format_penalty_value=-4.0,
    k_next=5,
):
    iids = batch["input_ids"].to(dev)
    labs = batch["labels"].to(dev)
    attn = batch["attention_mask"].to(dev)
    p_iids = batch["prompt_input_ids"].to(dev)
    p_attn = batch["prompt_attention_mask"].to(dev)
    np_iids = batch["next_prompt_input_ids"].to(dev)
    np_attn = batch["next_prompt_attention_mask"].to(dev)
    rews = batch["rewards"].to(dev)
    dones = batch["dones"].to(dev)
    hnx = batch["has_next"].to(dev)
    B = iids.size(0)

    # ══════════════════════════════════════════════
    # PHASE 1: SFT-ONLY MODE (warmup)
    # ══════════════════════════════════════════════
    if phase == PHASE_SFT:
        model.set_adapter(ADAPTER_ACTOR)
        slp_data, _ = compute_logprob(model, iids, labs, attn, need_hidden=False)
        n_tok = (labs != IGNORE_INDEX).sum(-1).float().clamp(min=1)
        sft_loss = -(slp_data / n_tok).mean()
        total = sft_loss

        rejection_log = []
        if decode_sample:
            n_decode = min(B, 2)
            sub_pids = p_iids[:n_decode]
            sub_pattn = p_attn[:n_decode]
            model.set_adapter(ADAPTER_ACTOR)
            model.eval()
            prev_use_cache = model.config.use_cache
            model.config.use_cache = True
            try:
                with torch.no_grad():
                    gen_out = model.generate(
                        input_ids=sub_pids, attention_mask=sub_pattn,
                        max_new_tokens=actor_gen_max_new, do_sample=False,
                        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                        return_dict_in_generate=True,
                        use_cache=True)
            finally:
                model.config.use_cache = prev_use_cache
                model.train()
            sampled_ids = gen_out.sequences
            prompt_len = p_iids.size(1)
            for i in range(n_decode):
                gen_ids = sampled_ids[i, prompt_len:]
                gen_ids = gen_ids[gen_ids != tok.pad_token_id].tolist()
                s_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
                s_valid = is_valid_action_format(s_text)
                data_labels = labs[i]
                data_mask = (data_labels != IGNORE_INDEX) & (iids[i] != tok.pad_token_id)
                data_ids = iids[i][data_mask].tolist()
                d_text = tok.decode(data_ids, skip_special_tokens=True).strip()
                d_valid = is_valid_action_format(d_text)
                rejection_log.append({
                    "data": {"text": d_text, "q": 0.0, "valid": d_valid, "slot": 1},
                    "candidates": [
                        {"text": s_text, "q": 0.0, "valid": s_valid, "slot": 0}
                    ],
                    "chosen_slot": -1,
                    "rejected_slot": -1,
                })

        return total, {
            "dpo_loss": 0.0, "q_loss": 0.0, "q_loss_bellman": 0.0,
            "sft_loss": sft_loss.item(), "total_loss": total.item(),
            "mean_q": 0.0, "mean_q_chosen": 0.0, "mean_q_rejected": 0.0,
            "mean_q_next": 0.0, "mean_tgt": 0.0,
            "mean_rew": rews.mean().item(),
            "dpo_margin": 0.0, "dpo_accuracy": 0.0,
            "_rejection_log": rejection_log, "n": B,
        }

    # ══════════════════════════════════════════════
    # PHASE 2: Q-PRETRAIN MODE
    #   Only the Q LoRA + qhead is trained.
    #   The actor is frozen but still used to sample next-state actions
    #   (no grad through the actor).
    # ══════════════════════════════════════════════
    if phase == PHASE_Q_PRETRAIN:
        # ── Bellman target: V(s') via Double-Q ──
        q_next = torch.zeros(B, device=dev)
        hnx_cpu = hnx.cpu().numpy() if hnx.is_cuda else hnx.numpy()
        nxi = [i for i in range(B) if hnx_cpu[i]]

        if nxi:
            CHUNK = max(1, 32 // k_next)
            for ci in range(0, len(nxi), CHUNK):
                ce = min(ci + CHUNK, len(nxi))
                idx = nxi[ci:ce]
                n_idx = len(idx)
                sub_pids = np_iids[idx]
                sub_pattn = np_attn[idx]

                full_ids, full_attn, _ = generate_actions_with_adapter(
                    model, tok, sub_pids, sub_pattn,
                    adapter_name=ADAPTER_ACTOR,
                    max_new_tokens=next_gen_max_new,
                    temperature=gen_temperature,
                    num_return=k_next)

                q_curr = q_forward(model, qhead, ADAPTER_Q,
                                full_ids, full_attn, no_grad=True)
                q_curr_reshaped = q_curr.view(n_idx, k_next)
                best_idx = q_curr_reshaped.argmax(dim=-1)

                q_tgt = q_forward(model, qhead_target, ADAPTER_Q_TARGET,
                                full_ids, full_attn, no_grad=True)
                q_tgt_reshaped = q_tgt.view(n_idx, k_next)
                sub_q = q_tgt_reshaped.gather(1, best_idx.unsqueeze(-1)).squeeze(-1)

                for k, oi in enumerate(idx):
                    q_next[oi] = sub_q[k]
                del full_ids, full_attn, q_curr, q_tgt
                del q_curr_reshaped, q_tgt_reshaped, best_idx, sub_q

        has_next_f = hnx.float()
        bellman_target = rews + gamma * (1.0 - dones) * q_next * has_next_f

        # ── Q(s, a_data) — current "q" adapter, grad ON ──
        model.set_adapter(ADAPTER_Q)
        hid_data = compute_hidden(model, iids, attn)
        q_data = qhead(hid_data, attn)
        del hid_data

        q_loss_bellman = F.mse_loss(q_data, bellman_target.detach())
        q_loss = q_loss_bellman
        total = beta_q * q_loss

        # No DPO, no SFT in this phase. Metric-only reporting below.
        rejection_log = []
        if decode_sample:
            # Show data + 1 actor-greedy candidate scored by the current Q.
            n_decode = min(B, 2)
            sub_pids = p_iids[:n_decode]
            sub_pattn = p_attn[:n_decode]
            model.set_adapter(ADAPTER_ACTOR)
            model.eval()
            prev_use_cache = model.config.use_cache
            model.config.use_cache = True
            try:
                with torch.no_grad():
                    gen_out = model.generate(
                        input_ids=sub_pids, attention_mask=sub_pattn,
                        max_new_tokens=actor_gen_max_new, do_sample=False,
                        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                        return_dict_in_generate=True,
                        use_cache=True)
            finally:
                model.config.use_cache = prev_use_cache
                model.train()
            sampled_ids = gen_out.sequences
            sampled_attn = (sampled_ids != tok.pad_token_id).long()
            with torch.no_grad():
                q_samp = q_forward(model, qhead, ADAPTER_Q,
                                   sampled_ids, sampled_attn, no_grad=True)
            prompt_len = p_iids.size(1)
            for i in range(n_decode):
                gen_ids = sampled_ids[i, prompt_len:]
                gen_ids_cpu = gen_ids[gen_ids != tok.pad_token_id].tolist()
                s_text = tok.decode(gen_ids_cpu, skip_special_tokens=True).strip()
                s_valid = is_valid_action_format(s_text)
                data_labels = labs[i]
                data_mask = (data_labels != IGNORE_INDEX) & (iids[i] != tok.pad_token_id)
                data_ids_cpu = iids[i][data_mask].tolist()
                d_text = tok.decode(data_ids_cpu, skip_special_tokens=True).strip()
                d_valid = is_valid_action_format(d_text)
                rejection_log.append({
                    "data": {"text": d_text, "q": q_data[i].item(),
                             "valid": d_valid, "slot": 1},
                    "candidates": [
                        {"text": s_text, "q": q_samp[i].item(),
                         "valid": s_valid, "slot": 0}
                    ],
                    "chosen_slot": -1,
                    "rejected_slot": -1,
                })

        return total, {
            "dpo_loss": 0.0, "q_loss": q_loss.item(),
            "q_loss_bellman": q_loss_bellman.item(),
            "sft_loss": 0.0, "total_loss": total.item(),
            "mean_q": q_data.mean().item(),
            "mean_q_chosen": 0.0, "mean_q_rejected": 0.0,
            "mean_q_next": (q_next[hnx].mean().item() if hnx.any() else 0.0),
            "mean_tgt": bellman_target.mean().item(),
            "mean_rew": rews.mean().item(),
            "dpo_margin": 0.0, "dpo_accuracy": 0.0,
            "_rejection_log": rejection_log, "n": B,
        }

    # ══════════════════════════════════════════════
    # PHASE 3: FULL Q-DPO MODE
    # ══════════════════════════════════════════════

    # ── 1. Bellman target ──
    q_next = torch.zeros(B, device=dev)
    hnx_cpu = hnx.cpu().numpy() if hnx.is_cuda else hnx.numpy()
    nxi = [i for i in range(B) if hnx_cpu[i]]

    if nxi:
        CHUNK = max(1, 32 // k_next)
        for ci in range(0, len(nxi), CHUNK):
            ce = min(ci + CHUNK, len(nxi))
            idx = nxi[ci:ce]
            n_idx = len(idx)
            sub_pids = np_iids[idx]
            sub_pattn = np_attn[idx]

            full_ids, full_attn, full_labels = generate_actions_with_adapter(
                model, tok, sub_pids, sub_pattn,
                adapter_name=ADAPTER_ACTOR,
                max_new_tokens=next_gen_max_new,
                temperature=gen_temperature,
                num_return=k_next)

            q_curr = q_forward(model, qhead, ADAPTER_Q,
                            full_ids, full_attn, no_grad=True)
            q_curr_reshaped = q_curr.view(n_idx, k_next)
            best_idx = q_curr_reshaped.argmax(dim=-1)

            q_tgt = q_forward(model, qhead_target, ADAPTER_Q_TARGET,
                            full_ids, full_attn, no_grad=True)
            q_tgt_reshaped = q_tgt.view(n_idx, k_next)
            sub_q = q_tgt_reshaped.gather(1, best_idx.unsqueeze(-1)).squeeze(-1)

            for k, oi in enumerate(idx):
                q_next[oi] = sub_q[k]
            del full_ids, full_attn, full_labels, q_curr, q_tgt
            del q_curr_reshaped, q_tgt_reshaped, best_idx, sub_q

    has_next_f = hnx.float()
    bellman_target = rews + gamma * (1.0 - dones) * q_next * has_next_f

    # ── 2. Q(s, a_data), grad ON ──
    model.set_adapter(ADAPTER_Q)
    hid_data = compute_hidden(model, iids, attn)
    q_data = qhead(hid_data, attn)
    del hid_data

    q_loss_bellman = F.mse_loss(q_data, bellman_target.detach())

    # ── 3. SFT loss — actor adapter ──
    model.set_adapter(ADAPTER_ACTOR)
    slp_data_sum, _ = compute_logprob(model, iids, labs, attn, need_hidden=False)
    n_tok_data = (labs != IGNORE_INDEX).sum(-1).float().clamp(min=1)
    sft_loss = -(slp_data_sum / n_tok_data).mean()

    # ── 4. DPO candidates ──
    cand_ids, cand_attn, cand_labels = generate_actions_with_adapter(
        model, tok, p_iids, p_attn,
        adapter_name=ADAPTER_ACTOR,
        max_new_tokens=actor_gen_max_new,
        temperature=gen_temperature,
        num_return=num_candidates,
    )
    K = num_candidates

    # ── 5. Q for the candidates ──
    q_cand = q_forward(model, qhead, ADAPTER_Q,
                    cand_ids, cand_attn, no_grad=True)
    q_cand = q_cand.view(B, K)

    # ── 6. Validity ──
    prompt_len = p_iids.size(1)
    invalid_mask = torch.zeros(B, K, device=dev, dtype=torch.bool)
    sampled_texts_per_b = [[] for _ in range(B)]

    gen_only = cand_ids[:, prompt_len:]
    texts_flat = tok.batch_decode(gen_only, skip_special_tokens=True)

    valid_count = 0
    total_cand = B * K
    for b in range(B):
        for k in range(K):
            text = texts_flat[b * K + k].strip()
            sampled_texts_per_b[b].append(text)
            if is_valid_action_format(text):
                valid_count += 1
            else:
                invalid_mask[b, k] = True
    valid_ratio = valid_count / max(total_cand, 1)

    # ── 7. Chosen / rejected ──
    q_data_detached = q_data.detach().unsqueeze(-1)
    q_all = torch.cat([q_cand, q_data_detached], dim=-1)
    chosen_idx = q_all.argmax(dim=-1)
    rejected_idx = q_all.argmin(dim=-1)
    valid_pair = (chosen_idx != rejected_idx)

    def gather_seq(idx_per_b):
        out_ids, out_labs, out_attn = [], [], []
        for b in range(B):
            i = idx_per_b[b].item()
            if i < K:
                row = b * K + i
                out_ids.append(cand_ids[row])
                out_labs.append(cand_labels[row])
                out_attn.append(cand_attn[row])
            else:
                out_ids.append(iids[b])
                out_labs.append(labs[b])
                out_attn.append(attn[b])
        max_len = max(t.size(0) for t in out_ids)
        pad = tok.pad_token_id
        def _pad(t, val):
            if t.size(0) < max_len:
                p = torch.full((max_len - t.size(0),), val,
                               dtype=t.dtype, device=t.device)
                return torch.cat([t, p], dim=0)
            return t
        ids_t = torch.stack([_pad(t, pad) for t in out_ids], dim=0)
        labs_t = torch.stack([_pad(t, IGNORE_INDEX) for t in out_labs], dim=0)
        attn_t = torch.stack([_pad(t, 0) for t in out_attn], dim=0)
        return ids_t, labs_t, attn_t

    chosen_ids, chosen_labs, chosen_attn = gather_seq(chosen_idx)
    rejected_ids, rejected_labs, rejected_attn = gather_seq(rejected_idx)

    # ── 8. DPO log probs (batched) ──
    Bc = chosen_ids.size(0)
    Tc, Tr = chosen_ids.size(1), rejected_ids.size(1)
    Tmax = max(Tc, Tr)
    pad_id = tok.pad_token_id

    def _rpad(t, target_T, pad_value):
        if t.size(1) == target_T:
            return t
        extra = target_T - t.size(1)
        pad_block = torch.full((t.size(0), extra), pad_value,
                               dtype=t.dtype, device=t.device)
        return torch.cat([t, pad_block], dim=1)

    pair_ids  = torch.cat([_rpad(chosen_ids,   Tmax, pad_id),
                           _rpad(rejected_ids, Tmax, pad_id)], dim=0)
    pair_labs = torch.cat([_rpad(chosen_labs,   Tmax, IGNORE_INDEX),
                           _rpad(rejected_labs, Tmax, IGNORE_INDEX)], dim=0)
    pair_attn = torch.cat([_rpad(chosen_attn,   Tmax, 0),
                           _rpad(rejected_attn, Tmax, 0)], dim=0)

    model.set_adapter(ADAPTER_ACTOR)
    logp_pair, _ = compute_logprob(model, pair_ids, pair_labs, pair_attn,
                                    need_hidden=False)
    logp_chosen   = logp_pair[:Bc]
    logp_rejected = logp_pair[Bc:]

    model.set_adapter(ADAPTER_REF)
    with torch.no_grad():
        logp_ref_pair, _ = compute_logprob(
            model, pair_ids, pair_labs, pair_attn, need_hidden=False)
    logp_ref_chosen   = logp_ref_pair[:Bc]
    logp_ref_rejected = logp_ref_pair[Bc:]
    model.set_adapter(ADAPTER_ACTOR)

    chosen_logratio = logp_chosen - logp_ref_chosen.detach()
    rejected_logratio = logp_rejected - logp_ref_rejected.detach()
    margin = beta_dpo * (chosen_logratio - rejected_logratio)

    valid_pair_f = valid_pair.float()
    if valid_pair_f.sum() > 0:
        dpo_loss = -(F.logsigmoid(margin) * valid_pair_f).sum() / valid_pair_f.sum()
        dpo_acc = ((margin > 0).float() * valid_pair_f).sum() / valid_pair_f.sum()
    else:
        dpo_loss = torch.tensor(0.0, device=dev)
        dpo_acc = torch.tensor(0.0, device=dev)

    q_loss = q_loss_bellman
    total = dpo_loss + beta_q * q_loss + beta_sft * sft_loss

    # ── 9. Logging ──
    rejection_log = []
    if decode_sample:
        n_show = min(B, 2)
        for i in range(n_show):
            data_labels_i = labs[i]
            data_mask = (data_labels_i != IGNORE_INDEX) & (iids[i] != tok.pad_token_id)
            data_ids_i = iids[i][data_mask].tolist()
            d_text = tok.decode(data_ids_i, skip_special_tokens=True).strip()
            d_q = q_all[i, K].item()
            d_valid = is_valid_action_format(d_text)

            cand_entries = []
            for k in range(K):
                txt = sampled_texts_per_b[i][k]
                q_k = q_all[i, k].item()
                valid_k = not invalid_mask[i, k].item()
                cand_entries.append({
                    "text": txt, "q": q_k, "valid": valid_k, "slot": k,
                })
            ci = chosen_idx[i].item()
            ri = rejected_idx[i].item()
            rejection_log.append({
                "data": {"text": d_text, "q": d_q, "valid": d_valid, "slot": K},
                "candidates": cand_entries,
                "chosen_slot": ci, "rejected_slot": ri,
            })

    mean_q_chosen = q_all.gather(-1, chosen_idx.unsqueeze(-1)).mean().item()
    mean_q_rejected = q_all.gather(-1, rejected_idx.unsqueeze(-1)).mean().item()

    return total, {
        "dpo_loss": dpo_loss.item(), "q_loss": q_loss.item(),
        "q_loss_bellman": q_loss_bellman.item(),
        "valid_ratio": valid_ratio,
        "sft_loss": sft_loss.item(), "total_loss": total.item(),
        "mean_q": q_data.mean().item(),
        "mean_q_chosen": mean_q_chosen, "mean_q_rejected": mean_q_rejected,
        "mean_q_next": (q_next[hnx].mean().item() if hnx.any() else 0.0),
        "mean_tgt": bellman_target.mean().item(),
        "mean_rew": rews.mean().item(),
        "dpo_margin": margin.mean().item() if margin.numel() > 0 else 0.0,
        "dpo_accuracy": dpo_acc.item() if torch.is_tensor(dpo_acc) else 0.0,
        "valid_pair_ratio": valid_pair_f.mean().item(),
        "_rejection_log": rejection_log, "n": B,
    }


# ──────────────────────────────────────────────
# Model setup
# ──────────────────────────────────────────────

def build_model_and_tokenizer(args):
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    dt = (torch.bfloat16 if args.bf16 and torch.cuda.is_available()
          else torch.float16 if args.fp16 and torch.cuda.is_available()
          else torch.float32)

    gpu_id = args.gpu_id if hasattr(args, 'gpu_id') else 0
    model_device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=dt).to(model_device)

    lora_actor = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules,
        bias="none",
    )
    model = get_peft_model(base_model, lora_actor, adapter_name=ADAPTER_ACTOR)

    lora_q = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_r_q, lora_alpha=args.lora_alpha_q,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules,
        bias="none",
    )
    model.add_adapter(ADAPTER_Q, lora_q)

    model.add_adapter(ADAPTER_Q_TARGET, lora_q)
    copy_lora_adapter(model, ADAPTER_Q, ADAPTER_Q_TARGET)
    freeze_adapter(model, ADAPTER_Q_TARGET)

    model.add_adapter(ADAPTER_REF, lora_actor)
    copy_lora_adapter(model, ADAPTER_ACTOR, ADAPTER_REF)
    freeze_adapter(model, ADAPTER_REF)

    model.set_adapter(ADAPTER_ACTOR)

    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        print("[model] gradient checkpointing enabled")

    qhead = QHead(model.config.hidden_size).to(model_device).float()
    qhead_target = QHead(model.config.hidden_size).to(model_device).float()
    qhead_target.load_state_dict(qhead.state_dict())
    for p in qhead_target.parameters():
        p.requires_grad = False

    n_actor = sum(p.numel() for p in get_adapter_params(model, ADAPTER_ACTOR))
    n_q = sum(p.numel() for p in get_adapter_params(model, ADAPTER_Q))
    n_qhead = sum(p.numel() for p in qhead.parameters())
    print(f"[model] actor LoRA params: {n_actor:,}")
    print(f"[model] q LoRA params:     {n_q:,}  (rank={args.lora_r_q})")
    print(f"[model] qhead params:      {n_qhead:,}")
    print(f"[model] adapters: {list(model.peft_config.keys())}")

    return model, tok, qhead, qhead_target


# ──────────────────────────────────────────────
# Validation eval
# ──────────────────────────────────────────────

def evaluate_on_samples(model, qhead, qhead_target,
                        valid_samples, collator, tok, dev,
                        n_eval_batches=10, batch_size=2,
                        phase=PHASE_DPO, **kw):
    model.eval()
    qhead.eval()
    qhead_target.eval()

    if not valid_samples:
        return {}

    rng = random.Random(123)
    totals = defaultdict(float)
    steps = 0
    with torch.no_grad():
        for _ in range(n_eval_batches):
            indices = rng.sample(range(len(valid_samples)),
                                  min(batch_size, len(valid_samples)))
            batch_samples = [valid_samples[i] for i in indices]
            batch = collator(batch_samples)
            try:
                _, m = compute_qdpo_loss(
                    model, qhead, qhead_target,
                    batch, tok, dev, phase=phase, **kw)
                for k, v in m.items():
                    if isinstance(v, (int, float)):
                        totals[k] += v
                steps += 1
            except Exception as e:
                print(f"[eval] skip: {type(e).__name__}: {e}")
                continue
    return {k: v / max(1, steps) for k, v in totals.items()} if steps else {}


# ──────────────────────────────────────────────
# Online eval
# ──────────────────────────────────────────────

EVAL_RECIPES = [
    "1_baked_bell_pepper",
    "4_sliced_pumpkin_and_chickpea_stew",
    "6_zucchini_green_pea_and_onion_patty",
]


def run_online_eval(model, tokenizer, device, layout,
                    prompt_dir, test_prompt_dir=None, eval_verbose=False):
    try:
        from eval_online import online_eval
    except ImportError:
        print("[online_eval] eval_online.py not found, skipping")
        return {}

    class ModelWrapper:
        def __init__(self, model, tokenizer, device):
            self.model = model
            self.tokenizer = tokenizer
            self.device = device
        def generate(self, prompt, max_new_tokens=32):
            self.model.set_adapter(ADAPTER_ACTOR)
            enc = self.tokenizer(prompt, return_tensors="pt", truncation=True,
                                 max_length=1024, add_special_tokens=False)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            prev_use_cache = self.model.config.use_cache
            self.model.config.use_cache = True
            try:
                with torch.no_grad():
                    out = self.model.generate(
                        **enc, max_new_tokens=max_new_tokens, do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                        use_cache=True)
            finally:
                self.model.config.use_cache = prev_use_cache
            return self.tokenizer.decode(out[0][enc["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        def set_adapter(self, name): pass

    model.eval()
    wrapper = ModelWrapper(model, tokenizer, device)
    effective_prompt_dir = test_prompt_dir or prompt_dir
    print(f"[online_eval] using prompt_dir={effective_prompt_dir}")
    # NOTE: the external `online_eval` function still expects a `system2_hf`
    # keyword argument. If you rename that as well, change it here too.
    summary = online_eval(
        system2_hf=wrapper, layout=layout,
        prompt_dir=effective_prompt_dir,
        eval_recipes=EVAL_RECIPES, verbose=eval_verbose)
    model.train()
    return summary


# ──────────────────────────────────────────────
# Save / Load
# ──────────────────────────────────────────────

def save_checkpoint(model, tok, qhead, qhead_target, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    for adp in [ADAPTER_ACTOR, ADAPTER_Q, ADAPTER_Q_TARGET, ADAPTER_REF]:
        sub = os.path.join(save_dir, f"adapter_{adp}")
        os.makedirs(sub, exist_ok=True)
        prev = model.active_adapter
        model.set_adapter(adp)
        try:
            model.save_pretrained(sub, selected_adapters=[adp])
        finally:
            model.set_adapter(prev)
    tok.save_pretrained(save_dir)
    torch.save(qhead.state_dict(), os.path.join(save_dir, "qhead.pt"))
    torch.save(qhead_target.state_dict(), os.path.join(save_dir, "qhead_target.pt"))


# ──────────────────────────────────────────────
# Phase resolver
# ──────────────────────────────────────────────

def resolve_phase(global_step, args):
    """Returns one of 'sft' / 'q_pretrain' / 'dpo'."""
    if global_step <= args.sft_warmup_steps:
        return PHASE_SFT
    if global_step <= args.sft_warmup_steps + args.q_pretrain_steps:
        return PHASE_Q_PRETRAIN
    return PHASE_DPO


# ──────────────────────────────────────────────
# Step-based training loop with 3 phases
# ──────────────────────────────────────────────

def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    global _WANDB_AVAILABLE
    use_wandb = args.wandb and _WANDB_AVAILABLE
    if args.wandb and not _WANDB_AVAILABLE:
        print("[wandb] not installed.")
        use_wandb = False
    if use_wandb:
        wandb.init(project=args.wandb_project,
                   name=args.wandb_run_name or None, config=vars(args))
        print(f"[wandb] project={args.wandb_project}, run={wandb.run.name}")

    print(f"\n{'='*60}")
    print(f"  Q-guided DPO (3-phase curriculum)")
    print(f"  Phase 1 SFT          : steps 1..{args.sft_warmup_steps}")
    print(f"  Phase 2 Q pre-train  : steps {args.sft_warmup_steps+1}..{args.sft_warmup_steps+args.q_pretrain_steps}")
    print(f"  Phase 3 Q+DPO        : steps {args.sft_warmup_steps+args.q_pretrain_steps+1}..{args.total_steps}")
    print(f"  β_DPO={args.beta_dpo}  β_Q={args.beta_q}  β_SFT={args.beta_sft}")
    print(f"  γ={args.gamma}  τ={args.tau}  K_dpo={args.num_candidates}  K_next={args.k_next}")
    print(f"  lr_actor={args.lr}  lr_q={args.lr_q}")
    print(f"  actor_LoRA_r={args.lora_r}   q_LoRA_r={args.lora_r_q}")
    print(f"{'='*60}\n")

    samples, _ = load_actor_dataset(args.data_dir, args.only_actor)
    if not samples:
        raise ValueError("No samples loaded")

    rng = random.Random(args.seed)
    idx = list(range(len(samples)))
    rng.shuffle(idx)
    nv = max(1, int(len(samples) * args.valid_ratio))
    vi = set(idx[:nv])
    train_s = [samples[i] for i in range(len(samples)) if i not in vi]
    valid_s = [samples[i] for i in range(len(samples)) if i in vi]
    if not train_s:
        train_s, valid_s = valid_s, []
    print(f"[split] train={len(train_s)} valid={len(valid_s)}")

    model, tok, qhead, qhead_target = build_model_and_tokenizer(args)
    device = next(model.parameters()).device
    dtype = torch.float32
    if args.fp16: dtype = torch.float16
    elif args.bf16: dtype = torch.bfloat16

    col = Collator(tok, args.max_length, use_chat_template=args.use_chat_template)
    sampler = ReplaySampler(train_s, args.batch_size, seed=args.seed)

    actor_params = get_adapter_params(model, ADAPTER_ACTOR)
    q_lora_params = get_adapter_params(model, ADAPTER_Q)
    q_params = q_lora_params + list(qhead.parameters())

    print(f"[opt] actor params: {sum(p.numel() for p in actor_params):,}")
    print(f"[opt] q params:     {sum(p.numel() for p in q_params):,}")

    opt_actor = torch.optim.AdamW(actor_params, lr=args.lr,
                                   weight_decay=args.weight_decay)
    opt_q = torch.optim.AdamW(q_params, lr=args.lr_q,
                               weight_decay=0.0)

    n_sched_steps = max(1, args.total_steps // args.grad_accum_steps)
    n_warmup = max(1, int(n_sched_steps * args.warmup_ratio))
    sched_actor = get_linear_schedule_with_warmup(opt_actor, n_warmup, n_sched_steps)
    sched_q = get_linear_schedule_with_warmup(opt_q, n_warmup, n_sched_steps)
    print(f"[sched] sched_steps={n_sched_steps}  warmup={n_warmup}")

    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and torch.cuda.is_available())

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    loss_kw = dict(
        gamma=args.gamma, beta_dpo=args.beta_dpo, beta_q=args.beta_q,
        beta_sft=args.beta_sft, num_candidates=args.num_candidates,
        actor_gen_max_new=args.actor_gen_max_new,
        next_gen_max_new=args.next_gen_max_new,
        gen_temperature=args.gen_temperature,
        beta_format_penalty=args.beta_format_penalty,
        format_penalty_value=args.format_penalty_value,
        k_next=args.k_next,
    )

    best = float("inf")
    model.train()
    qhead.train()
    qhead_target.eval()

    run = defaultdict(float)
    run_n = 0
    opt_actor.zero_grad(set_to_none=True)
    opt_q.zero_grad(set_to_none=True)

    prev_phase = None
    print(f"\n[step 1] === PHASE 1: SFT WARMUP ===")

    for global_step in range(1, args.total_steps + 1):
        phase = resolve_phase(global_step, args)

        # ── Phase transitions ──
        if phase != prev_phase:
            if prev_phase == PHASE_SFT and phase == PHASE_Q_PRETRAIN:
                print(f"\n[step {global_step}] === PHASE 1 → 2: Switching to Q PRE-TRAIN ===")
                print(f"  Snapshot actor → ref (frozen reference)")
                copy_lora_adapter(model, ADAPTER_ACTOR, ADAPTER_REF)
                freeze_adapter(model, ADAPTER_REF)
                print(f"  Snapshot q → q_target (initial sync)")
                copy_lora_adapter(model, ADAPTER_Q, ADAPTER_Q_TARGET)
                freeze_adapter(model, ADAPTER_Q_TARGET)
                qhead_target.load_state_dict(qhead.state_dict())
                for p in qhead_target.parameters():
                    p.requires_grad = False
                # Reset opt_q state so AdamW statistics aren't carried over from
                # any earlier (no-op) backward that may have touched these params.
                opt_q.state = defaultdict(dict)
            elif prev_phase == PHASE_Q_PRETRAIN and phase == PHASE_DPO:
                print(f"\n[step {global_step}] === PHASE 2 → 3: Switching to Q+DPO ===")
                # Re-snapshot ref from actor right before DPO starts.
                # (The actor wasn't trained in phase 2, so this is functionally
                # the same as the previous ref — a harmless idempotent copy.)
                copy_lora_adapter(model, ADAPTER_ACTOR, ADAPTER_REF)
                freeze_adapter(model, ADAPTER_REF)
                # Reset actor optimizer state for a clean phase-3 start.
                opt_actor.state = defaultdict(dict)
            elif prev_phase is not None:
                print(f"\n[step {global_step}] === Phase change: {prev_phase} → {phase} ===")
            prev_phase = phase

        batch_samples = sampler.sample_batch()
        batch = col(batch_samples)

        ac = (args.fp16 or args.bf16) and torch.cuda.is_available()
        will_log = (global_step % args.log_every == 0)

        with torch.autocast("cuda", dtype=dtype, enabled=ac):
            loss, m = compute_qdpo_loss(
                model, qhead, qhead_target,
                batch, tok, device, phase=phase,
                decode_sample=will_log, **loss_kw)
            loss = loss / args.grad_accum_steps

        (scaler.scale(loss) if scaler.is_enabled() else loss).backward()

        if global_step % args.grad_accum_steps == 0:
            # ── Phase-aware optimizer stepping ──
            if phase == PHASE_SFT:
                # Only the actor moves.
                if scaler.is_enabled():
                    scaler.unscale_(opt_actor)
                torch.nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm)
                if scaler.is_enabled():
                    scaler.step(opt_actor)
                    scaler.update()
                else:
                    opt_actor.step()
                sched_actor.step()
                # Advance q's scheduler too so LR curves stay in sync, but no
                # optimizer step for q.
                sched_q.step()

            elif phase == PHASE_Q_PRETRAIN:
                # Only Q moves.
                if scaler.is_enabled():
                    scaler.unscale_(opt_q)
                torch.nn.utils.clip_grad_norm_(q_params, args.max_grad_norm * 5)
                if scaler.is_enabled():
                    scaler.step(opt_q)
                    scaler.update()
                else:
                    opt_q.step()
                sched_q.step()
                sched_actor.step()  # keep schedulers aligned

            else:  # PHASE_DPO
                if scaler.is_enabled():
                    scaler.unscale_(opt_actor)
                    scaler.unscale_(opt_q)
                torch.nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(q_params, args.max_grad_norm * 5)
                if scaler.is_enabled():
                    scaler.step(opt_actor)
                    scaler.step(opt_q)
                    scaler.update()
                else:
                    opt_actor.step()
                    opt_q.step()
                sched_actor.step()
                sched_q.step()

            opt_actor.zero_grad(set_to_none=True)
            opt_q.zero_grad(set_to_none=True)

            # ── Soft updates: only when Q is being trained ──
            if phase in (PHASE_Q_PRETRAIN, PHASE_DPO):
                soft_update_lora_adapter(model, ADAPTER_Q, ADAPTER_Q_TARGET, args.tau)
                soft_update_module(qhead_target, qhead, args.tau)

        for k, v in m.items():
            if isinstance(v, (int, float)):
                run[k] += v
        run_n += 1

        if global_step % args.log_every == 0:
            n = max(1, run_n)
            mode = {PHASE_SFT: "SFT",
                    PHASE_Q_PRETRAIN: "Q-PRE",
                    PHASE_DPO: "DPO"}[phase]
            msg = (f"[step {global_step}/{args.total_steps}] [{mode}] "
                   f"L={run['total_loss']/n:.4f} "
                   f"dpo={run['dpo_loss']/n:.4f} "
                   f"q={run['q_loss']/n:.4f} "
                   f"sft={run['sft_loss']/n:.4f} "
                   f"acc={run.get('dpo_accuracy', 0)/n:.2f} "
                   f"margin={run.get('dpo_margin', 0)/n:+.2f} "
                   f"Qdat={run['mean_q']/n:+.2f} "
                   f"Qch={run['mean_q_chosen']/n:+.2f} "
                   f"Qrj={run['mean_q_rejected']/n:+.2f} "
                   f"Qnxt={run['mean_q_next']/n:+.2f} "
                   f"tgt={run['mean_tgt']/n:+.2f} "
                   f"r={run['mean_rew']/n:.2f} "
                   f"lrA={sched_actor.get_last_lr()[0]:.2e} "
                   f"lrQ={sched_q.get_last_lr()[0]:.2e}")
            print("  " + msg)

            rejection_log = m.get("_rejection_log", [])
            if rejection_log:
                print_rejection_sampling(
                    rejection_log, global_step=global_step,
                    use_color=args.color_log)

            if use_wandb:
                log_dict = {
                    "train/total_loss": run["total_loss"] / n,
                    "train/dpo_loss": run["dpo_loss"] / n,
                    "train/q_loss": run["q_loss"] / n,
                    "train/q_loss_bellman": run.get("q_loss_bellman", 0) / n,
                    "train/sft_loss": run["sft_loss"] / n,
                    "train/valid_ratio": run.get("valid_ratio", 0) / n,
                    "dpo/margin": run.get("dpo_margin", 0) / n,
                    "dpo/accuracy": run.get("dpo_accuracy", 0) / n,
                    "q/Q_data": run["mean_q"] / n,
                    "q/Q_chosen": run["mean_q_chosen"] / n,
                    "q/Q_rejected": run["mean_q_rejected"] / n,
                    "q/Q_gap_chosen_minus_rejected":
                        (run["mean_q_chosen"] - run["mean_q_rejected"]) / n,
                    "q/Q_next": run["mean_q_next"] / n,
                    "q/target": run["mean_tgt"] / n,
                    "q/reward": run["mean_rew"] / n,
                    "lr/actor": sched_actor.get_last_lr()[0],
                    "lr/q": sched_q.get_last_lr()[0],
                    "global_step": global_step,
                    "phase": mode,
                }
                if rejection_log:
                    table = wandb.Table(columns=[
                        "b", "role", "slot", "valid", "Q", "text",
                        "is_chosen", "is_rejected"])
                    for bi, entry in enumerate(rejection_log):
                        d = entry["data"]
                        cs = entry["chosen_slot"]
                        rs = entry["rejected_slot"]
                        table.add_data(
                            bi, "data", d["slot"], bool(d["valid"]),
                            round(d["q"], 3), d["text"][:200],
                            d["slot"] == cs, d["slot"] == rs)
                        for c in entry["candidates"]:
                            table.add_data(
                                bi, "cand", c["slot"], bool(c["valid"]),
                                round(c["q"], 3), c["text"][:200],
                                c["slot"] == cs, c["slot"] == rs)
                    log_dict["samples/candidates_table"] = table
                wandb.log(log_dict, step=global_step)

            run = defaultdict(float)
            run_n = 0

        if args.valid_every_steps > 0 and global_step % args.valid_every_steps == 0 and valid_s:
            print(f"\n[step {global_step}] running validation...")
            vm = evaluate_on_samples(
                model, qhead, qhead_target,
                valid_s, col, tok, device,
                n_eval_batches=args.valid_n_batches,
                batch_size=args.batch_size,
                phase=phase, **loss_kw)
            if vm:
                print(f"  valid: L={vm.get('total_loss',0):.4f} "
                      f"dpo_acc={vm.get('dpo_accuracy', 0):.2f} "
                      f"sft={vm.get('sft_loss', 0):.4f} "
                      f"q={vm.get('q_loss', 0):.4f}")
                if use_wandb:
                    wandb.log({
                        f"valid/{k}": v for k, v in vm.items()
                        if isinstance(v, (int, float))
                    }, step=global_step)

                cv = vm.get("total_loss", float("inf"))
                if cv < best:
                    best = cv
                    bd = os.path.join(args.output_dir, "best")
                    save_checkpoint(model, tok, qhead, qhead_target, bd)
                    print(f"  [best] → {bd}")
            model.train()
            qhead.train()

        if args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0:
            print(f"\n[step {global_step}] online eval...")
            prompt_dir = os.path.join(os.getcwd(), "prompts")
            online_metrics = run_online_eval(
                model, tok, device, layout=args.layout,
                prompt_dir=prompt_dir,
                test_prompt_dir=args.test_prompt_dir or None,
                eval_verbose=args.eval_verbose)
            if online_metrics:
                cr = online_metrics.get("completion_rate", 0)
                print(f"  online: {online_metrics.get('completed',0)}/"
                      f"{online_metrics.get('num_recipes',0)} ({cr*100:.0f}%)")
                if use_wandb:
                    wandb.log({
                        "online/completion_rate": cr,
                    }, step=global_step)
            model.train()
            qhead.train()

        if args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
            sd = os.path.join(args.output_dir, f"step_{global_step}")
            save_checkpoint(model, tok, qhead, qhead_target, sd)
            print(f"  [ckpt] → {sd}")

    fd = os.path.join(args.output_dir, "final")
    save_checkpoint(model, tok, qhead, qhead_target, fd)
    print(f"\n[done] → {fd}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--only_actor", default="all", choices=["all", "Chef", "Assistant"])
    p.add_argument("--base_model", required=True)
    p.add_argument("--output_dir", required=True)

    # Q-guided DPO hyperparams
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--beta_dpo", type=float, default=1)
    p.add_argument("--beta_q", type=float, default=1.0)
    p.add_argument("--beta_sft", type=float, default=0.5)
    p.add_argument("--num_candidates", type=int, default=3)
    p.add_argument("--k_next", type=int, default=3,
                   help="V(s') = max over k_next sampled actions")
    p.add_argument("--actor_gen_max_new", type=int, default=30)
    p.add_argument("--next_gen_max_new", type=int, default=30)
    p.add_argument("--gen_temperature", type=float, default=1.5)
    p.add_argument("--beta_format_penalty", type=float, default=1.0)
    p.add_argument("--format_penalty_value", type=float, default=-4.0)

    # 3-phase scheduling
    p.add_argument("--total_steps", type=int, default=200000)
    p.add_argument("--sft_warmup_steps", type=int, default=2000,
                   help="Phase 1: SFT only (actor)")
    p.add_argument("--q_pretrain_steps", type=int, default=2000,
                   help="Phase 2: Q-only pre-training (q + qhead, actor frozen). "
                        "Set to 0 to skip phase 2.")
    p.add_argument("--valid_every_steps", type=int, default=2000)
    p.add_argument("--valid_n_batches", type=int, default=20)
    p.add_argument("--eval_every_steps", type=int, default=245645)
    p.add_argument("--save_every_steps", type=int, default=2000)

    # Training
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-5,
                   help="LR for actor LoRA")
    p.add_argument("--lr_q", type=float, default=3e-4,
                   help="LR for Q LoRA + qhead (separate optimizer)")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.001)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--use_chat_template", action="store_true", default=False)
    p.add_argument("--no_chat_template", dest="use_chat_template",
                   action="store_false")
    p.add_argument("--valid_ratio", type=float, default=0.0)
    p.add_argument("--log_every", type=int, default=5)
    p.add_argument("--color_log", action="store_true", default=True)
    p.add_argument("--no_color_log", dest="color_log", action="store_false")
    p.add_argument("--seed", type=int, default=42)

    # LoRA
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_r_q", type=int, default=16)
    p.add_argument("--lora_alpha_q", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--target_modules", nargs="+",
                   default=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"])
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--gradient_checkpointing", action="store_true", default=False)

    p.add_argument("--layout", default="new_env")
    p.add_argument("--eval_verbose", action="store_true", default=False)
    p.add_argument("--gpu_id", type=int, default=0)
    p.add_argument("--test_prompt_dir", type=str, default="prompts/test/")

    p.add_argument("--wandb", action="store_true", default=True)
    p.add_argument("--wandb_project", type=str, default="overcooked-qdpo")
    p.add_argument("--wandb_run_name", type=str, default="3phase-sft-q-dpo")

    args = p.parse_args()
    main(args)