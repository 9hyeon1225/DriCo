"""
sft_train_planner.py — SFT training for the planner LoRA adapter only.

Attaches a single LoRA adapter ("planner") to the base model and trains it to
generate subgoals given (state_text + shared_ctx).

Eval can be triggered:
  - every N epochs (--eval_every, default 1)
  - every N optimizer steps (--eval_every_steps, default 0 = off)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import math
import random
import argparse
import importlib
import traceback
import re
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, PeftModel


# Optional W&B
try:
    import wandb
    _WANDB_AVAILABLE = True
except Exception:
    wandb = None
    _WANDB_AVAILABLE = False


class _WandbLogger:
    def __init__(self, project: Optional[str], run_name: Optional[str],
                 config: Optional[Dict[str, Any]] = None, enabled: bool = True):
        self.enabled = bool(enabled and project and _WANDB_AVAILABLE)
        self.run = None
        if self.enabled:
            try:
                self.run = wandb.init(
                    project=project, name=run_name,
                    config=config or {}, reinit=True,
                )
                print(f"[wandb] logging to project='{project}' run='{run_name}'")
            except Exception as e:
                print(f"[wandb] init failed: {e} — disabling")
                self.enabled = False
                self.run = None
        elif project and not _WANDB_AVAILABLE:
            print("[wandb] 'wandb' not installed — skipping")

    def log(self, data: Dict[str, Any], step: Optional[int] = None):
        if not self.enabled or self.run is None:
            return
        try:
            if step is not None:
                self.run.log(data, step=step)
            else:
                self.run.log(data)
        except Exception as e:
            print(f"[wandb] log failed: {e}")

    def finish(self):
        if self.run is not None:
            try:
                self.run.finish()
            except Exception:
                pass


IGNORE_INDEX = -100

DEFAULT_UNSEEN_RECIPES = [
    "1_baked_bell_pepper",
    "4_sliced_pumpkin_and_chickpea_stew",
    "6_zucchini_green_pea_and_onion_patty",
]

DEFAULT_SEEN_RECIPES: List[str] = []

ADAPTER_PLANNER = "planner"


def _auto_pick_seen_recipes(recipe_dir: str, unseen: List[str], n: int = 3) -> List[str]:
    if not os.path.isdir(recipe_dir):
        return []
    unseen_set = {u.strip() for u in unseen}
    stems = []
    for name in sorted(os.listdir(recipe_dir)):
        if not name.endswith(".txt"):
            continue
        stem = os.path.splitext(name)[0]
        if stem in unseen_set:
            continue
        stems.append(stem)

    def _key(s):
        head = s.split("_", 1)[0]
        return (0, int(head)) if head.isdigit() else (1, s)
    stems.sort(key=_key)
    return stems[:n]


# =============================================================
# Dataset / collator
# =============================================================

@dataclass
class Sample:
    prompt: str
    response: str
    source_file: str = ""
    actor: str = ""
    timestep: int = -1
    role: str = "planner"
    raw: Optional[Dict[str, Any]] = None


class SFTDataset(Dataset):
    def __init__(self, samples: List[Sample]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class SFTCollator:
    def __init__(self, tokenizer, max_length: int = 2048, train_on_prompt: bool = False):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.train_on_prompt = train_on_prompt

    def _build_text(self, sample: Sample):
        prompt_text = sample.prompt
        response_text = sample.response
        if not prompt_text.endswith("\n"):
            prompt_text += "\n"
        full_text = prompt_text + response_text + self.tokenizer.eos_token
        return prompt_text, response_text, full_text

    def __call__(self, batch):
        input_ids_list, labels_list, attention_masks = [], [], []

        for sample in batch:
            prompt_text, _, full_text = self._build_text(sample)

            full_enc = self.tokenizer(full_text, truncation=True,
                                       max_length=self.max_length,
                                       add_special_tokens=False)
            prompt_enc = self.tokenizer(prompt_text, truncation=True,
                                         max_length=self.max_length,
                                         add_special_tokens=False)

            input_ids = full_enc["input_ids"]
            attention_mask = full_enc["attention_mask"]
            prompt_len = min(len(prompt_enc["input_ids"]), len(input_ids))

            labels = input_ids.copy()
            if not self.train_on_prompt:
                # Mask out prompt tokens so loss is computed only on the response
                labels[:prompt_len] = [IGNORE_INDEX] * prompt_len

            input_ids_list.append(torch.tensor(input_ids, dtype=torch.long))
            labels_list.append(torch.tensor(labels, dtype=torch.long))
            attention_masks.append(torch.tensor(attention_mask, dtype=torch.long))

        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids_list, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        labels = torch.nn.utils.rnn.pad_sequence(
            labels_list, batch_first=True, padding_value=IGNORE_INDEX)
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            attention_masks, batch_first=True, padding_value=0)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "samples": batch,
        }


# =============================================================
# Data loading
# =============================================================

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def discover_json_files(data_dir: str) -> List[str]:
    files = []
    for root, _, filenames in os.walk(data_dir):
        for name in filenames:
            if name.endswith(".json") or name.endswith(".jsonl"):
                files.append(os.path.join(root, name))
    return sorted(files)


def infer_actor_from_row_or_path(row: Dict[str, Any], source_file: str) -> str:
    # NOTE: Historic data may still carry "leader" as an actor/role tag.
    # Accept it for backward compatibility but normalize to "coordinator".
    def _normalize(label: str) -> str:
        return "coordinator" if label == "leader" else label

    actor = str(row.get("actor", "") or row.get("agent", "")).strip().lower()
    if actor in {"chef", "assistant", "coordinator", "leader"}:
        return _normalize(actor)
    role = str(row.get("role", "")).strip().lower()
    if role in {"chef", "assistant", "coordinator", "leader"}:
        return _normalize(role)
    name = str(row.get("name", "")).strip().lower()
    if name in {"chef", "assistant", "coordinator", "leader"}:
        return _normalize(name)
    lower_name = os.path.basename(source_file).lower()
    # Recognize both new and legacy filename hints.
    if "coordinator" in lower_name or "leader" in lower_name:
        return "coordinator"
    if "chef" in lower_name:
        return "chef"
    if "asst" in lower_name or "assistant" in lower_name:
        return "assistant"
    return ""


def load_prompt_builders(module_path: str):
    module = importlib.import_module(module_path)
    chef_builder = getattr(module, "build_planner_chef_prompt")
    assistant_builder = getattr(module, "build_planner_assistant_prompt")
    return chef_builder, assistant_builder


def _state_as_text(row: Dict[str, Any]) -> str:
    raw_state = row.get("state", {})
    if isinstance(raw_state, dict):
        return str(raw_state.get("state_text", "")
                   or raw_state.get("kitchen_state", "") or "")
    return str(raw_state) if raw_state else ""


def extract_order_name(row: Dict[str, Any]) -> str:
    recipe_field = str(row.get("recipe", "")).strip()
    if recipe_field:
        return recipe_field
    state_text = _state_as_text(row)
    for line in state_text.splitlines():
        line = line.strip()
        if line.startswith("Order:"):
            return line.split("Order:", 1)[1].strip()
    return str(row.get("order", "") or row.get("recipe_name", "")).strip()


def normalize_recipe_stem(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    if "_" in stem:
        prefix, rest = stem.split("_", 1)
        if prefix.isdigit():
            return rest.strip().lower()
    return stem.strip().lower()


def _normalize_order_key(order_name: str) -> str:
    s = order_name.strip().lower()
    if "_" in s:
        prefix, rest = s.split("_", 1)
        if prefix.isdigit():
            return rest.strip().lower()
    return s


def load_recipe_text(recipe_dir: str, order_name: str) -> str:
    if not recipe_dir or not order_name or not os.path.isdir(recipe_dir):
        return ""
    order_key = _normalize_order_key(order_name)
    direct = [
        os.path.join(recipe_dir, f"{order_name}.txt"),
        os.path.join(recipe_dir, f"recipe_{order_name}.txt"),
    ]
    for path in direct:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read().strip()
    matched = [
        os.path.join(recipe_dir, n) for n in os.listdir(recipe_dir)
        if n.endswith(".txt") and normalize_recipe_stem(n) == order_key
    ]
    if matched:
        matched.sort()
        with open(matched[0], "r", encoding="utf-8") as f:
            return f.read().strip()
    return ""


def build_prompt_from_template_row(row, source_file, prompt_module, recipe_dir=""):
    actor = infer_actor_from_row_or_path(row, source_file)
    if actor not in {"chef", "assistant"}:
        return None

    chef_builder, assistant_builder = load_prompt_builders(prompt_module)
    name = row.get("name") or row.get("agent") or ("Chef" if actor == "chef" else "Assistant")

    raw_state = row.get("state", {})
    if isinstance(raw_state, dict):
        state_obj = raw_state
        state_str_fallback = ""
    else:
        state_obj = {}
        state_str_fallback = str(raw_state) if raw_state else ""

    shared_ctx = (row.get("shared_ctx") or row.get("shared_context")
                  or row.get("shared_ctx_text")
                  or state_obj.get("shared_context") or "")
    state_text = (row.get("state_text") or row.get("current_state")
                  or state_obj.get("state_text")
                  or state_obj.get("kitchen_state")
                  or state_str_fallback or "")

    recipe_info = row.get("recipe_info") or row.get("recipe") or ""
    if not recipe_info:
        order_name = extract_order_name(row)
        recipe_info = load_recipe_text(recipe_dir, order_name)

    if actor == "chef":
        if not state_text:
            return None
        return chef_builder(name=str(name), shared_ctx=str(shared_ctx),
                            recipe_info=str(recipe_info),
                            state_text=str(state_text)).strip()

    if not state_text:
        return None
    return assistant_builder(name=str(name), shared_ctx=str(shared_ctx),
                              state_text=str(state_text)).strip()


def is_planner_row(row):
    if "subgoal" in row and row.get("subgoal"):
        return True
    if row.get("prompt") and row.get("response"):
        return True
    return False


def normalize_saved_row(row, source_file, prompt_module="", recipe_dir=""):
    prompt = row.get("prompt")
    response = row.get("response")
    subgoal = row.get("subgoal")
    prompt_preview = row.get("prompt_preview")

    final_prompt, final_response = None, None

    if prompt and response:
        final_prompt, final_response = str(prompt).strip(), str(response).strip()
    elif prompt and subgoal:
        final_prompt, final_response = str(prompt).strip(), str(subgoal).strip()
    elif prompt_module:
        tp = build_prompt_from_template_row(row, source_file, prompt_module,
                                             recipe_dir=recipe_dir)
        if tp and subgoal:
            final_prompt, final_response = tp, str(subgoal).strip()
    elif prompt_preview and subgoal:
        final_prompt, final_response = str(prompt_preview).strip(), str(subgoal).strip()

    if not final_prompt or not final_response:
        return None

    actor = infer_actor_from_row_or_path(row, source_file)

    return Sample(
        prompt=final_prompt,
        response=final_response,
        source_file=source_file,
        actor=actor,
        timestep=int(row.get("timestep", -1))
            if str(row.get("timestep", "")).lstrip("-").isdigit() else -1,
        role="planner",
        raw=row,
    )


def load_json_or_jsonl(path):
    if path.endswith(".jsonl"):
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_samples(data_dir, drop_wait=False, only_actor="all",
                 prompt_module="", recipe_dir="",
                 system_filter="planner",
                 holdout_recipes: Optional[List[str]] = None):
    files = discover_json_files(data_dir)
    if not files:
        raise FileNotFoundError(f"No json/jsonl files found under: {data_dir}")

    holdout_set = set()
    if holdout_recipes:
        for h in holdout_recipes:
            holdout_set.add(h.strip())
            holdout_set.add(_normalize_order_key(h))

    samples: List[Sample] = []
    skipped = 0
    skipped_by_system_filter = 0
    skipped_by_holdout = 0

    for path in files:
        try:
            data = load_json_or_jsonl(path)
        except Exception as e:
            print(f"[load] failed to parse {path}: {e}")
            continue
        if not isinstance(data, list):
            continue

        for row in data:
            if holdout_set:
                rec = str(row.get("recipe", "")).strip()
                order = extract_order_name(row)
                if (rec in holdout_set or _normalize_order_key(rec) in holdout_set
                        or order in holdout_set or _normalize_order_key(order) in holdout_set):
                    skipped_by_holdout += 1
                    continue

            if system_filter == "planner" and not is_planner_row(row):
                skipped_by_system_filter += 1
                continue

            sample = normalize_saved_row(row, path,
                                          prompt_module=prompt_module,
                                          recipe_dir=recipe_dir)
            if sample is None:
                skipped += 1
                continue
            if only_actor != "all" and sample.actor and sample.actor != only_actor:
                continue
            if drop_wait and "wait" in sample.response.lower():
                continue
            samples.append(sample)

    if not samples:
        raise ValueError("No valid planner SFT samples were loaded.")

    print(f"[load:planner] files={len(files)} samples={len(samples)} "
          f"skipped_malformed={skipped} "
          f"skipped_system_filter={skipped_by_system_filter} "
          f"skipped_holdout={skipped_by_holdout} "
          f"holdout={sorted(holdout_set) if holdout_set else '-'}")
    return samples


def train_valid_split(samples, valid_ratio, seed, tag=""):
    rng = random.Random(seed)
    indices = list(range(len(samples)))
    rng.shuffle(indices)
    n_valid = max(1, int(len(samples) * valid_ratio)) \
        if len(samples) > 1 and valid_ratio > 0 else 0
    valid_idx = set(indices[:n_valid])
    train_samples = [samples[i] for i in range(len(samples)) if i not in valid_idx]
    valid_samples = [samples[i] for i in range(len(samples)) if i in valid_idx]
    if not train_samples:
        train_samples, valid_samples = valid_samples, []
    print(f"[split{':'+tag if tag else ''}] "
          f"train={len(train_samples)} valid={len(valid_samples)}")
    return train_samples, valid_samples


# =============================================================
# Model
# =============================================================
def build_model_and_tokenizer(args):
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if args.bf16 and torch.cuda.is_available() else (
        torch.float16 if args.fp16 and torch.cuda.is_available() else torch.float32)

    model_kwargs = dict(torch_dtype=dtype, device_map={"": 0})
    if args.use_flash_attn and torch.cuda.is_available():
        try:
            model_kwargs["attn_implementation"] = "flash_attention_2"
            print("[model] using flash_attention_2")
        except Exception as e:
            print(f"[model] flash_attention_2 unavailable: {e}")

    model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)

    planner_peft = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules, bias="none")

    # Resume from a previously saved planner adapter if provided.
    # If the resume dir contains a "planner" subdir, prefer that.
    resume_planner = ""
    if args.resume_lora_path:
        candidate_p = os.path.join(args.resume_lora_path, ADAPTER_PLANNER)
        if os.path.isdir(candidate_p):
            resume_planner = candidate_p
        else:
            resume_planner = args.resume_lora_path

    if resume_planner:
        model = PeftModel.from_pretrained(
            model, resume_planner,
            adapter_name=ADAPTER_PLANNER, is_trainable=True)
        print(f"[model] resumed planner LoRA from: {resume_planner}")
    else:
        model = get_peft_model(model, planner_peft, adapter_name=ADAPTER_PLANNER)
        print(f"[model] created new LoRA adapter: '{ADAPTER_PLANNER}'")

    model.config.use_cache = False

    # Ensure planner LoRA params are trainable
    for n, p in model.named_parameters():
        if "lora_" in n and ADAPTER_PLANNER in n:
            p.requires_grad = True

    planner_params = sum(p.numel() for n, p in model.named_parameters()
                         if "lora_" in n and ADAPTER_PLANNER in n and p.requires_grad)
    print(f"[model] trainable LoRA params — planner: {planner_params:,}")

    return model, tokenizer


def _activate_adapter(model, name: str):
    try:
        model.set_adapter(name)
    except Exception:
        if hasattr(model, "base_model"):
            model.base_model.set_adapter(name)
        else:
            raise


# =============================================================
# Offline evaluation (valid loss + sample generation)
# =============================================================

def evaluate_loss(model, loader, device, tokenizer, adapter_name: str,
                   num_print_samples=3, max_new_tokens=128, tag=""):
    if loader is None:
        return {"loss": None, "ppl": None}
    model.eval()
    _activate_adapter(model, adapter_name)

    total_loss, total_steps, printed = 0.0, 0, 0
    with torch.no_grad():
        for batch in loader:
            samples = batch.pop("samples", None)
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            total_loss += outputs.loss.item()
            total_steps += 1

            if samples is not None and printed < num_print_samples:
                for sample in samples:
                    if printed >= num_print_samples:
                        break
                    enc = tokenizer(sample.prompt, return_tensors="pt",
                                     truncation=True,
                                     max_length=loader.collate_fn.max_length,
                                     add_special_tokens=False)
                    enc = {k: v.to(device) for k, v in enc.items()}
                    gen_ids = model.generate(
                        **enc, max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id)
                    pred = tokenizer.decode(
                        gen_ids[0][enc["input_ids"].shape[1]:],
                        skip_special_tokens=True)
                    print("\n" + "=" * 100)
                    print(f"[VALID SAMPLE {printed} — {tag}]")
                    print("[PROMPT]"); print(sample.prompt)
                    print("\n[GOLD]"); print(sample.response)
                    print("\n[PRED]"); print(pred)
                    print("=" * 100)
                    printed += 1

    if total_steps == 0:
        return {"loss": None, "ppl": None}
    avg = total_loss / total_steps
    try:
        ppl = math.exp(avg)
    except OverflowError:
        ppl = float("inf")
    return {"loss": avg, "ppl": ppl}


# =============================================================
# Online evaluation
# =============================================================

_STOPWORDS = {"the", "a", "an", "to", "into", "in", "at", "on", "from",
              "and", "for", "of", "is", "it", "with", "item", "held"}


def _state_fingerprint(state) -> str:
    try:
        parts = []
        for i, p in enumerate(state.players):
            held = p.held_object.name if p.held_object else "-"
            parts.append(f"P{i}:{p.position}:{p.orientation}:{held}")
        objs = getattr(state, "objects", None)
        if isinstance(objs, dict):
            for pos in sorted(objs.keys(),
                               key=lambda x: (x[0], x[1]) if isinstance(x, tuple) else str(x)):
                o = objs[pos]
                parts.append(f"O{pos}:{getattr(o, 'name', str(o))}")
        elif isinstance(objs, (list, tuple)):
            for o in objs:
                pos = getattr(o, "position", None)
                parts.append(f"O{pos}:{getattr(o, 'name', str(o))}")
        return "|".join(parts)
    except Exception:
        try:
            return str(state)
        except Exception:
            return ""


def _render_map(env) -> str:
    try:
        return env.mdp.state_string(env.state).replace("ø", "o")
    except Exception:
        return "(map unavailable)"


def _action_to_char(Action, a) -> str:
    try:
        return Action.to_char(a)
    except Exception:
        return str(a)


def _tokenize_subgoal(s: str) -> set:
    s = (s or "").lower()
    s = s.replace("_", " ")
    tokens = re.findall(r"[a-z0-9]+", s)
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 1}


def _subgoal_similarity(a: str, b: str) -> float:
    ta, tb = _tokenize_subgoal(a), _tokenize_subgoal(b)
    if not ta or not tb:
        return 0.0
    inter = ta & tb
    union = ta | tb
    return len(inter) / len(union)


# =============================================================
# Slot-based subgoal matching
# =============================================================

_PROC_VERBS = {"bake", "cook", "cut", "stir", "blend", "chop"}


def _norm_sg(s: str) -> str:
    """Normalize subgoal text for matching only."""
    return re.sub(r"\s+", " ", (s or "").strip().rstrip(".")).lower()


def _norm_arg(x: str) -> str:
    """Strip trailing _N indices like 'tomato_1' -> 'tomato'."""
    x = (x or "").strip().lower()
    return re.sub(r"_\d+$", "", x)


def parse_subgoal(sg: str):
    """
    Parse a subgoal sentence into (kind, slots_dict).
    Returns None if the sentence does not match any known template.
    """
    s = _norm_sg(sg)
    if not s:
        return None

    # Wait variants
    if s.startswith("wait") or s.startswith("waits"):
        m = re.match(r"wait for (assistant|chef) to (.+)$", s)
        if m:
            return ("wait_other", {"who": m.group(1), "what": m.group(2)})
        m = re.match(r"wait for (.+?) to finish (\w+)", s)
        if m:
            return ("wait_proc",
                    {"target": _norm_arg(m.group(1)), "verb": m.group(2)})
        if "deliver" in s or "until" in s:
            return ("wait_terminal", {})
        return ("wait", {})

    # 2-action chunks (more specific patterns first)
    m = re.match(r"pick up (.+?) from (.+?) and put it into (.+)$", s)
    if m:
        return ("pickup_put",
                {"item": _norm_arg(m.group(1)),
                 "src": _norm_arg(m.group(2)),
                 "ut": _norm_arg(m.group(3))})

    m = re.match(r"pick up (.+?) from (.+?) and deliver it$", s)
    if m:
        return ("pickup_deliver",
                {"item": _norm_arg(m.group(1)),
                 "src": _norm_arg(m.group(2))})

    m = re.match(r"pick up (.+?) from (.+?) and place it on the counter$", s)
    if m:
        return ("pickup_place",
                {"item": _norm_arg(m.group(1)),
                 "src": _norm_arg(m.group(2))})

    m = re.match(r"pick up (.+?) from (.+?) and fill it with food from (.+)$", s)
    if m:
        return ("pickup_fill",
                {"item": _norm_arg(m.group(1)),
                 "src": _norm_arg(m.group(2)),
                 "ut": _norm_arg(m.group(3))})

    # 1-action chunks
    m = re.match(r"pick up (.+?) from (.+)$", s)
    if m:
        return ("pickup",
                {"item": _norm_arg(m.group(1)),
                 "src": _norm_arg(m.group(2))})

    if s == "place the held item on the counter":
        return ("place_counter", {})

    if s == "deliver the prepared item":
        return ("deliver", {})

    m = re.match(r"put the held item into (.+)$", s)
    if m:
        return ("put", {"ut": _norm_arg(m.group(1))})

    m = re.match(r"fill the held dish with food from (.+)$", s)
    if m:
        return ("fill", {"ut": _norm_arg(m.group(1))})

    m = re.match(r"(bake|cook|cut|stir|blend|chop) the item in (.+)$", s)
    if m:
        return ("process",
                {"verb": m.group(1), "ut": _norm_arg(m.group(2))})

    return None


def _slot_match_score(gen_sg: str, ref_sg: str) -> float:
    """
    Returns:
        -1.0 : either side failed to parse (caller should fall back to Jaccard)
         0.0 : kinds differ -> no match
         (0, 1] : same kind, fraction of slots that match
    """
    g = parse_subgoal(gen_sg)
    r = parse_subgoal(ref_sg)
    if g is None or r is None:
        return -1.0

    if g[0] != r[0]:
        return 0.0

    g_slots, r_slots = g[1], r[1]
    if not r_slots:
        return 1.0  # kind-only matches: place_counter, deliver, wait_terminal, ...

    matches = sum(1 for k in r_slots if g_slots.get(k) == r_slots[k])
    return matches / len(r_slots)


def _resolve_reference_path(reference_dir: str, recipe_stem: str) -> Optional[str]:
    for sfx in ["_ref.txt", ".txt"]:
        p = os.path.join(reference_dir, f"{recipe_stem}{sfx}")
        if os.path.exists(p):
            return p
    return None


def _load_reference_plan(path: str) -> Dict[str, List[str]]:
    import ast
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    try:
        obj = json.loads(raw)
    except Exception:
        obj = ast.literal_eval(raw)

    if isinstance(obj, dict):
        if "agent_0" in obj or "agent_1" in obj:
            return {
                "agent_0": list(obj.get("agent_0", [])),
                "agent_1": list(obj.get("agent_1", [])),
            }
        ref_keys = sorted(k for k in obj if str(k).startswith("reference_"))
        if ref_keys:
            inner = obj[ref_keys[0]]
            return {
                "agent_0": list(inner.get("agent_0", [])),
                "agent_1": list(inner.get("agent_1", [])),
            }
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        return {
            "agent_0": list(obj[0].get("agent_0", [])),
            "agent_1": list(obj[0].get("agent_1", [])),
        }
    raise ValueError(f"Unrecognized reference plan format at {path}")


def _build_chunk_catalog(plan: List[str], agent_name: str, chunk_size: int = 3):
    from collect_dataset import chunk_reference_plan, chunk_to_subgoal

    chunks = chunk_reference_plan(plan, chunk_size=chunk_size)
    cursor = 0
    catalog = []
    for i, chunk in enumerate(chunks):
        sg = chunk_to_subgoal(chunk, plan, cursor, agent_name)
        catalog.append({
            "idx": i,
            "chunk": list(chunk),
            "subgoal": sg,
            "consumed": False,
        })
        cursor += len(chunk)
    return catalog


def _select_best_chunk(generated_subgoal, catalog,
                       slot_threshold=0.66,
                       jaccard_threshold=0.3):
    """
    Slot-based matching first; fall back to Jaccard only when both sides
    fail to parse. Slot match must be >= slot_threshold (default 2/3).
    Jaccard fallback uses the original threshold.
    """
    best_idx, best_score, best_entry = None, 0.0, None
    used_slot = False  # whether any catalog entry produced a slot score

    for entry in catalog:
        if entry["consumed"]:
            continue
        slot_score = _slot_match_score(generated_subgoal, entry["subgoal"])

        if slot_score >= 0:
            # at least one side could be parsed -> prefer slot scoring
            used_slot = True
            if slot_score > best_score:
                best_score = slot_score
                best_idx = entry["idx"]
                best_entry = entry
        elif not used_slot:
            # only fall back to Jaccard if no slot match has been seen yet
            sim = _subgoal_similarity(generated_subgoal, entry["subgoal"])
            if sim > best_score:
                best_score = sim
                best_idx = entry["idx"]
                best_entry = entry

    threshold = slot_threshold if used_slot else jaccard_threshold
    if best_entry is None or best_score < threshold:
        return None, best_score, None
    return best_idx, best_score, best_entry


def _try_import_eval_runtime():
    try:
        from overcooked_ai_py.mdp.actions import Action
    except Exception as e:
        raise RuntimeError(f"overcooked_ai_py import failed: {e}")
    try:
        from collect_dataset import (
            make_env, make_agents, list_orders,
        )
    except Exception as e:
        raise RuntimeError(f"collect_dataset.py import failed: {e}")
    return {
        "Action": Action,
        "make_env": make_env,
        "make_agents": make_agents,
        "list_orders": list_orders,
    }


@torch.no_grad()
def _generate_with_adapter(model, tokenizer, prompt: str, adapter_name: str,
                            max_new_tokens: int = 96) -> str:
    _activate_adapter(model, adapter_name)
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt",
                     truncation=True, max_length=4096,
                     add_special_tokens=False).to(device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    text = tokenizer.decode(out[0][enc["input_ids"].shape[1]:],
                             skip_special_tokens=True).strip()
    return text


def _extract_first_meaningful_line(text: str) -> str:
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith(("subgoal:", "my subgoal:", "next subgoal:")):
            return line.split(":", 1)[1].strip()
        return line
    return text


def run_online_eval(
    model, tokenizer,
    recipes: List[str],
    layout: str,
    prompt_module: str,
    recipe_dir: str,
    reference_dir: str,
    horizon: int = 200,
    episodes_per_recipe: int = 1,
    chunk_size: int = 3,
    chunk_max_steps: int = 50,
    match_threshold: float = 0.3,
    slot_threshold: float = 0.66,
    stall_limit: int = 10,
    verbose: bool = True,
    max_new_tokens: int = 96,
) -> Dict[str, Any]:
    """Run rollouts using the planner adapter only.

    The coordinator adapter is not used here — shared_ctx is always empty.
    """
    print(f"\n{'='*70}")
    print(f"  [eval-online] Rollout on {len(recipes)} recipes, "
          f"{episodes_per_recipe} ep/recipe, horizon={horizon}")
    print(f"  match_threshold={match_threshold}  "
          f"chunk_size={chunk_size}  stall_limit={stall_limit}")
    print(f"{'='*70}")

    runtime = _try_import_eval_runtime()
    Action = runtime["Action"]
    make_env = runtime["make_env"]
    make_agents = runtime["make_agents"]
    list_orders = runtime["list_orders"]

    chef_builder, assistant_builder = load_prompt_builders(prompt_module)

    prompt_root = os.path.dirname(recipe_dir.rstrip("/")) if recipe_dir else "prompts"
    all_orders = list_orders(prompt_root)
    stem_to_order = {o["recipe_stem"]: o["order_name"] for o in all_orders}

    was_train_mode = model.training
    model.eval()

    per_recipe: Dict[str, Dict[str, Any]] = {}

    for recipe_stem in recipes:
        order_name = stem_to_order.get(recipe_stem) or _normalize_order_key(recipe_stem)
        recipe_text = load_recipe_text(recipe_dir, order_name)

        ref_path = _resolve_reference_path(reference_dir, recipe_stem)
        if ref_path is None:
            print(f"  WARN: No reference plan found for {recipe_stem} in {reference_dir}")
            per_recipe[recipe_stem] = {
                "success": 0, "total": episodes_per_recipe, "rate": 0.0,
                "episodes": [], "error": "no reference plan",
            }
            continue

        try:
            plan_dict = _load_reference_plan(ref_path)
        except Exception as e:
            print(f"  WARN: Failed to parse {ref_path}: {e}")
            per_recipe[recipe_stem] = {
                "success": 0, "total": episodes_per_recipe, "rate": 0.0,
                "episodes": [], "error": f"parse fail: {e}",
            }
            continue

        successes = 0
        episode_logs = []

        for ep in range(episodes_per_recipe):
            try:
                mdp, env = make_env(layout, horizon, order_name)
                agents = make_agents(mdp, layout)
                for ag in agents:
                    ag.order = order_name
                agents[0].load_recipe(prompt_root)
                agents[0].build_utensil_lists(env.state)

                catalogs = [
                    _build_chunk_catalog(plan_dict["agent_0"], "Chef", chunk_size),
                    _build_chunk_catalog(plan_dict["agent_1"], "Assistant", chunk_size),
                ]
                if verbose:
                    for idx in range(2):
                        print(f"  [{agents[idx].name}] {len(catalogs[idx])} chunks:")
                        for e in catalogs[idx]:
                            print(f"    #{e['idx']}: {e['chunk']} -> \"{e['subgoal']}\"")

                action_queues: List[list] = [[], []]
                current_ml: List[Optional[str]] = [None, None]
                steps_on_action: List[int] = [0, 0]
                wait_remaining: List[int] = [0, 0]
                subgoal_count: List[int] = [0, 0]
                subgoal_matches = [0, 0]
                subgoal_attempts = [0, 0]
                consumed_chunks = [0, 0]

                total_reward = 0.0
                success = False
                steps_used = horizon
                stall_count = 0
                prev_fingerprint = _state_fingerprint(env.state)

                episode_log = {
                    "recipe": recipe_stem, "episode": ep,
                    "subgoal_log": [[], []],
                    "actions": [[], []],
                    "reason": "",
                }

                for t in range(horizon):
                    if verbose:
                        print(f"\n{'-' * 70}")
                        print(f"[{recipe_stem}] turn t={t}")
                        print(_render_map(env))

                    joint = [Action.STAY, Action.STAY]
                    parm = [None, None]
                    turn_events = []

                    # Decide which agents need a new subgoal generated this turn
                    needs_sgen = []
                    for idx in range(2):
                        if (not action_queues[idx]
                                and current_ml[idx] is None
                                and not all(e["consumed"] for e in catalogs[idx])):
                            needs_sgen.append(idx)

                    for idx in range(2):
                        ag = agents[idx]
                        agent_name = ag.name

                        if idx not in needs_sgen:
                            continue

                        if all(e["consumed"] for e in catalogs[idx]):
                            turn_events.append(
                                f"  [{agent_name}] (all chunks consumed, idling)")
                            continue

                        # Planner-only: no coordinator, shared_ctx is empty
                        shared_ctx_for_this = ""

                        state_text = ag.generate_state_text(env.state)

                        if agent_name == "Chef":
                            prompt = chef_builder(
                                name=agent_name, shared_ctx=shared_ctx_for_this,
                                recipe_info=recipe_text,
                                state_text=state_text,
                            ).strip()
                        else:
                            prompt = assistant_builder(
                                name=agent_name, shared_ctx=shared_ctx_for_this,
                                state_text=state_text,
                            ).strip()

                        raw = _generate_with_adapter(
                            model, tokenizer, prompt,
                            adapter_name=ADAPTER_PLANNER,
                            max_new_tokens=max_new_tokens)
                        gen_sg = _extract_first_meaningful_line(raw)
                        subgoal_count[idx] += 1
                        subgoal_attempts[idx] += 1
                        best_idx, best_sim, best_entry = _select_best_chunk(
                            gen_sg, catalogs[idx],
                            slot_threshold=slot_threshold,
                            jaccard_threshold=match_threshold,
                        )

                        if best_entry is None:
                            action_queues[idx] = ["wait(1)"]
                            episode_log["subgoal_log"][idx].append({
                                "t": t, "generated": gen_sg,
                                "matched_idx": None, "matched_ref": None,
                                "sim": round(best_sim, 3),
                            })
                            turn_events.append(
                                f"  [{agent_name}] SG: \"{gen_sg[:90]}\"")
                            turn_events.append(
                                f"    -> NO MATCH (best sim={best_sim:.2f})  "
                                f"-> enqueue [wait(1)]")
                        else:
                            action_queues[idx] = list(best_entry["chunk"])
                            best_entry["consumed"] = True
                            subgoal_matches[idx] += 1
                            consumed_chunks[idx] += 1
                            episode_log["subgoal_log"][idx].append({
                                "t": t, "generated": gen_sg,
                                "matched_idx": best_idx,
                                "matched_ref": best_entry["subgoal"],
                                "sim": round(best_sim, 3),
                            })
                            turn_events.append(
                                f"  [{agent_name}] SG: \"{gen_sg[:90]}\"")
                            turn_events.append(
                                f"    -> matched #{best_idx} "
                                f"sim={best_sim:.2f} "
                                f"ref=\"{best_entry['subgoal'][:60]}\"")
                            turn_events.append(
                                f"    -> enqueue {best_entry['chunk']}")

                    # Pop the next mid-level action from each agent's queue and
                    # convert it to a low-level action.
                    for idx in range(2):
                        ag = agents[idx]
                        agent_name = ag.name

                        if current_ml[idx] is None and action_queues[idx]:
                            current_ml[idx] = action_queues[idx].pop(0)
                            steps_on_action[idx] = 0
                            if "wait" in current_ml[idx]:
                                wait_remaining[idx] = ag.parse_wait_time(current_ml[idx])
                            episode_log["actions"][idx].append(current_ml[idx])
                            turn_events.append(
                                f"  [{agent_name}] exec: {current_ml[idx]}  "
                                f"(queue left: {len(action_queues[idx])})")

                        ml = current_ml[idx]
                        if ml is None:
                            continue

                        if "wait" in ml:
                            joint[idx] = Action.STAY
                        else:
                            a, p = ag.choose_low_level_action(env.state, ml)
                            joint[idx] = a
                            parm[idx] = p

                    if verbose and turn_events:
                        for line in turn_events:
                            print(line)
                        c0 = _action_to_char(Action, joint[0])
                        c1 = _action_to_char(Action, joint[1])
                        print(f"  joint_action: P0={c0}  P1={c1}  params={parm}")

                    step_ret = env.step(joint, parm)
                    if isinstance(step_ret, tuple) and len(step_ret) >= 3:
                        _next_state = step_ret[0]
                        reward = step_ret[1]
                        done_flag = step_ret[2]
                    else:
                        reward, done_flag = 0.0, False

                    try:
                        total_reward += float(reward) if reward is not None else 0.0
                    except Exception:
                        pass

                    if verbose and reward and reward != 0:
                        print(f"  [env] reward={reward}  total={total_reward}")

                    if total_reward > 0:
                        success = True
                        steps_used = t + 1
                        if verbose:
                            print(f"  SUCCESS at t={t} reward={total_reward}")
                        break

                    # Stall detection: identical state fingerprint for too long
                    cur_fp = _state_fingerprint(env.state)
                    if cur_fp == prev_fingerprint:
                        stall_count += 1
                    else:
                        stall_count = 0
                        prev_fingerprint = cur_fp

                    if stall_count >= stall_limit:
                        if verbose:
                            print(f"  STALL: state unchanged for "
                                  f"{stall_count} steps -> abort episode")
                        episode_log["reason"] = "stalled"
                        steps_used = t + 1
                        break

                    # Bookkeeping: clear completed / timed-out mid-level actions
                    for idx in range(2):
                        ag = agents[idx]
                        ml = current_ml[idx]
                        if ml is None:
                            continue
                        steps_on_action[idx] += 1

                        if "wait" in ml:
                            wait_remaining[idx] -= 1
                            if wait_remaining[idx] <= 0:
                                current_ml[idx] = None
                            continue

                        if ag.check_done(env.state, ml):
                            agents[1 - idx].teammate_ml_actions.append({
                                "timestamp": env.state.timestep, "action": ml,
                            })
                            current_ml[idx] = None
                            if verbose:
                                print(f"  [{ag.name}] completed: {ml}")
                        elif steps_on_action[idx] >= chunk_max_steps:
                            current_ml[idx] = None
                            action_queues[idx] = []
                            if verbose:
                                print(f"  [{ag.name}] timeout on: {ml}")

                    if done_flag:
                        steps_used = t + 1
                        break

                if not episode_log.get("reason"):
                    episode_log["reason"] = "delivered" if success else (
                        "horizon_timeout" if not done_flag else "env_done_no_reward")
                if success:
                    successes += 1

                match_rates = [
                    (subgoal_matches[i] / subgoal_attempts[i]) if subgoal_attempts[i] else 0.0
                    for i in range(2)
                ]

                episode_log.update({
                    "success": success,
                    "reward": total_reward,
                    "steps": steps_used,
                    "subgoal_match_rate_chef": match_rates[0],
                    "subgoal_match_rate_asst": match_rates[1],
                    "chunks_consumed_chef": consumed_chunks[0],
                    "chunks_consumed_asst": consumed_chunks[1],
                    "chunks_total_chef": len(catalogs[0]),
                    "chunks_total_asst": len(catalogs[1]),
                })
                episode_logs.append(episode_log)

                print(f"  [{recipe_stem}] ep{ep}: "
                      f"{'SUCCESS' if success else 'FAIL'} "
                      f"reward={total_reward:.1f} steps={steps_used} "
                      f"sg_match chef={match_rates[0]:.1%} asst={match_rates[1]:.1%} "
                      f"chunks={consumed_chunks[0]}/{len(catalogs[0])}, "
                      f"{consumed_chunks[1]}/{len(catalogs[1])}")

            except Exception as e:
                print(f"  [{recipe_stem}] ep{ep}: ERROR {e}")
                traceback.print_exc()
                episode_logs.append({
                    "recipe": recipe_stem, "episode": ep,
                    "success": False, "reward": 0.0, "error": str(e),
                })

        per_recipe[recipe_stem] = {
            "success": successes,
            "total": episodes_per_recipe,
            "rate": successes / max(1, episodes_per_recipe),
            "episodes": episode_logs,
        }

    if was_train_mode:
        model.train()

    overall_success = sum(v["success"] for v in per_recipe.values())
    overall_total = sum(v["total"] for v in per_recipe.values())
    overall_rate = overall_success / max(1, overall_total)

    match_sums, match_counts = 0, 0
    for v in per_recipe.values():
        for e in v.get("episodes", []):
            if "subgoal_match_rate_chef" in e:
                match_sums += e["subgoal_match_rate_chef"] + e["subgoal_match_rate_asst"]
                match_counts += 2
    overall_match_rate = match_sums / match_counts if match_counts else 0.0

    print(f"\n[eval-online] Overall success: "
          f"{overall_success}/{overall_total} = {overall_rate:.2%}")
    print(f"[eval-online] Overall subgoal match rate: {overall_match_rate:.2%}")
    for rs, v in per_recipe.items():
        print(f"  - {rs}: {v['success']}/{v['total']} = {v['rate']:.2%}")

    return {
        "per_recipe": per_recipe,
        "overall_success": overall_success,
        "overall_total": overall_total,
        "overall_rate": overall_rate,
        "overall_match_rate": overall_match_rate,
    }


# =============================================================
# Training utilities
# =============================================================

def save_training_args(args, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)


def _save_adapter(model, out_dir: str, adapter_name: str, tokenizer=None):
    os.makedirs(out_dir, exist_ok=True)
    _activate_adapter(model, adapter_name)
    try:
        model.save_pretrained(out_dir, selected_adapters=[adapter_name])
    except TypeError:
        model.save_pretrained(out_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)


def _forward_backward(model, batch, device, args, scaler):
    batch = {k: v.to(device) for k, v in batch.items()}
    use_autocast = (args.fp16 or args.bf16) and torch.cuda.is_available()
    autocast_dtype = torch.float16 if args.fp16 else torch.bfloat16
    with torch.autocast(device_type="cuda", dtype=autocast_dtype,
                         enabled=use_autocast):
        outputs = model(**batch)
        loss = outputs.loss / args.grad_accum_steps

    if scaler.is_enabled():
        scaler.scale(loss).backward()
    else:
        loss.backward()

    return float(loss.item()) * args.grad_accum_steps


# =============================================================
# Unified eval + save (called from both epoch end and step trigger)
# =============================================================

def _run_eval_and_save(
    model, tokenizer, args,
    planner_valid_loader,
    train_loss_planner,
    epoch, global_step, scheduler,
    best_valid_loss_planner, best_online_rate,
    wb_logger, tag: str,
):
    """Validation + online eval + wandb log + checkpoint save.

    `tag` is either 'epoch' or 'step'; it controls the checkpoint directory name.
    Returns updated best_* values.
    """
    device = next(model.parameters()).device

    # ── validation loss ──
    valid_metrics_planner = evaluate_loss(
        model, planner_valid_loader, device, tokenizer,
        adapter_name=ADAPTER_PLANNER,
        num_print_samples=2, max_new_tokens=64, tag="planner")
    if valid_metrics_planner["loss"] is not None:
        print(f"[{tag} {epoch}@{global_step}] valid_loss_planner="
              f"{valid_metrics_planner['loss']:.4f} "
              f"valid_ppl_planner={valid_metrics_planner['ppl']:.4f}")

    # ── online eval ──
    online_metrics = None
    do_online = (
        args.eval_every > 0
        and ((tag == "step")
            or (tag == "epoch" and (epoch % args.eval_every == 0
                                    or epoch == args.epochs)))
    )
    if do_online:
        prev_use_cache = model.config.use_cache
        model.config.use_cache = True
        try:
            online_metrics = {"seen": None, "unseen": None}
            if args.eval_seen_recipes:
                print(f"\n[eval-online] SEEN recipes "
                      f"({tag} {epoch}@{global_step})")
                online_metrics["seen"] = run_online_eval(
                    model=model, tokenizer=tokenizer,
                    recipes=list(args.eval_seen_recipes),
                    layout=args.eval_layout, prompt_module=args.prompt_module,
                    recipe_dir=args.recipe_dir,
                    reference_dir=args.reference_dir,
                    horizon=args.eval_horizon,
                    episodes_per_recipe=args.eval_episodes,
                    chunk_size=args.eval_chunk_size,
                    chunk_max_steps=args.eval_chunk_max_steps,
                    match_threshold=args.eval_match_threshold,
                    slot_threshold=args.eval_slot_threshold,
                    stall_limit=args.eval_stall_limit,
                    verbose=args.eval_verbose,
                    max_new_tokens=args.eval_max_new_tokens,
                )
            if args.eval_unseen_recipes:
                # Unseen recipes live under a separate test/ tree
                test_ref_dir = "prompts/test/reference"
                test_recipe_dir = "prompts/test/recipe"
                print(f"\n[eval-online] UNSEEN recipes "
                      f"({tag} {epoch}@{global_step})  ref_dir={test_ref_dir}")
                online_metrics["unseen"] = run_online_eval(
                    model=model, tokenizer=tokenizer,
                    recipes=list(args.eval_unseen_recipes),
                    layout=args.eval_layout, prompt_module=args.prompt_module,
                    recipe_dir=test_recipe_dir, reference_dir=test_ref_dir,
                    horizon=args.eval_horizon,
                    episodes_per_recipe=args.eval_episodes,
                    chunk_size=args.eval_chunk_size,
                    chunk_max_steps=args.eval_chunk_max_steps,
                    match_threshold=args.eval_match_threshold,
                    slot_threshold=args.eval_slot_threshold,
                    stall_limit=args.eval_stall_limit,
                    verbose=args.eval_verbose,
                    max_new_tokens=args.eval_max_new_tokens,
                )
            if online_metrics["seen"] or online_metrics["unseen"]:
                print(f"\n[eval-summary] {tag} {epoch}@{global_step}")
                for key in ("seen", "unseen"):
                    m = online_metrics.get(key)
                    if m is None:
                        continue
                    print(f"  {key:6s}: success={m['overall_rate']:.2%}  "
                          f"match={m.get('overall_match_rate', 0):.2%}  "
                          f"({m['overall_success']}/{m['overall_total']})")
        except Exception as e:
            print(f"[eval-online] FAILED: {e}")
            traceback.print_exc()
            online_metrics = {"error": str(e)}
        finally:
            model.config.use_cache = prev_use_cache

    # ── wandb ──
    wb_log = {
        "epoch": epoch, "global_step": global_step, "eval_tag": tag,
        "train/loss_planner": train_loss_planner,
        "train/lr": scheduler.get_last_lr()[0],
    }
    if valid_metrics_planner.get("loss") is not None:
        wb_log["valid/loss_planner"] = valid_metrics_planner["loss"]
        wb_log["valid/ppl_planner"] = valid_metrics_planner["ppl"]
    if isinstance(online_metrics, dict):
        for key in ("seen", "unseen"):
            m = (online_metrics.get(key)
                 if isinstance(online_metrics.get(key), dict) else None)
            if not m:
                continue
            wb_log[f"eval_{key}/success_rate"] = m.get("overall_rate", 0.0)
            wb_log[f"eval_{key}/match_rate"] = m.get("overall_match_rate", 0.0)
            wb_log[f"eval_{key}/num_success"] = m.get("overall_success", 0)
            wb_log[f"eval_{key}/num_total"] = m.get("overall_total", 0)
            for rs, v in m.get("per_recipe", {}).items():
                safe = rs.replace("/", "_")
                wb_log[f"eval_{key}/per_recipe/{safe}"] = v.get("rate", 0.0)
    wb_logger.log(wb_log, step=global_step)

    # ── save adapter ──
    if tag == "epoch":
        ckpt_root = os.path.join(args.output_dir, f"epoch{epoch}")
    else:
        ckpt_root = os.path.join(args.output_dir, f"step{global_step}")
    _save_adapter(model, os.path.join(ckpt_root, ADAPTER_PLANNER),
                  ADAPTER_PLANNER, tokenizer=tokenizer)

    metrics_record = {
        "epoch": epoch, "global_step": global_step, "tag": tag,
        "train_loss_planner": train_loss_planner,
        "valid_loss_planner": valid_metrics_planner["loss"],
        "valid_ppl_planner": valid_metrics_planner["ppl"],
        "online_eval": online_metrics,
    }
    with open(os.path.join(ckpt_root, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_record, f, indent=2, ensure_ascii=False, default=str)
    log_path = os.path.join(args.output_dir, "metrics_log.jsonl")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(metrics_record, ensure_ascii=False, default=str) + "\n")

    # ── best-checkpoint tracking ──
    cur_valid_planner = (valid_metrics_planner["loss"]
                         if valid_metrics_planner["loss"] is not None
                         else train_loss_planner)
    if cur_valid_planner < best_valid_loss_planner:
        best_valid_loss_planner = cur_valid_planner
        best_dir = os.path.join(args.output_dir, "best_valid", ADAPTER_PLANNER)
        _save_adapter(model, best_dir, ADAPTER_PLANNER, tokenizer=tokenizer)
        print(f"[save] best_valid[planner] updated: {best_dir}")

    unseen = (online_metrics.get("unseen")
              if isinstance(online_metrics, dict) else None)
    if (isinstance(unseen, dict) and "overall_rate" in unseen
            and unseen["overall_rate"] > best_online_rate):
        best_online_rate = unseen["overall_rate"]
        best_root = os.path.join(args.output_dir, "best_online")
        _save_adapter(model, os.path.join(best_root, ADAPTER_PLANNER),
                      ADAPTER_PLANNER, tokenizer=tokenizer)
        with open(os.path.join(best_root, "eval.json"), "w", encoding="utf-8") as f:
            json.dump(online_metrics, f, indent=2, ensure_ascii=False, default=str)
        print(f"[save] best_online updated: {best_root} "
              f"(unseen rate={best_online_rate:.2%})")

    return best_valid_loss_planner, best_online_rate


# =============================================================
# Main
# =============================================================

def main(args):
    set_seed(args.seed)

    holdout_recipes = list(args.holdout_recipes) if args.holdout_recipes else []
    if args.exclude_holdout_from_train:
        print(f"[train] Excluding holdout recipes from training: {holdout_recipes}")
    else:
        holdout_recipes = []

    if not args.eval_seen_recipes:
        picked = _auto_pick_seen_recipes(
            args.recipe_dir, args.eval_unseen_recipes or [], n=3)
        if picked:
            print(f"[eval] auto-selected SEEN recipes: {picked}")
            args.eval_seen_recipes = picked
        else:
            print(f"[eval] could not auto-pick seen recipes from "
                  f"{args.recipe_dir}")
            args.eval_seen_recipes = []

    run_name = args.wandb_run_name or os.path.basename(
        args.output_dir.rstrip("/")) or "sft_run"
    wb_logger = _WandbLogger(
        project=args.wandb_project,
        run_name=run_name,
        config=vars(args),
        enabled=bool(args.wandb_project),
    )

    planner_samples = load_samples(
        data_dir=args.data_dir,
        drop_wait=args.drop_wait,
        only_actor=args.only_actor,
        prompt_module=args.prompt_module,
        recipe_dir=args.recipe_dir,
        system_filter=args.system_filter,
        holdout_recipes=holdout_recipes,
    )
    planner_train, planner_valid = train_valid_split(
        planner_samples, args.valid_ratio, args.seed, tag="planner")

    model, tokenizer = build_model_and_tokenizer(args)
    device = next(model.parameters()).device

    collator = SFTCollator(tokenizer, max_length=args.max_length,
                            train_on_prompt=args.train_on_prompt)

    loader_kwargs = dict(
        collate_fn=collator,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    planner_train_loader = DataLoader(
        SFTDataset(planner_train),
        batch_size=args.batch_size,
        shuffle=True,
        **loader_kwargs,
    )
    planner_valid_loader = (DataLoader(
        SFTDataset(planner_valid),
        batch_size=args.batch_size,
        shuffle=False,
        **loader_kwargs,
    ) if planner_valid else None)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr,
                                   weight_decay=args.weight_decay)

    steps_per_epoch = len(planner_train_loader)
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps,
        num_training_steps=total_steps)
    scaler = torch.cuda.amp.GradScaler(
        enabled=args.fp16 and torch.cuda.is_available())

    os.makedirs(args.output_dir, exist_ok=True)
    save_training_args(args, args.output_dir)

    best_valid_loss_planner = float("inf")
    best_online_rate = -1.0
    global_step = 0

    # ─────────────────────────────────────────────
    # Training loop
    # ─────────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*70}\n[SFT] epoch {epoch}/{args.epochs}\n{'='*70}")
        model.train()
        _activate_adapter(model, ADAPTER_PLANNER)

        running_loss_planner = 0.0
        n_planner_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(planner_train_loader, start=1):
            batch.pop("samples", None)
            loss_p = _forward_backward(model, batch, device, args, scaler)
            running_loss_planner += loss_p
            n_planner_batches += 1

            do_step = (step % args.grad_accum_steps == 0
                        or step == steps_per_epoch)
            if do_step:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                if scaler.is_enabled():
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                # Step-level eval + save trigger
                if (args.eval_every_steps > 0
                        and global_step % args.eval_every_steps == 0):
                    avg_p_so_far = running_loss_planner / max(1, n_planner_batches)

                    print(f"\n[step-trigger] global_step={global_step} "
                          f"-> running eval & save")

                    best_valid_loss_planner, best_online_rate = _run_eval_and_save(
                        model, tokenizer, args,
                        planner_valid_loader,
                        avg_p_so_far,
                        epoch, global_step, scheduler,
                        best_valid_loss_planner, best_online_rate,
                        wb_logger, tag="step",
                    )
                    model.train()
                    _activate_adapter(model, ADAPTER_PLANNER)

            if step % args.log_every == 0:
                avg_p = running_loss_planner / max(1, n_planner_batches)
                cur_lr = scheduler.get_last_lr()[0]
                print(f"[ep{epoch}] step {step}/{steps_per_epoch} "
                      f"loss_planner={avg_p:.4f} lr={cur_lr:.6e}")

        train_loss_planner = running_loss_planner / max(1, n_planner_batches)

        # End-of-epoch eval + save
        print(f"[epoch {epoch}] running eval & save")
        best_valid_loss_planner, best_online_rate = _run_eval_and_save(
            model, tokenizer, args,
            planner_valid_loader,
            train_loss_planner,
            epoch, global_step, scheduler,
            best_valid_loss_planner, best_online_rate,
            wb_logger, tag="epoch",
        )
        model.train()
        _activate_adapter(model, ADAPTER_PLANNER)

    # ─────────────────────────────────────────────
    # Final save after the last epoch
    # ─────────────────────────────────────────────
    final_root = os.path.join(args.output_dir, "final")
    _save_adapter(model, os.path.join(final_root, ADAPTER_PLANNER),
                   ADAPTER_PLANNER, tokenizer=tokenizer)
    print(f"[save] final: {final_root}")

    wb_logger.finish()


# =============================================================
# CLI
# =============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SFT training for the planner LoRA adapter")

    # data
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--resume_lora_path", type=str, default="")
    parser.add_argument("--prompt_module", type=str, default="prompts.prompt")
    parser.add_argument("--recipe_dir", type=str, default="prompts/recipe")
    parser.add_argument("--reference_dir", type=str, default="prompts/reference")
    parser.add_argument("--only_actor", type=str, default="all",
                        choices=["all", "chef", "assistant"])
    parser.add_argument("--system_filter", type=str, default="planner",
                        choices=["planner", "all"])
    parser.add_argument("--drop_wait", action="store_true")
    parser.add_argument("--train_on_prompt", action="store_true")

    # training
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--valid_ratio", type=float, default=0.00)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    # lora
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--target_modules", nargs="+",
                        default=["q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"])

    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")

    # eval
    parser.add_argument("--eval_seen_recipes", nargs="+",
                        default=["1_baked_eggplant",
                                 "4_sliced_beef_and_lentil_stew",
                                 "6_zucchini_lentil_and_mushroom_patty"])
    parser.add_argument("--eval_unseen_recipes", nargs="+",
                        default=DEFAULT_UNSEEN_RECIPES)
    parser.add_argument("--holdout_recipes", nargs="+",
                        default=DEFAULT_UNSEEN_RECIPES)
    parser.add_argument("--exclude_holdout_from_train",
                        action="store_true", default=True)
    parser.add_argument("--no_exclude_holdout",
                        dest="exclude_holdout_from_train",
                        action="store_false")
    parser.add_argument("--eval_every", type=int, default=1,
                        help="Run eval every N epochs. 0 disables.")
    parser.add_argument("--eval_every_steps", type=int, default=0,
                        help="Run eval every N optimizer steps. 0 disables. "
                             "Independent of --eval_every.")
    parser.add_argument("--eval_episodes", type=int, default=1)
    parser.add_argument("--eval_horizon", type=int, default=120)
    parser.add_argument("--eval_layout", type=str, default="new_env")
    parser.add_argument("--eval_chunk_size", type=int, default=3)
    parser.add_argument("--eval_chunk_max_steps", type=int, default=50)
    parser.add_argument("--eval_match_threshold", type=float, default=0.3)
    parser.add_argument("--eval_stall_limit", type=int, default=10)
    parser.add_argument("--eval_max_new_tokens", type=int, default=100)
    parser.add_argument("--eval_verbose", action="store_true", default=True)
    parser.add_argument("--no_eval_verbose", dest="eval_verbose",
                        action="store_false")
    parser.add_argument("--eval_slot_threshold", type=float, default=0.66,
                        help="Slot matching threshold (fraction of slots that "
                             "must match when both sides parse). 0.66 ~= 2/3.")

    # W&B
    parser.add_argument("--wandb_project", type=str, default="collab-overcooked")
    parser.add_argument("--wandb_run_name", type=str, default="planner_only")

    parser.add_argument("--use_flash_attn", action="store_true", default=False)
    parser.add_argument("--no_flash_attn", dest="use_flash_attn", action="store_false")

    args = parser.parse_args()
    main(args)