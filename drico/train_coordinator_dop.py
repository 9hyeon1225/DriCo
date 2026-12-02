"""
train_coordinator_dpo.py — Coordinator critique DPO 학습 (v5 data format).

이 파일은 기존에 정상 작동하던 phase2_train_v5.py를 기반으로,
System1 SFT 단계만 제거한 버전입니다. 학습 관련 로직(토크나이저 설정,
collate, log_p 계산, DPO loss, 옵티마이저 등)은 옛 코드와 동일합니다.

주요 변경:
- DPO/SFT data load: pair["input"] → assemble_critique_prompt(input)
- raw fields → prompt 변환 후 토큰화

CLI 인자명만 leader → coordinator로 변경:
  --coordinator_adapter      (예전 --leader_adapter)
  --out_coordinator          (예전 --out_leader)
  --coordinator_data_dir     (예전 --leader_data_dir)
"""

import os
import sys
import json
import math
import random
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, LoraConfig, get_peft_model, prepare_model_for_kbit_training

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Phase 1 leader prompt (shared_context 생성용) + critique prompt
from prompts.prompt import (
    build_coordinator_prompt,
    build_coordinator_critique_prompt,
)


def assemble_critique_prompt(input_fields: Dict) -> str:
    """DPO pair의 input dict → critique prompt.

    원래 build_critique_dataset_v5.py에 있던 함수를 인라인으로 가져옴
    (그 파일의 다른 무거운 dependency를 피하기 위해).
    """
    return build_coordinator_critique_prompt(
        agent_name=input_fields["agent_name"],
        recipe_info=input_fields["recipe_info"],
        state_text=input_fields["state_text"],
        role_chef=input_fields["role_chef"],
        role_assistant=input_fields["role_assistant"],
        chef_subgoal=input_fields["chef_subgoal"],
        assistant_subgoal=input_fields["assistant_subgoal"],
    )
from torch.utils.data import WeightedRandomSampler
from collections import Counter


def rebalance_pairs(pairs: List[Dict],
                    target_ratios: Dict[str, float],
                    rng: random.Random,
                    total_size: Optional[int] = None) -> List[Dict]:
    """target_ratios에 맞춰 over/undersampling으로 재구성."""
    by_drift = defaultdict(list)
    for p in pairs:
        by_drift[p.get("drift_type", "unknown")].append(p)

    print(f"[rebalance] before: {[(k, len(v)) for k, v in by_drift.items()]}")

    if total_size is None:
        min_needed = min(
            len(by_drift.get(dt, [])) / r
            for dt, r in target_ratios.items()
            if r > 0 and len(by_drift.get(dt, [])) > 0
        )
        total_size = int(min_needed)

    rebalanced = []
    for drift_type, ratio in target_ratios.items():
        n_target = int(total_size * ratio)
        pool = by_drift.get(drift_type, [])
        if not pool:
            print(f"  [warn] no samples for {drift_type}")
            continue
        if n_target <= len(pool):
            picked = rng.sample(pool, n_target)
        else:
            picked = [rng.choice(pool) for _ in range(n_target)]
        rebalanced.extend(picked)

    rng.shuffle(rebalanced)

    after = Counter(p.get("drift_type") for p in rebalanced)
    print(f"[rebalance] after:  {dict(after)} (total={len(rebalanced)})")
    return rebalanced


def build_balanced_sampler(pairs: List[Dict],
                           target_ratios: Dict[str, float] = None,
                           num_samples: Optional[int] = None) -> WeightedRandomSampler:
    """drift_type별로 target ratio에 맞춰 샘플링하는 sampler."""
    if target_ratios is None:
        target_ratios = {
            "approve": 0.4,
            "loop": 0.2,
            "redundancy": 0.2,
            "conflict": 0.2,
        }

    drift_counts = Counter(p.get("drift_type", "unknown") for p in pairs)
    print(f"[sampler] actual drift counts: {dict(drift_counts)}")
    print(f"[sampler] target ratios:       {target_ratios}")

    weights = []
    for p in pairs:
        dt = p.get("drift_type", "unknown")
        target = target_ratios.get(dt, 0.0)
        actual = drift_counts.get(dt, 1)
        if actual == 0 or target == 0:
            weights.append(0.0)
        else:
            weights.append(target / actual)

    if num_samples is None:
        num_samples = len(pairs)

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=num_samples,
        replacement=True,
    )
    return sampler


# =============================================================
# DPO Dataset
# =============================================================

class CritiqueDPODataset(Dataset):
    """v5 leader_dpo_pairs 학습용."""

    def __init__(self, pairs: List[Dict], tokenizer, max_len: int = 2048):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]
        prompt = assemble_critique_prompt(pair["input"])
        chosen = pair["chosen"]
        rejected = pair["rejected"]

        meta = {
            "agent_name": pair["input"].get("agent_name", ""),
            "chef_subgoal": pair["input"].get("chef_subgoal", ""),
            "asst_subgoal": pair["input"].get("assistant_subgoal", ""),
            "drift_type": pair.get("drift_type", ""),
            "kind": pair.get("kind", ""),
            "source": pair.get("source", ""),
            "level": pair.get("level"),
            "gt_chef_ref": pair.get("gt", {}).get("chef_ref", ""),
            "gt_asst_ref": pair.get("gt", {}).get("asst_ref", ""),
            "is_chef_correct": pair.get("gt", {}).get("is_chef_sg_correct"),
            "is_asst_correct": pair.get("gt", {}).get("is_asst_sg_correct"),
        }

        return {
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "meta": meta,
        }


def dpo_collate_fn(batch, tokenizer, max_len=2048):
    """DPO batch에서 chosen/rejected 각각 토큰화."""
    prompts = [b["prompt"] for b in batch]
    chosens = [b["chosen"] for b in batch]
    rejecteds = [b["rejected"] for b in batch]
    metas = [b["meta"] for b in batch]

    chosen_full = [p + "\n\n" + c for p, c in zip(prompts, chosens)]
    chosen_enc = tokenizer(chosen_full, padding=True, truncation=True,
                           max_length=max_len, return_tensors="pt")

    rejected_full = [p + "\n\n" + r for p, r in zip(prompts, rejecteds)]
    rejected_enc = tokenizer(rejected_full, padding=True, truncation=True,
                             max_length=max_len, return_tensors="pt")

    prompt_enc = tokenizer(prompts, padding=False, truncation=True,
                           max_length=max_len, return_tensors=None)
    prompt_lens = [len(ids) for ids in prompt_enc["input_ids"]]

    return {
        "chosen_input_ids": chosen_enc["input_ids"],
        "chosen_attention_mask": chosen_enc["attention_mask"],
        "rejected_input_ids": rejected_enc["input_ids"],
        "rejected_attention_mask": rejected_enc["attention_mask"],
        "prompt_lens": prompt_lens,
        "metas": metas,
        "chosens": chosens,
        "rejecteds": rejecteds,
        "prompts": prompts,
    }


# =============================================================
# SFT collate (replay path에서 사용)
# =============================================================

def sft_collate_fn(batch, tokenizer, max_len=2048):
    prompts = [b["prompt"] for b in batch]
    responses = [b["response"] for b in batch]

    full_texts = [p + "\n\n" + r for p, r in zip(prompts, responses)]
    full_enc = tokenizer(full_texts, padding=True, truncation=True,
                         max_length=max_len, return_tensors="pt")

    prompt_enc = tokenizer(prompts, padding=False, truncation=True,
                           max_length=max_len)
    prompt_lens = [len(ids) for ids in prompt_enc["input_ids"]]

    labels = full_enc["input_ids"].clone()
    for i, plen in enumerate(prompt_lens):
        labels[i, :plen] = -100
    labels[full_enc["attention_mask"] == 0] = -100

    return {
        "input_ids": full_enc["input_ids"],
        "attention_mask": full_enc["attention_mask"],
        "labels": labels,
    }


# =============================================================
# Leader Replay Dataset (Phase 1 능력 보존용)
# =============================================================

class LeaderReplayDataset(Dataset):
    """Leader 데이터셋의 shared_context 생성 능력을 SFT로 replay."""

    def __init__(self, leader_entries: List[Dict], tokenizer, max_len: int = 2048):
        self.entries = leader_entries
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]

        state_text = (entry.get("kitchen_text")
                      or entry.get("state_text") or "")
        recipe_info = (entry.get("recipe_text") or entry.get("recipe_info") or "")
        order_name = entry.get("order_name") or entry.get("recipe_stem") or ""
        role_assign = entry.get("role_assignment") or {}
        role_chef = list(role_assign.get("chef", []))
        role_asst = list(role_assign.get("assistant", []))
        chef_subgoal = (entry.get("chef_subgoal"))
        assistant_subgoal = (entry.get("assistant_subgoal"))

        response = (entry.get("shared_context_prose")
                    or entry.get("shared_context")
                    or entry.get("shared_ctx") or "")

        try:
            prompt = build_coordinator_prompt(
                recipe_info=recipe_info,
                order_name=order_name,
                state_text=state_text,
                chef_subgoal=chef_subgoal,
                assistant_subgoal=assistant_subgoal,
                role_chef=role_chef,
                role_assistant=role_asst,
            )
        except TypeError:
            print(f"--------------------")
            prompt = f"Recipe: {recipe_info}\n\nState: {state_text}\n\nGenerate the shared context."

        return {"prompt": prompt, "response": response}


def load_leader_entries_for_replay(leader_data_dir: str, verbose: bool = True) -> List[Dict]:
    """Leader 데이터셋 디렉토리에서 모든 entry 로드 (replay용)."""
    import glob
    paths = sorted(glob.glob(os.path.join(leader_data_dir, "*.json")))
    entries = []
    for p in paths:
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            if verbose:
                print(f"  [warn] {p}: {e}")
            continue
        if not isinstance(data, list):
            data = [data]
        for e in data:
            if not (e.get("kitchen_text") or e.get("state_text")):
                continue
            if not (e.get("shared_context_prose") or e.get("shared_context")):
                continue
            entries.append(e)

    if verbose:
        print(f"[leader_replay] loaded {len(entries)} valid entries from {leader_data_dir}")
    return entries


# =============================================================
# DPO Loss (length-normalized)
# =============================================================

def _compute_logp_batch(
    model,
    input_ids,
    attention_mask,
    prompt_lens,
    length_normalize: bool = True,
):
    """Response 부분의 log probability 계산."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits  # [B, T, V]

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_mask = attention_mask[:, 1:].contiguous().bool()

    log_probs = F.log_softmax(shift_logits, dim=-1)

    gathered = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

    B = input_ids.size(0)
    response_mask = torch.zeros_like(gathered, dtype=torch.bool)
    for i in range(B):
        plen = prompt_lens[i]
        if plen > 0:
            response_mask[i, plen-1:] = True
        else:
            response_mask[i, :] = True

    response_mask = response_mask & shift_mask

    masked_log_probs = gathered * response_mask.float()
    sum_log_probs = masked_log_probs.sum(dim=-1)

    if length_normalize:
        token_counts = response_mask.sum(dim=-1).clamp(min=1).float()
        return sum_log_probs / token_counts
    return sum_log_probs


def dpo_loss(
    policy_chosen_logp,
    policy_rejected_logp,
    ref_chosen_logp,
    ref_rejected_logp,
    beta: float = 0.2,
):
    """DPO loss = -log_sigmoid(beta × (policy_logratio - ref_logratio))"""
    pi_logratios = policy_chosen_logp - policy_rejected_logp
    ref_logratios = ref_chosen_logp - ref_rejected_logp
    logits = beta * (pi_logratios - ref_logratios)

    losses = -F.logsigmoid(logits)
    chosen_reward = beta * (policy_chosen_logp - ref_chosen_logp).detach()
    rejected_reward = beta * (policy_rejected_logp - ref_rejected_logp).detach()

    return losses.mean(), chosen_reward, rejected_reward


# =============================================================
# Training
# =============================================================
def train_leader_dpo(
    base_model_name: str,
    leader_adapter_path: str,
    dpo_data: List[Dict],
    out_dir: str,
    *,
    lr: float = 2e-6,
    beta: float = 0.2,
    batch_size: int = 1,
    grad_accum: int = 8,
    max_steps: int = 200,
    early_stop_margin: float = 0.4,
    length_normalize: bool = True,
    max_len: int = 2048,
    debug_every: int = 50,
    debug_n_samples: int = 2,
    seed: int = 42,
    replay_data: Optional[List[Dict]] = None,
    replay_ratio: float = 0.5,
    replay_lr_scale: float = 0.5,
    save_every: int = 0,
    use_balanced_sampler: bool = False,
    target_ratios: Optional[Dict[str, float]] = None,
):
    """Leader critique DPO 학습 (replay 옵션 포함)."""
    print(f"\n{'='*70}")
    print(f"[LEADER DPO] data={len(dpo_data)}, max_steps={max_steps}")
    if replay_data:
        print(f"  replay enabled: {len(replay_data)} entries, "
              f"ratio={replay_ratio:.0%} replay vs {(1-replay_ratio):.0%} dpo")
    print(f"{'='*70}")

    torch.manual_seed(seed)
    random.seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[load] base model: {base_model_name}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    print(f"[load] policy adapter: {leader_adapter_path}")
    policy = PeftModel.from_pretrained(base_model, leader_adapter_path,
                                        is_trainable=True)
    policy.train()

    print(f"[load] reference adapter (frozen)")
    base_model_ref = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    ref_model = PeftModel.from_pretrained(base_model_ref, leader_adapter_path,
                                           is_trainable=False)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    # Dataset
    dataset = CritiqueDPODataset(dpo_data, tokenizer, max_len=max_len)

    if use_balanced_sampler:
        if target_ratios is None:
            target_ratios = {
                "approve": 0.4,
                "loop": 0.2,
                "redundancy": 0.2,
                "conflict": 0.2,
            }
        num_samples = max_steps * batch_size * max(1, grad_accum) * 2
        sampler = build_balanced_sampler(
            dpo_data,
            target_ratios=target_ratios,
            num_samples=num_samples,
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=lambda b: dpo_collate_fn(b, tokenizer, max_len),
        )
        print(f"  [sampler] balanced sampling enabled: {target_ratios}")
        print(f"  [sampler] num_samples per epoch: {num_samples}")

        verify_indices = list(WeightedRandomSampler(
            weights=sampler.weights,
            num_samples=min(2000, num_samples),
            replacement=True,
        ))
        verify_dist = Counter(dpo_data[i].get("drift_type") for i in verify_indices)
        total_v = sum(verify_dist.values())
        pct = {k: f"{v/total_v:.1%}" for k, v in verify_dist.items()}
        print(f"  [sampler] verified dist (2000 samples): {dict(verify_dist)} → {pct}")
    else:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=lambda b: dpo_collate_fn(b, tokenizer, max_len),
        )

    replay_loader = None
    replay_iter = None
    if replay_data:
        replay_dataset = LeaderReplayDataset(replay_data, tokenizer, max_len=max_len)
        replay_loader = DataLoader(
            replay_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=lambda b: sft_collate_fn(b, tokenizer, max_len),
        )
        replay_iter = iter(replay_loader)
        print(f"  [replay] dataset ready: {len(replay_dataset)} entries")

    optimizer = AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.0,
    )

    def lr_lambda(step):
        warmup = 10
        if step < warmup:
            return step / warmup
        progress = (step - warmup) / max(1, max_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = LambdaLR(optimizer, lr_lambda)

    step = 0
    accum_loss = 0.0
    accum_count = 0
    margin_history = []
    replay_loss_history = []

    rng = random.Random(seed + 1)
    optimizer.zero_grad()

    for batch in loader:
        if step >= max_steps:
            break

        # ─── Replay step (확률적으로 삽입) ───
        if replay_loader is not None and rng.random() < replay_ratio:
            try:
                replay_batch = next(replay_iter)
            except StopIteration:
                replay_iter = iter(replay_loader)
                replay_batch = next(replay_iter)

            device = next(policy.parameters()).device
            r_input_ids = replay_batch["input_ids"].to(device)
            r_attention_mask = replay_batch["attention_mask"].to(device)
            r_labels = replay_batch["labels"].to(device)

            r_outputs = policy(
                input_ids=r_input_ids,
                attention_mask=r_attention_mask,
                labels=r_labels,
            )
            r_loss = r_outputs.loss * replay_lr_scale / grad_accum
            r_loss.backward()
            replay_loss_history.append(r_outputs.loss.item())

        # ─── DPO step ───
        device = next(policy.parameters()).device
        chosen_ids = batch["chosen_input_ids"].to(device)
        chosen_mask = batch["chosen_attention_mask"].to(device)
        rejected_ids = batch["rejected_input_ids"].to(device)
        rejected_mask = batch["rejected_attention_mask"].to(device)
        prompt_lens = batch["prompt_lens"]

        policy_chosen_logp = _compute_logp_batch(
            policy, chosen_ids, chosen_mask, prompt_lens, length_normalize)
        policy_rejected_logp = _compute_logp_batch(
            policy, rejected_ids, rejected_mask, prompt_lens, length_normalize)

        with torch.no_grad():
            ref_chosen_logp = _compute_logp_batch(
                ref_model, chosen_ids, chosen_mask, prompt_lens, length_normalize)
            ref_rejected_logp = _compute_logp_batch(
                ref_model, rejected_ids, rejected_mask, prompt_lens, length_normalize)

        loss, chosen_reward, rejected_reward = dpo_loss(
            policy_chosen_logp, policy_rejected_logp,
            ref_chosen_logp, ref_rejected_logp, beta=beta)

        margin = (chosen_reward - rejected_reward).mean().item()
        margin_history.append(margin)

        loss = loss / grad_accum
        loss.backward()
        accum_loss += loss.item() * grad_accum
        accum_count += 1

        if accum_count % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in policy.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            avg_loss = accum_loss / grad_accum

            if step % 10 == 0 or step < 10:
                avg_margin = sum(margin_history[-grad_accum:]) / max(1, len(margin_history[-grad_accum:]))
                replay_str = ""
                if replay_loss_history:
                    recent_replay = replay_loss_history[-grad_accum*2:]
                    avg_replay = sum(recent_replay) / max(1, len(recent_replay))
                    replay_str = f" replay_loss={avg_replay:.3f}"
                print(f"  [step {step:4d}/{max_steps}] loss={avg_loss:.4f} "
                      f"margin={avg_margin:+.3f}{replay_str} "
                      f"lr={scheduler.get_last_lr()[0]:.2e}")

            if debug_every > 0 and step % debug_every == 0 and step > 0:
                print(f"\n{'─'*70}")
                print(f"  [DEBUG step {step}] {min(debug_n_samples, len(batch['metas']))} sample(s):")
                print(f"{'─'*70}")

                policy.eval()
                with torch.no_grad():
                    for i in range(min(debug_n_samples, chosen_ids.size(0))):
                        meta = batch["metas"][i]
                        chosen_text = batch["chosens"][i]
                        rejected_text = batch["rejecteds"][i]
                        prompt_text = batch["prompts"][i]
                        c_logp = policy_chosen_logp[i].item()
                        r_logp = policy_rejected_logp[i].item()
                        ref_c = ref_chosen_logp[i].item()
                        ref_r = ref_rejected_logp[i].item()

                        gen_input = tokenizer(prompt_text + "\n\n",
                                              return_tensors="pt",
                                              truncation=True,
                                              max_length=max_len-200).to(device)
                        gen_out = policy.generate(
                            **gen_input,
                            max_new_tokens=150,
                            do_sample=False,
                            temperature=1.0,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                        gen_only_ids = gen_out[0][gen_input["input_ids"].size(1):]
                        gen_text = tokenizer.decode(gen_only_ids, skip_special_tokens=True)

                        print(f"\n  ── Sample {i} ──")
                        print(f"  source: {meta['source']}, drift: {meta['drift_type']}, "
                              f"kind: {meta['kind']}, level: {meta['level']}")
                        print(f"  agent_name: {meta['agent_name']}")
                        print(f"  chef_sg:  {meta['chef_subgoal'][:80]}")
                        print(f"  asst_sg:  {meta['asst_subgoal'][:80]}")
                        print(f"  GT chef_ref:  {meta['gt_chef_ref'][:80]}")
                        print(f"  GT asst_ref:  {meta['gt_asst_ref'][:80]}")
                        print(f"  is_chef_correct: {meta['is_chef_correct']}, "
                              f"is_asst_correct: {meta['is_asst_correct']}")
                        print(f"  EXPECTED CHOSEN:")
                        for line in chosen_text.split("\n")[:5]:
                            print(f"    {line[:100]}")
                        print(f"  >>> MODEL GENERATE OUTPUT <<<")
                        for line in gen_text.split("\n")[:5]:
                            print(f"    {line[:100]}")
                        print(f"  policy:  chosen_logp={c_logp:+.3f} rejected_logp={r_logp:+.3f} "
                              f"diff={c_logp-r_logp:+.3f}")
                        print(f"  ref:     chosen_logp={ref_c:+.3f} rejected_logp={ref_r:+.3f} "
                              f"diff={ref_c-ref_r:+.3f}")
                        print(f"  margin:  policy_diff - ref_diff = "
                              f"{(c_logp-r_logp) - (ref_c-ref_r):+.3f}")
                policy.train()
                print(f"{'─'*70}\n")

            if save_every > 0 and step > 0 and step % save_every == 0:
                ckpt_path = Path(out_dir) / f"checkpoint-{step}"
                ckpt_path.mkdir(parents=True, exist_ok=True)
                print(f"\n  [checkpoint] step {step} → {ckpt_path}")
                policy.save_pretrained(str(ckpt_path))
                avg_margin_now = sum(margin_history[-grad_accum:]) / max(1, len(margin_history[-grad_accum:]))
                with open(ckpt_path / "training_state.json", "w") as f:
                    json.dump({
                        "step": step,
                        "margin": avg_margin_now,
                        "loss": avg_loss,
                        "lr": scheduler.get_last_lr()[0],
                    }, f, indent=2)
                print(f"  [checkpoint] saved (margin={avg_margin_now:+.3f})\n")

            if step > 30:
                recent = margin_history[-grad_accum*5:]
                if recent and sum(recent)/len(recent) > early_stop_margin and step > 50:
                    print(f"  [early stop] margin > {early_stop_margin} at step {step}")
                    break

            accum_loss = 0.0
            accum_count = 0
            step += 1

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    print(f"\n[save] policy adapter → {out_path}")
    policy.save_pretrained(str(out_path))

    final_margin = sum(margin_history[-50:]) / max(1, len(margin_history[-50:]))
    print(f"[done] final margin (last 50): {final_margin:+.3f}")

    del policy, ref_model
    torch.cuda.empty_cache()

    return final_margin


# =============================================================
# Main
# =============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True,
                        help="v5_data.json (build_critique_dataset_v5 output)")
    parser.add_argument("--base_model", type=str,
                        default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--coordinator_adapter", type=str, required=True,
                        help="Phase 1 coordinator adapter path")
    parser.add_argument("--out_coordinator", type=str, required=True,
                        help="Output dir for coordinator DPO adapter")

    # DPO hyperparams
    parser.add_argument("--dpo_lr", type=float, default=1e-6)
    parser.add_argument("--dpo_beta", type=float, default=1.0)
    parser.add_argument("--dpo_max_steps", type=int, default=20000)
    parser.add_argument("--dpo_early_stop_margin", type=float, default=0.4)
    parser.add_argument("--dpo_length_normalize", action="store_true", default=True)

    # General
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--max_len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug_every", type=int, default=100)
    parser.add_argument("--debug_n_samples", type=int, default=2)

    # Replay 옵션 (Phase 1 능력 보존)
    parser.add_argument("--coordinator_data_dir", type=str, default="",
                        help="Coordinator 데이터셋 디렉토리. Replay에 사용. 비우면 replay 비활성화.")
    parser.add_argument("--replay_ratio", type=float, default=0.5,
                        help="DPO step마다 replay SFT step 삽입 확률 (0=off, 0.5=절반)")
    parser.add_argument("--replay_lr_scale", type=float, default=0.5,
                        help="Replay SFT loss scale (DPO loss와 비교한 가중치)")

    # Checkpoint 옵션
    parser.add_argument("--save_every", type=int, default=1000,
                        help="N>0이면 매 N step마다 checkpoint 저장 (0=저장 안 함)")

    # Drift balanced sampling
    parser.add_argument("--use_balanced_sampler", action="store_true", default=True,
                        help="DPO 학습 시 drift_type별 균형 샘플링 (4:2:2:2)")
    parser.add_argument("--ratio_approve", type=float, default=0.6)
    parser.add_argument("--ratio_loop", type=float, default=0.1)
    parser.add_argument("--ratio_redundancy", type=float, default=0.1)
    parser.add_argument("--ratio_conflict", type=float, default=0.2)

    args = parser.parse_args()

    # Load data
    print(f"[load] {args.data_path}")
    with open(args.data_path, encoding="utf-8") as f:
        data = json.load(f)

    # 데이터 키 이름은 옛 포맷 그대로 ("leader_dpo_pairs"). 업스트림 데이터 호환성 유지.
    dpo_pairs = data["leader_dpo_pairs"]
    stats = data.get("stats", {})

    print(f"  DPO pairs: {len(dpo_pairs)}")
    print(f"  drift dist: {stats.get('n_dpo_by_drift', {})}")

    # Replay data 로드
    replay_data = None
    if args.coordinator_data_dir and os.path.exists(args.coordinator_data_dir):
        replay_data = load_leader_entries_for_replay(args.coordinator_data_dir, verbose=True)

    target_ratios = None
    if args.use_balanced_sampler:
        target_ratios = {
            "approve": args.ratio_approve,
            "loop": args.ratio_loop,
            "redundancy": args.ratio_redundancy,
            "conflict": args.ratio_conflict,
        }
        s = sum(target_ratios.values())
        if abs(s - 1.0) > 0.01:
            print(f"  [warn] target ratios sum to {s:.3f}, normalizing to 1.0")
            target_ratios = {k: v/s for k, v in target_ratios.items()}

    train_leader_dpo(
        base_model_name=args.base_model,
        leader_adapter_path=args.coordinator_adapter,
        dpo_data=dpo_pairs,
        out_dir=args.out_coordinator,
        lr=args.dpo_lr,
        beta=args.dpo_beta,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_steps=args.dpo_max_steps,
        early_stop_margin=args.dpo_early_stop_margin,
        length_normalize=args.dpo_length_normalize,
        max_len=args.max_len,
        debug_every=args.debug_every,
        debug_n_samples=args.debug_n_samples,
        seed=args.seed,
        replay_data=replay_data,
        replay_ratio=args.replay_ratio,
        replay_lr_scale=args.replay_lr_scale,
        save_every=args.save_every,
        use_balanced_sampler=args.use_balanced_sampler,
        target_ratios=target_ratios,
    )

    print("\n[ALL DONE]")


if __name__ == "__main__":
    main()