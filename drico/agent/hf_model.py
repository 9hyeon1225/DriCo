"""
hf_model.py — HuggingFace model wrapper (with LoRA support) + HFModule.
"""

from __future__ import annotations
import os
from typing import Optional, List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from collab.modules import Module


# ──────────────────────────────────────────────
# HuggingFace model wrapper (LoRA-capable)
# ──────────────────────────────────────────────

class HFModel:
    """Loads a base model. LoRA adapters are attached separately. Multi-GPU
    aware via the `device_map` argument."""

    def __init__(self, model_name_or_path: str, device: str = "auto",
                 max_new_tokens: int = 128, temperature: float = 0.7):
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        dtype = torch.bfloat16
        print(f"  Loading: {model_name_or_path} → device_map={device}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, torch_dtype=dtype, trust_remote_code=True,
            device_map=device)
        # device = the device holding the model's first parameter.
        self.device = next(self.model.parameters()).device
        # Base model is frozen.
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = None) -> str:
        tokens = max_new_tokens or self.max_new_tokens
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            outputs = self.model.generate(
                **inputs, max_new_tokens=tokens, temperature=self.temperature,
                do_sample=self.temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id)
            return self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True).strip()
        except Exception as e:
            print(f"  ⚠️ Generate error: {e}")
            return "wait(1)"

    def add_lora(self, adapter_name: str = "default", r: int = 16, alpha: int = 32,
                 target_modules: list = None, dropout: float = 0.05):
        """Add and activate a LoRA adapter."""
        from peft import LoraConfig, get_peft_model, TaskType
        if target_modules is None:
            target_modules = [
                "q_proj", "v_proj", "k_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ]
        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=r, lora_alpha=alpha, lora_dropout=dropout,
            target_modules=target_modules,
        )
        self.model = get_peft_model(self.model, config, adapter_name=adapter_name)
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(f"  LoRA '{adapter_name}': trainable={trainable:,} / total={total:,} "
              f"({100 * trainable / total:.2f}%)")
        return self

    def set_adapter(self, adapter_name: str):
        """Switch the active LoRA adapter."""
        if hasattr(self.model, 'set_adapter'):
            self.model.set_adapter(adapter_name)

    def save_lora(self, path: str, adapter_name: str = None):
        """Save the LoRA adapter only."""
        os.makedirs(path, exist_ok=True)
        if hasattr(self.model, 'save_pretrained'):
            self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


# ──────────────────────────────────────────────
# HFModule: overrides Module.query() to use HF generation
# ──────────────────────────────────────────────

class HFModule(Module):
    def __init__(self, messages, hf_model: HFModel, retrival_method="recent_k", K=1):
        super().__init__(messages, "hf_local", ".", "", retrival_method, K)
        self.hf_model = hf_model

    def query(self, key=None, proxy=None, stop=None, trace=True, map=None, rethink=False):
        full_prompt = ""
        if self.instruction_head_list:
            full_prompt += self.instruction_head_list[0].get("content", "") + "\n\n"
        for msg in self.dialog_history_list:
            full_prompt += f"[{msg.get('role', '')}]: {msg.get('content', '')}\n"
        if hasattr(self, 'current_user_message') and self.current_user_message:
            full_prompt += self.current_user_message.get("content", "") + "\n"
        response = self.hf_model.generate(full_prompt)
        return response, len(self.hf_model.tokenizer.encode(response))