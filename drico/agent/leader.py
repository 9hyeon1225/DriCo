"""
leader.py — Leader 에이전트: 주방 상황을 자연어 줄글로 요약

입력: 레시피, 주방 상태, 양쪽 에이전트 subgoal
출력: 2~3문장 자연어 요약 (Shared Context로 System 1에 전달)
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional

from agent.hf_model import HFModel

def build_leader_prompt(
    recipe_info: str = "",
    order_name: str = "",
    state_text: str = "",
    chef_subgoal: str = "",
    assistant_subgoal: str = "",
    role_chef: list = None,
    role_assistant: list = None,
    **_ignored,
) -> str:


    return f"""You are the coordinator. Build a shared context by summarizing the recipe and each agent's subgoal.

- Recipe: {recipe_info}
- Chef's subgoal: {chef_subgoal}
- Assistant's subgoal: {assistant_subgoal}
- State: {state_text}

Write ONE concise paragraph with the following structure:
1. Start with: "The team is preparing an order of <dish>."
2. Then describe current progress: "Right now, Chef <chef_status>, while Assistant <assistant_status>."
   - If a subgoal is '(not started)', phrase it as "has not started any subgoal yet".
   - Otherwise, summarize the subgoal in your own words.
3. If either subgoal is '(not started)', append the role assignment:
   "Role assignment: Chef handles oven0, pot0, and delivery; Assistant handles blender0, chopping_board0, ingredient_dispenser, and dish_dispenser."
4. End with a numbered summary of the recipe steps (1. ..., 2. ..., 3. ...).

Paragraph:"""

class LeaderAgent:
    """주방 상황을 자연어 줄글로 요약하는 에이전트."""

    def __init__(self, hf_model: HFModel, adapter_name: str = "leader"):
        self.hf_model = hf_model
        self.adapter_name = adapter_name
        self._history: List[str] = []
        self.train_data: List[Dict] = []

    def setup_adapter(self, r: int = 16, alpha: int = 32,
                      target_modules: list = None, dropout: float = 0.05):
        self.hf_model.add_lora(
            adapter_name=self.adapter_name,
            r=r, alpha=alpha,
            target_modules=target_modules,
            dropout=dropout,
        )
        print(f"  [Leader] LoRA adapter '{self.adapter_name}' added")


    def generate_shared_context(
        self,
        order_name: str = "",
        recipe_info: str = "",
        chef_subgoal="",                 # str 또는 list 둘 다 허용
        assistant_subgoal="",
        kitchen_text: str = "",
        observer: str = "Chef",
        prev_shared_ctx: str = "",
        max_new_tokens: int = 192,
        **kwargs,
    ) -> str:
        # 옛날 호출 호환
        if not order_name and "order" in kwargs:
            order_name = kwargs["order"] or ""
        if not recipe_info and "recipe" in kwargs:
            recipe_info = kwargs["recipe"] or ""
        if not kitchen_text and "kitchen_state" in kwargs:
            kitchen_text = kwargs["kitchen_state"] or ""

        # ── list/str → str 정규화 ──
        def _to_str(x):
            if x is None:
                return ""
            if isinstance(x, list):
                x = x[-1] if x else ""        # 가장 최근 것 한 개
            return str(x).strip()

        chef_sg_str = _to_str(chef_subgoal) or "(not started)"
        asst_sg_str = _to_str(assistant_subgoal) or "(not started)"
        kitchen     = (kitchen_text or "").strip() or "(no kitchen info)"
        recipe      = (recipe_info  or "").strip() or "(no recipe)"
        order       = (order_name   or "").strip() or "(unknown)"

        prompt = build_leader_prompt(
            recipe_info=recipe,
            order_name=order,
            state_text=kitchen,
            chef_subgoal=chef_sg_str,
            assistant_subgoal=asst_sg_str,
            role_chef=kwargs.get("role_chef"),
            role_assistant=kwargs.get("role_assistant"),
        )


        self.hf_model.set_adapter(self.adapter_name)
        raw = self.hf_model.generate(prompt, max_new_tokens=max_new_tokens)
        # print(f"//////////////////////////////////////////////////////////////////////////////////")
        # print(f"  [Leaderprompt]: \n{prompt}")
        # print(f"//////////////////////////////////////////////////////////////////////////////////")
        summary = raw.strip()



        self._history.append(summary)
        self.train_data.append({
            "prompt": prompt,
            "response": summary,
            "observer": observer,
            "order_name": order,
            "chef_subgoal": chef_sg_str,
            "assistant_subgoal": asst_sg_str,
            "kitchen_text": kitchen,
            "prev_shared_ctx": prev_shared_ctx,
        })


        print(f"  [Leader→{observer}]: {raw}")

        return raw
        
    def get_last_context(self) -> Optional[str]:
        return self._history[-1] if self._history else None

    def get_train_data(self) -> List[Dict]:
        return self.train_data

    def clear_train_data(self):
        self.train_data = []
        self._history = []