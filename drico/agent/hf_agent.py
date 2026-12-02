"""
hf_agent.py — Planner/Actor agent (standalone, no collab.* dependency).

This file is the result of merging the previous HFPlannerActorAgents (which
subclassed collab.collab.LLMAgents) with only the parts of LLMAgents that were
actually used. Everything related to the GPT-based dialog/communication
pipeline (planner Module, dialog_history, reflection, openai key rotation,
turn_statistics_dict, test_mode, failed_history, etc.) has been removed.

Phase 2 critique mode:
    1. Planner generates a subgoal.
    2. Coordinator critiques it (PASS / REJECT + reason).
    3. On REJECT, the planner refines (up to max_refine_retries times).
    4. On PASS, hand control to the Actor.

Enable with: HFPlannerActorAgents(..., use_critique=True, max_refine_retries=2)

Architectural notes for fair comparison with the Collab-Overcooked paper:

  Paper baseline (1-LLM):
    A single LLM call produces analysis + say + plan.

  Our setup (planner + actor):
    Planner (high level): analysis + say(request) + subgoal generation.
      - Chef holds the recipe and issues requests to the Assistant.
      - Assistant has no recipe and follows the Chef's requests.
      - Invoked when a subgoal completes, on timeout, or on actor feedback.

    Actor (low level): subgoal -> plan (up to 3 ML actions, queued).
      - Takes a subgoal and turns it into up to 3 actions to execute.
      - Pops one action per step; refills when the queue empties.
      - On role-constraint errors, sends feedback back to the planner.
      - Invoked when the queue is empty.
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import queue
import re
import warnings
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pkg_resources

from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.planning.search import (
    find_path,
    get_intersect_counter,
    query_counter_states,
)

from agent.hf_model import HFModel
from agent.parsers import (
    parse_sys1_output,
    parse_sys2_status_and_chunk,
)
from prompts.prompt import (
    ROLE_RULES,
    build_actor_prompt,
    build_planner_assistant_prompt,
    build_planner_chef_prompt,
)

# ──────────────────────────────────────────────
# Module-level constants
# ──────────────────────────────────────────────

cwd = os.getcwd()
PROMPT_DIR = os.path.join(cwd, "prompts")

# Role-constraint keywords — validation failure triggers subgoal regeneration.
ROLE_CONSTRAINT_KEYWORDS = [
    "can not reach", "can not directly access", "not in your space",
    "can not put obj into", "can not interact",
    "assistant can not reach", "chef can not reach",
]


# ──────────────────────────────────────────────
# Critique parsing utility
# ──────────────────────────────────────────────

def _parse_critique_output(raw: str) -> Tuple[str, str, str, str]:
    """
    Parse the coordinator critique's raw output.

    Returns: (decision, reason, critique_text, drift_label)
        decision      in {"PASS", "REJECT"}
        reason        : feedback body
        critique_text : exact text to feed into the planner refine call
        drift_label   : drift type labeled by the coordinator (or "")
    """
    if not raw or not raw.strip():
        return "PASS", "", "Appropriate subgoal.", ""

    text = raw.strip()

    # Extract a "Drift: <label>" line (case-insensitive, anywhere).
    drift_label = ""
    m_drift = re.search(r"(?im)^\s*drift\s*[:\-]\s*([^\n]+?)\s*$", text)
    if m_drift:
        drift_label = m_drift.group(1).strip().lower()
        drift_label = re.sub(r"[.!?]+$", "", drift_label).strip()
        if len(drift_label) > 40:
            drift_label = drift_label.split(",")[0].split(";")[0].strip()[:40]

    # ── 1) [Pass] / [Reject] tags ──
    if re.search(r"(?im)^\s*\[\s*pass\s*\]", text):
        critique_text = "Appropriate subgoal."
        m = re.search(r"(?im)appropriate\s+subgoal\.?", text)
        if m:
            critique_text = m.group(0).rstrip(".") + "."
        return "PASS", "", critique_text, drift_label

    if re.search(r"(?im)^\s*\[\s*reject\s*\]", text):
        m = re.search(r"(?ims)feedback\s*[:\-]\s*(.+?)(?:\n\s*\n|$)", text)
        reason = m.group(1).strip() if m else ""
        reason = re.sub(r"\s+", " ", reason)[:400]
        critique_text = f"Feedback: {reason}" if reason else "Feedback: (no feedback given)"
        return "REJECT", reason, critique_text, drift_label

    # ── 2) "Decision: PASS|REJECT" ──
    m_dec = re.search(r"(?im)^\s*decision\s*[:\-=]\s*(pass|reject|ok|no)\b", text)
    if m_dec:
        tok = m_dec.group(1).lower()
        if tok in ("pass", "ok"):
            return "PASS", "", "Appropriate subgoal.", drift_label
        m = re.search(r"(?ims)(?:reason|feedback)\s*[:\-]\s*(.+?)(?:\n\s*\n|$)", text)
        reason = m.group(1).strip() if m else ""
        reason = re.sub(r"\s+", " ", reason)[:400]
        critique_text = f"Feedback: {reason}" if reason else "Feedback: (no feedback given)"
        return "REJECT", reason, critique_text, drift_label

    # ── 3) "Appropriate subgoal." vs "Feedback: ..." ──
    m_fb = re.search(r"(?ims)\bfeedback\s*[:\-]\s*(.+?)(?:\n\s*\n|$)", text)
    if m_fb:
        reason = m_fb.group(1).strip()
        reason = re.sub(r"\s+", " ", reason)[:400]
        return "REJECT", reason, f"Feedback: {reason}", drift_label

    if re.search(r"(?im)appropriate\s+subgoal\.?", text):
        return "PASS", "", "Appropriate subgoal.", drift_label

    # ── 4) Fallback ──
    if re.search(r"\b(reject|inappropriate|wrong|bad)\b", text, re.I):
        first_line = text.split("\n", 1)[0].strip()[:300]
        return "REJECT", first_line, f"Feedback: {first_line}", drift_label

    return "PASS", "", "Appropriate subgoal.", drift_label


# ──────────────────────────────────────────────
# HFPlannerActorAgents
# ──────────────────────────────────────────────

class HFPlannerActorAgents:
    """
    Standalone Planner / Actor agent for Overcooked.

    Planner -> (coordinator critique) -> subgoal -> Actor loop until the
    subgoal completes, then the planner runs again.

    For a single subgoal the Actor produces up to 3 actions (a chunk),
    queued. Each tick pops one action from the queue; refills when empty.
    A new subgoal clears the queue.

    Phase 2 critique mode (use_critique=True):
        - Every fresh subgoal is reviewed by the coordinator.
        - On REJECT, the planner is asked to refine with the feedback,
          up to max_refine_retries times.
        - If all refinements fail, the last subgoal is used as-is (fail-open).
    """

    # Maximum size of the Actor's per-tick action queue.
    ACTION_QUEUE_MAX_SIZE = 3

    # ──────────────────────────────────────
    # __init__
    # ──────────────────────────────────────

    def __init__(
        self,
        mlam,
        layout,
        planner_hf: HFModel,
        actor_hf: HFModel,
        actor: str = "chef",
        subgoal_max_steps: int = 99,
        subgoal_max_errors: int = 3,
        coordinator=None,
        use_critique: bool = False,
        max_refine_retries: int = 2,
        critique_max_new_tokens: int = 120,
        auto_unstuck: bool = True,
        controller_mode: str = "new",
        agent_index: Optional[int] = None,
        outdir: Optional[str] = None,
        recipe_dir: Optional[str] = None,
    ):
        # ── Environment / planner handles ──
        self.mlam = mlam
        self.mdp = mlam.mdp
        self.layout = layout
        self.controller_mode = controller_mode
        self.auto_unstuck = auto_unstuck
        self.out_dir = outdir

        # Recipe folder this agent should load recipes from. Defaults to the
        # test split for backwards compatibility.
        self.recipe_dir = recipe_dir or os.path.join(PROMPT_DIR, "test", "recipe")

        # ── Identity ──
        self.agent_index = agent_index
        self.actor = actor
        self.name = "Chef" if actor == "chef" else "Assistant"
        self.teammate: Optional["HFPlannerActorAgents"] = None

        # ── Models ──
        self.planner_hf = planner_hf
        self.actor_hf = actor_hf
        self._coordinator = coordinator

        # ── Phase 2 critique settings ──
        self.use_critique = bool(use_critique and coordinator is not None)
        self.max_refine_retries = int(max_refine_retries)
        self.critique_max_new_tokens = int(critique_max_new_tokens)

        # ── Task state ──
        self.recipe: Dict[str, str] = {}
        self.order: str = ""
        self.state = None
        self.prev_state = None
        self.current_timestep: int = 0

        # ── Current low-level action being executed ──
        self.current_ml_action: Optional[str] = None
        self.current_ml_action_steps: int = 0
        self.time_to_wait: int = 0
        self.parse_action: str = ""
        self.parse_action_params: List[str] = []
        self.failed_message: str = ""

        # ── Teammate action history (for context) ──
        self.teammate_ml_actions: List[Dict[str, Any]] = []

        # ── Subgoal state ──
        self._current_subgoal: str = ""
        self._previous_subgoal: str = ""
        self._subgoal_steps: int = 0
        self._subgoal_errors: int = 0
        self._subgoal_max_steps: int = subgoal_max_steps
        self._subgoal_max_errors: int = subgoal_max_errors
        self._completed_actions: List[str] = []

        # ── Actor action queue (chunked, up to ACTION_QUEUE_MAX_SIZE entries) ──
        self._action_queue: deque = deque(maxlen=self.ACTION_QUEUE_MAX_SIZE)

        # ── Actor / planner feedback ──
        self._last_actor_status: str = "CONTINUE"
        self._last_actor_reason: str = ""
        self._last_plan_raw: str = ""
        self._pending_subgoal_done_after_action: bool = False
        self._pending_subgoal_done_reason: str = ""

        # ── Training data collection ──
        self.planner_train_data: List[Dict] = []
        self.actor_train_data: List[Dict] = []
        self.critique_train_data: List[Dict] = []
        self.trajectory_dataset: List[Dict] = []
        self._current_subgoal_record: Optional[Dict[str, Any]] = None

        # ── Statistics ──
        self._critique_stats = {
            "total": 0, "pass": 0, "reject": 0,
            "refine_helped": 0, "refine_failed": 0,
        }
        self._drift_stats = {
            "by_type": {},
            "subgoal_episodes": [],
        }
        self._coordinator_call_stats = {
            "shared_context": 0,
            "critique_initial": 0,
            "critique_refine": 0,
            "total": 0,
        }

        # ── Error history (forwarded to the planner) ──
        self._error_history: List[str] = []

        # ── Actor -> Planner feedback counter ──
        self._subgoal_regen_count = 0

        # ── Shared-context coordination ──
        self._shared_context: Dict[str, str] = {}
        self.current_assistant_task: str = "None"

        # ── Deadlock detection ──
        self._consecutive_waits = 0
        self._deadlock_threshold = 5
        self._deadlock_attempts = 0
        self._last_deadlock_state = ""
        self._episode_should_end = False

        # ── Snapshots used to judge subgoal completion ──
        self._subgoal_start_holding = None
        self._subgoal_start_kitchen = None
        self._subgoal_start_action_count = 0

        # ── Reward configuration (simplified) ──
        self.REWARD_STEP = -1.0
        self.REWARD_SUBGOAL_DONE = 1.0

        # ── Misc for prompt building ──
        self.layout_prompt = ""
        self.subgoal_started_at: Optional[int] = None

    # ──────────────────────────────────────
    # Lifecycle
    # ──────────────────────────────────────

    def set_agent_index(self, agent_index: int):
        self.agent_index = agent_index

    def set_mdp(self, mdp: OvercookedGridworld):
        self.mdp = mdp

    def reset(self, teammate: Optional["HFPlannerActorAgents"] = None):
        """Reset state at the start of an episode."""
        if teammate is not None:
            self.teammate = teammate

        self.prev_state = None
        self.current_ml_action = None
        self.current_ml_action_steps = 0
        self.time_to_wait = 0
        self.current_timestep = 0
        self.teammate_ml_actions = []

        self._current_subgoal = ""
        self._previous_subgoal = ""
        self._subgoal_steps = 0
        self._subgoal_errors = 0
        self._subgoal_regen_count = 0
        self._completed_actions = []
        self._action_queue.clear()
        self._shared_context = {}
        self._consecutive_waits = 0
        self._deadlock_attempts = 0
        self._last_deadlock_state = ""
        self._episode_should_end = False
        self._error_history = []
        self._subgoal_start_holding = None
        self._subgoal_start_kitchen = None
        self._subgoal_start_action_count = 0

        self.planner_train_data = []
        self.actor_train_data = []
        self.critique_train_data = []
        self.trajectory_dataset = []
        self._current_subgoal_record = None

        self._last_actor_status = "CONTINUE"
        self._last_actor_reason = ""
        self._last_plan_raw = ""
        self.subgoal_started_at = None
        self._pending_subgoal_done_after_action = False
        self._pending_subgoal_done_reason = ""

        self._critique_stats = {
            "total": 0, "pass": 0, "reject": 0,
            "refine_helped": 0, "refine_failed": 0,
        }
        self._drift_stats = {
            "by_type": {},
            "subgoal_episodes": [],
        }
        self._coordinator_call_stats = {
            "shared_context": 0,
            "critique_initial": 0,
            "critique_refine": 0,
            "total": 0,
        }

        if self._coordinator is not None:
            self._coordinator.clear_train_data()

    # ──────────────────────────────────────
    # Recipe loading
    # ──────────────────────────────────────

    def load_recipe_test(self):
        if self.order in self.recipe:
            warnings.warn("Prompt has loaded the recipe")
            return
        recipe_dir = self.recipe_dir
        if not os.path.isdir(recipe_dir):
            print(f"  [{self.name}] ⚠️ recipe dir not found: {recipe_dir}")
            return
        for r in os.listdir(recipe_dir):
            r_name = r[2:-4]
            if self.order == r_name:
                with open(os.path.join(recipe_dir, r)) as f:
                    self.recipe[self.order] = f.read()
                return

    # ──────────────────────────────────────
    # Utensil access discovery
    # ──────────────────────────────────────

    def build_access_utensil(self, state):
        """Populate mdp.utensil_list_chef / utensil_list_assist."""
        if self.mdp.utensil_list_chef and self.mdp.utensil_list_assist:
            return
        for i in (0, 1):
            player = state.players[i]
            for u in self.mdp.utensil_list:
                goals = self.mlam.go_to_utensil_actions(state, u, i)
                goals = [
                    g for g in goals
                    if self.mlam.motion_planner.is_valid_motion_start_goal_pair(
                        player.pos_and_or, g
                    )
                ]
                if goals:
                    if i == 0:
                        self.mdp.utensil_list_chef.append(u)
                    else:
                        self.mdp.utensil_list_assist.append(u)

    def build_utensil_lists(self, state):
        """Alias kept for backward compatibility."""
        self.build_access_utensil(state)

    # ──────────────────────────────────────
    # State / layout prompts
    # ──────────────────────────────────────

    def generate_layout_prompt(self) -> str:
        layout_prompt = "Chef space:"
        if self.name == "Chef":
            utensil_list_chef = self.mdp.utensil_list_chef
            utensil_list_assistant = (
                self.teammate.mdp.utensil_list_assist if self.teammate
                else self.mdp.utensil_list_assist
            )
        else:
            utensil_list_chef = (
                self.teammate.mdp.utensil_list_chef if self.teammate
                else self.mdp.utensil_list_chef
            )
            utensil_list_assistant = self.mdp.utensil_list_assist

        for u in utensil_list_chef:
            layout_prompt += u + "  "
        layout_prompt += "counter \n"

        layout_prompt += "Assistant space:"
        for u in utensil_list_assistant:
            layout_prompt += u + "  "
        layout_prompt += "dish_dispenser  ingredient_dispenser\n"
        return layout_prompt

    def generate_kitchen_text(self, state) -> str:
        kitchen_state_prompt = "Kitchen states: "
        prompt_dict = {
            "empty": "<{utensil_name}> is empty; ",
            "cooking": "<{utensil_name}> starts processing {food},it will be ready after {t} timesteps; ",
            "ready": "<{utensil_name}> has {food}; ",
            "full": "<{utensil_name}> has {food}, which are all the ingredients you need to make {transition}; ",
            "partially_full": "<{utensil_name}> has {food}, which is part of {transition}; ",
            "wrong": "<{utensil_name}> has {food},which seems do not belong to any recipe;",
        }
        utensil_states_dict = self.mdp.get_utensil_states(state)

        for key in utensil_states_dict.keys():
            for utensil in utensil_states_dict[key]:
                if key == "empty":
                    kitchen_state_prompt += prompt_dict[key].format(utensil_name=utensil)
                elif key == "cooking":
                    utensil_type = utensil[:-1]
                    middle_ingredient_dict = self.mdp.recipe_config["recipes"].get(utensil_type, {})
                    middle_ingredient_dict_list = list(middle_ingredient_dict.keys())
                    ingredient_in_utensil_first = self.mdp.utensil_state_dict[utensil]["soup"].state[0]
                    middle_ingredient = ""
                    for m in middle_ingredient_dict_list:
                        if ingredient_in_utensil_first in m:
                            middle_ingredient = m
                    if middle_ingredient == "":
                        recipe_cook_time = 0
                    else:
                        recipe_cook_time = middle_ingredient_dict[middle_ingredient].get("cook_time", 0)
                    now_cook_time = self.mdp.utensil_state_dict[utensil]["soup"].state[2]
                    kitchen_state_prompt += prompt_dict[key].format(
                        utensil_name=utensil,
                        food=self.mdp.utensil_state_dict[utensil]["soup"].state[0],
                        t=recipe_cook_time - now_cook_time,
                    )
                elif key == "ready":
                    kitchen_state_prompt += prompt_dict[key].format(
                        utensil_name=utensil,
                        food=self.mdp.utensil_state_dict[utensil]["soup"].state[0],
                    )
                elif key == "full":
                    transition = "unknown"
                    for rpe_name, rpe in self.mdp.recipes.get(utensil[:-1], {}).items():
                        if set(self.mdp.utensil_state_dict[utensil]["soup"].state[0]) == set(rpe["recipe"]):
                            transition = rpe_name
                    kitchen_state_prompt += prompt_dict[key].format(
                        utensil_name=utensil,
                        food=" ".join(self.mdp.utensil_state_dict[utensil]["soup"].state[0]),
                        transition=transition,
                    )
                elif key == "partially_full":
                    transition = "unknown"
                    for rpe_name, rpe in self.mdp.recipes.get(utensil[:-1], {}).items():
                        if len(set(self.mdp.utensil_state_dict[utensil]["soup"].state[0]).intersection(set(rpe["recipe"]))) > 0:
                            transition = rpe_name
                    kitchen_state_prompt += prompt_dict[key].format(
                        utensil_name=utensil,
                        food=" ".join(self.mdp.utensil_state_dict[utensil]["soup"].state[0]),
                        transition=transition,
                    )
                elif key == "wrong":
                    kitchen_state_prompt += prompt_dict[key].format(
                        utensil_name=utensil,
                        food=" ".join(self.mdp.utensil_state_dict[utensil]["soup"].state[0]),
                    )
        return kitchen_state_prompt.strip()

    def generate_state_prompt(self, state) -> str:
        self.build_access_utensil(state)
        self.layout_prompt = self.generate_layout_prompt()

        ego = state.players[self.agent_index]
        teammate_player = state.players[1 - self.agent_index]

        subgoal_started_at_value = (
            self.subgoal_started_at
            if getattr(self, "subgoal_started_at", None) is not None
            else state.timestep
        )
        time_prompt = (
            f"Scene {state.timestep}: "
            f"Subgoal started at: scene {subgoal_started_at_value}. "
        )

        ego_object = ego.held_object.name if ego.held_object else "nothing"
        teammate_object = (
            teammate_player.held_object.name
            if teammate_player.held_object else "nothing"
        )
        ego_state_prompt = f"<{self.name}> holds "

        chef = self if self.actor == "chef" else self.teammate
        chef_recipe_keys = list(chef.recipe.keys()) if (chef and chef.recipe) else []
        if ego_object in chef_recipe_keys:
            ego_state_prompt += f"a dish with {ego_object} and needs to deliver soup.  "
        elif ego_object == "nothing":
            ego_state_prompt += f"{ego_object}. "
        else:
            ego_state_prompt += f"one {ego_object}. "

        teammate_name = self.teammate.name if self.teammate else (
            "Assistant" if self.name == "Chef" else "Chef"
        )
        teammate_state_prompt = f"<{teammate_name}> holds "
        if teammate_object == "soup":
            teammate_state_prompt += f"a dish with {teammate_object}. "
        elif teammate_object == "nothing":
            teammate_state_prompt += f"{teammate_object}. "
        else:
            teammate_state_prompt += f"one {teammate_object}. "

        order_prompt = "Order:" + self.order
        if not getattr(self.mdp, "one_task_mode", True):
            try:
                order_prompt += "<<" + state.current_k_order[1]
                order_prompt += "<<" + state.current_k_order[2] + "\n"
            except Exception:
                order_prompt += "\n"
        else:
            order_prompt += "\n"

        kitchen_state_prompt = self.generate_kitchen_text(state)
        if kitchen_state_prompt and not kitchen_state_prompt.endswith(" "):
            kitchen_state_prompt += " "

        intersect_counters = get_intersect_counter(
            state.players_pos_and_or[self.agent_index],
            state.players_pos_and_or[1 - self.agent_index],
            self.mdp,
            self.mlam,
        )
        counter_states = query_counter_states(self.mdp, state)

        kitchen_state_prompt += (
            "{} counters can be visited by <{}>. Their states are as follows: "
            .format(len(intersect_counters), self.name)
        )
        count_states = {}
        for i in intersect_counters:
            obj_i = "nothing"
            if counter_states[i] != " ":
                obj_i = counter_states[i]
            count_states[obj_i] = count_states.get(obj_i, 0) + 1
        for i in count_states:
            if i == "nothing":
                continue
            kitchen_state_prompt += (
                f"{count_states[i]} counters have {i} which you can pick it up. "
            )
        if len(list(count_states.keys())) == 1:
            kitchen_state_prompt += "counters have nothing."
        kitchen_state_prompt += "\n"

        return (
            self.layout_prompt
            + order_prompt
            + time_prompt
            + ego_state_prompt
            + teammate_state_prompt
            + kitchen_state_prompt
        )

    def generate_state_text(self, state) -> str:
        return self.generate_state_prompt(state)

    # ──────────────────────────────────────
    # Action parsing
    # ──────────────────────────────────────

    def parse_params_in_action(self, action: str, need_output: bool = False) -> Tuple[str, List[str]]:
        action = action.replace(" ", "")
        function_name = ""
        params: List[str] = []
        pattern = r"(?:\d+\.\s*)?(\w+)\s*(?:\((.*?)\))?"
        match = re.match(pattern, action)
        if match:
            function_name = match.group(1)
            if match.group(2) is None:
                params = []
            else:
                params = match.group(2).split(",")
            for index, _ in enumerate(params):
                params[index] = params[index].replace(" ", "")
                params[index] = params[index].replace("'", "")
                params[index] = params[index].replace('"', "")
            if len(params) > 1 and ("put_obj_in_utensil" in function_name):
                params = [params[1]]
        elif "NOTHING" in action or "nothing" in action:
            function_name = "wait"
            params = ["1"]
        else:
            if need_output:
                print(f"No match function-like plan in {action}")
            return function_name, params

        if need_output:
            print(f"function_name : {function_name}, params: {params}")
        return function_name, params

    def parse_wait_string(self, s: str) -> int:
        if s == "wait":
            return 1
        s = (
            s.replace("wait", "")
            .replace("(", "")
            .replace(")", "")
            .replace('"', "")
            .replace(".", "")
        )
        if s.isdigit():
            return int(s)
        return 1

    def parse_ml_action(self, action_string: str) -> Tuple[bool, str]:
        ml_action = ""
        action, params = self.parse_params_in_action(action_string)
        self.parse_action = action
        self.parse_action_params = params

        # Normalize params using known utensils / ingredients.
        for index, p in enumerate(self.parse_action_params):
            for u in self.mdp.utensil_list:
                if p == u.lower():
                    self.parse_action_params[index] = u
            for i in self.mdp.default_ingredients:
                if p == i.lower():
                    self.parse_action_params[index] = i

        if self.parse_action == "":
            return (
                False,
                "please check your plan, make sure your plan is a sequence of actions "
                "separated by ';' in one line, without any description or serial number.",
            )

        if action_string == "place_obj_on_counter()":
            ml_action = "place_obj_on_counter()"
        elif "pickup(" in action_string:
            if len(params) != 2:
                return False, "Wrong pickup() params. It should have 2 params: obj and destination."
            if params[0] not in self.mdp.all_ingredients + ["dish"]:
                return False, (
                    f"Wrong pickup() params {params[0]}. "
                    f"It does not belong to any recipe ingredients or dish."
                )
            if (
                (params[1] not in self.mdp.utensil_list)
                and ("counter" not in params[1])
                and ("dispenser" not in params[1])
            ):
                return False, (
                    f"Wrong pickup() params {params[1]}. "
                    f"It does not belong to any utensils, dispenser or counter."
                )
            if ("dispenser" in params[1]) and (
                params[0] not in self.mdp.default_ingredients + ["dish"]
            ):
                return False, (
                    f"Wrong pickup() params {params[0]},{params[1]}. "
                    f"You can only get raw ingredients and dish from dispenser."
                )
            if ("dish" in params[0]) and ("ingredient_dispenser" in params[1]):
                return False, (
                    f"Wrong pickup() params {params[0]},{params[1]}. "
                    f"You can only get dish from dish_dispenser."
                )
            if "dish" not in params[0] and "dish_dispenser" in params[1]:
                return False, (
                    f"Wrong pickup() params {params[0]},{params[1]}. "
                    f"You can only get ingredient from ingredient_dispenser."
                )
            ml_action = f"pickup({params[0]},{params[1]})"
        elif "put_obj_in_utensil(" in action_string:
            if len(params) != 1:
                return False, "Wrong put_obj_in_utensil() params. It should have 1 param: utensil."
            if params[0] in self.mdp.utensil_list:
                ml_action = f"put_obj_in_utensil({params[0]})"
            else:
                return False, f"Wrong put_obj_in_utensil() params: {params[0]}"
        elif "fill_dish_with_food(" in action_string:
            if len(params) != 1:
                return False, "Wrong fill_dish_with_food() params. It should have 1 param: utensil."
            if params[0] in self.mdp.utensil_list:
                ml_action = f"fill_dish_with_food({params[0]})"
            else:
                return False, f"Wrong fill_dish_with_food() params: {params[0]}"
        elif action_string == "deliver_soup()":
            ml_action = "deliver_soup()"
        elif action_string == "check_recipe()":
            ml_action = "check_recipe()"
        elif any(item in action_string for item in self.mdp.interact_actions.keys()):
            if len(params) != 1:
                return (
                    False,
                    "please check your plan, make sure your plan is a sequence of actions "
                    "separated by ';' in one line, without any description or serial number.",
                )
            for interact_action, utensils in self.mdp.interact_actions.items():
                if interact_action in action_string:
                    if params[0] in utensils:
                        ml_action = f"{interact_action}({params[0]})"
                    else:
                        return False, f"Wrong {interact_action}() params: {params[0]}"
        elif "wait" in action_string:
            time_to_wait = self.parse_wait_string(action_string)
            if time_to_wait > 5:
                return False, "Too long wait time. It should be less than 5."
            self.time_to_wait = time_to_wait
            ml_action = action_string
        else:
            return (
                False,
                "please check your plan, make sure your plan is a sequence of actions "
                "separated by ';' in one line, without any description or serial number.",
            )

        return True, ml_action

    # ──────────────────────────────────────
    # Action queue helpers
    # ──────────────────────────────────────

    def _clear_action_queue(self):
        if self._action_queue:
            print(
                f"  [{self.name}] 🗑️ Action queue cleared "
                f"({len(self._action_queue)} remaining actions discarded)"
            )
        self._action_queue.clear()

    # ──────────────────────────────────────
    # action() — main control loop
    # ──────────────────────────────────────

    def action(self, state):
        """
        Called every timestep.

        Flow:
          1. No subgoal yet, or current one is done/expired -> Planner ->
             new subgoal (+ clear queue).
          2. If the queue has actions, pop the next one.
          3. If the queue is empty, call the Actor to load up to 3 actions.
          4. Pop one action -> validate it -> execute if valid.
          5. Low-level path planning (MLAM) -> return the Overcooked action.
        """
        self.state = state
        self.build_access_utensil(state)

        start_pos_and_or = state.players_pos_and_or[self.agent_index]
        self.current_timestep = state.timestep
        self.order = state.current_k_order[0]

        # Recipe load (Chef only).
        if self.actor == "chef" and self.order and self.order not in self.recipe:
            try:
                self.load_recipe_test()
                print(f"  [{self.name}] 📖 Loaded recipe for: {self.order}")
            except Exception as e:
                print(f"  [{self.name}] ⚠️ Failed to load recipe: {e}")

        # Record the teammate's most recent ml_action.
        if state.ml_actions[1 - self.agent_index] is not None:
            self.teammate_ml_actions.append({
                "timestamp": self.current_timestep,
                "action": state.ml_actions[1 - self.agent_index],
            })

        # Check if the current ml_action just finished.
        if self.current_ml_action is not None and self.current_ml_action_steps > 0:
            if self.check_current_ml_action_done(state):
                completed_action = self.current_ml_action
                self._completed_actions.append(completed_action)
                self.current_ml_action = None
                self._subgoal_steps += 1

                # If the actor returned done=True alongside an action, the
                # subgoal is considered complete once that final action has
                # finished executing.
                if self._pending_subgoal_done_after_action:
                    print(
                        f"  [{self.name}] 🏁 Subgoal DONE after final action "
                        f"{completed_action}: {self._pending_subgoal_done_reason}"
                    )

                    if self.planner_train_data:
                        self.planner_train_data[-1]["outcome"] = "done"
                    if self.actor_train_data:
                        self.actor_train_data[-1]["reward"] = self.REWARD_SUBGOAL_DONE

                    self._finalize_current_subgoal_record(
                        state, done=True,
                        termination="subgoal_done_after_final_action",
                    )

                    self._pending_subgoal_done_after_action = False
                    self._pending_subgoal_done_reason = ""

                    # Clear so the next _get_next_ml_action() asks the planner.
                    self._current_subgoal = ""
                    self._subgoal_steps = 0
                    self._subgoal_errors = 0
                    self._subgoal_regen_count = 0
                    self._clear_action_queue()

            elif "wait" in str(self.current_ml_action) and self.time_to_wait <= 0:
                self.current_ml_action = None

        # Need a new ml_action?
        if self.current_ml_action is None:
            ml_action = self._get_next_ml_action(state)
            self.current_ml_action = ml_action
            self.current_ml_action_steps = 0

        return self._execute_ml_action(state, start_pos_and_or)

    # ──────────────────────────────────────
    # action() helpers
    # ──────────────────────────────────────

    def _get_next_ml_action(self, state) -> str:
        """Check subgoal status -> manage Actor queue -> return next action."""
        subgoal_timeout = (
            self._subgoal_steps >= self._subgoal_max_steps
            or self._subgoal_errors >= self._subgoal_max_errors
        )
        need_new_subgoal = (self._current_subgoal == "" or subgoal_timeout)

        if need_new_subgoal and self._current_subgoal:
            if self.planner_train_data:
                self.planner_train_data[-1]["outcome"] = (
                    "timeout" if subgoal_timeout else "unknown"
                )
            if subgoal_timeout:
                self._finalize_current_subgoal_record(
                    state, done=False, termination="timeout"
                )

        if need_new_subgoal:
            self._finalize_current_subgoal_record(
                state, done=False, termination="impossible"
            )
            self._generate_new_subgoal(state, clear_errors=False)

        if not self._action_queue:
            self._fill_action_queue(state)

        ml_action = self._action_queue.popleft() if self._action_queue else "wait(1)"
        print(
            f"  [{self.name}] ▶ Dequeued action: {ml_action} "
            f"(remaining: {len(self._action_queue)})"
        )
        self._record_action_step(state, ml_action)
        return ml_action

    def _generate_new_subgoal(self, state, clear_errors: bool = True):
        """Planner -> draft subgoal -> (optional coordinator critique + refine) -> clear queue."""
        self.subgoal_started_at = state.timestep
        self._clear_action_queue()

        # ── 1) Draft ──
        subgoal = self._planner_get_subgoal(state)

        # ── 2) Phase 2: critique -> refine loop ──
        if self.use_critique and self._coordinator is not None:
            subgoal = self._critique_and_refine_subgoal(state, subgoal)

        self._current_subgoal = subgoal

        self._subgoal_start_action_count = len(self._completed_actions)
        self._subgoal_steps = 0
        self._subgoal_errors = 0
        self._subgoal_regen_count = 0

        player = state.players[self.agent_index]
        self._subgoal_start_holding = (
            player.held_object.name if player.held_object else None
        )
        self._subgoal_start_kitchen = self._capture_subgoal_snapshot(state)

        if clear_errors:
            self._error_history = []

        print(f"\n  [{self.name}] 🎯 New subgoal: \"{self._current_subgoal}\"")
        self._start_subgoal_record(state, self._current_subgoal)

    # ──────────────────────────────────────
    # Phase 2: Coordinator critique + planner refine
    # ──────────────────────────────────────

    def _classify_drift(self, reason: str) -> str:
        """Classify the drift type from the coordinator's feedback sentence."""
        if not reason:
            return "unspecified"
        r = reason.lower()

        if any(k in r for k in ["can not reach", "cannot reach", "out of reach",
                                "not in your space", "wrong space",
                                "chef space", "assistant space",
                                "can not access", "cannot access"]):
            return "role_space_violation"
        if any(k in r for k in ["recipe", "wrong order", "wrong step",
                                "skip", "out of order", "before",
                                "step", "sequence"]):
            return "recipe_order_error"
        if any(k in r for k in ["wrong utensil", "wrong tool", "wrong object",
                                "not the right", "incorrect ingredient",
                                "wrong ingredient"]):
            return "wrong_target"
        if any(k in r for k in ["partner", "teammate", "chef is", "assistant is",
                                "coordinate", "conflict", "duplicate",
                                "already", "redundant"]):
            return "coordination_issue"
        if any(k in r for k in ["unnecessary", "no need", "redundant",
                                "wait", "idle", "useless"]):
            return "inefficient_action"
        if any(k in r for k in ["unclear", "ambiguous", "vague",
                                "not specific", "impossible", "cannot execute"]):
            return "ambiguous_or_infeasible"
        if any(k in r for k in ["holding", "not hold", "empty hand",
                                "already hold", "drop first"]):
            return "holding_state_mismatch"
        if any(k in r for k in ["already full", "already empty", "still cooking",
                                "not ready", "already cooked"]):
            return "utensil_state_mismatch"
        return "other"

    def _critique_and_refine_subgoal(self, state, initial_subgoal: str) -> str:
        """
        Coordinator reviews the subgoal. On REJECT, the planner re-generates
        with the feedback up to max_refine_retries times. If still REJECT
        after that, fail-open.
        """
        current_sg = (initial_subgoal or "").strip() or "wait and observe the current state"
        state_text = self.generate_state_prompt(state)

        recipe_info = ""
        if self.name == "Chef" and hasattr(self, "recipe") and self.recipe:
            for k, v in self.recipe.items():
                recipe_info += f"{v}\n"
        elif self.name == "Assistant" and self.teammate is not None:
            if hasattr(self.teammate, "recipe") and self.teammate.recipe:
                for k, v in self.teammate.recipe.items():
                    recipe_info += f"{v}\n"

        episode_record = {
            "agent": self.name,
            "timestep": self.current_timestep,
            "initial_subgoal": current_sg,
            "drift_type": None,
            "first_reject_reason": "",
            "attempts": 0,
            "rejects": 0,
            "resolved": False,
            "resolved_within_3": False,
            "history": [],
        }

        for attempt in range(self.max_refine_retries + 1):
            self._critique_stats["total"] += 1
            episode_record["attempts"] += 1

            if attempt == 0:
                self._coordinator_call_stats["critique_initial"] += 1
            else:
                self._coordinator_call_stats["critique_refine"] += 1
            self._coordinator_call_stats["total"] += 1

            decision, reason, critique_text, raw, drift_label = self._coordinator_critique(
                state_text=state_text,
                subgoal=current_sg,
                recipe_info=recipe_info,
                attempt=attempt,
            )
            print(f"+++++++++++++++++++++++++++++++++++++++++++++++")
            print(f"critique raw {raw}")
            print(f"+++++++++++++++++++++++++++++++++++++++++++++++")
            print(
                f"  [{self.name}] 🧐 Coordinator critique "
                f"(attempt {attempt + 1}/{self.max_refine_retries + 1}): "
                f"{decision}"
                + (f" — {reason[:80]}" if reason else "")
            )

            episode_record["history"].append({
                "attempt": attempt,
                "subgoal": current_sg,
                "decision": decision,
                "reason": reason,
            })

            self.critique_train_data.append({
                "timestep": self.current_timestep,
                "attempt": attempt,
                "subgoal": current_sg,
                "decision": decision,
                "reason": reason,
                "critique_text": critique_text,
                "raw": (raw or "")[:600],
            })

            if decision == "PASS":
                self._critique_stats["pass"] += 1
                episode_record["resolved"] = True
                episode_record["resolved_within_3"] = (attempt <= 2)
                if attempt > 0:
                    self._critique_stats["refine_helped"] += 1
                self._record_drift_episode(episode_record)
                return current_sg

            # REJECT
            self._critique_stats["reject"] += 1
            episode_record["rejects"] += 1
            if episode_record["drift_type"] is None:
                if drift_label:
                    episode_record["drift_type"] = drift_label
                else:
                    episode_record["drift_type"] = self._classify_drift(reason)
                episode_record["first_reject_reason"] = reason

            if attempt >= self.max_refine_retries:
                self._critique_stats["refine_failed"] += 1
                episode_record["resolved"] = False
                episode_record["resolved_within_3"] = False
                print(
                    f"  [{self.name}] ⚠️ Critique still REJECT after "
                    f"{self.max_refine_retries} refines — using last subgoal as-is"
                )
                self._record_drift_episode(episode_record)
                return current_sg

            print(f"  [{self.name}]    rejected subgoal: \"{current_sg}\"")
            print(f"  [{self.name}] 🔁 Refining subgoal with coordinator feedback...")
            refined = self._planner_refine_subgoal(
                state, prev_subgoal=current_sg, critique_text=critique_text,
            )
            refined = (refined or "").strip()
            if not refined:
                refined = current_sg
            current_sg = refined

        self._record_drift_episode(episode_record)
        return current_sg

    def _record_drift_episode(self, episode_record: Dict):
        """Accumulate a drift episode into the running statistics."""
        if episode_record["rejects"] == 0:
            return

        self._drift_stats["subgoal_episodes"].append(episode_record)

        dtype = episode_record["drift_type"] or "other"
        if dtype not in self._drift_stats["by_type"]:
            self._drift_stats["by_type"][dtype] = {
                "total": 0,
                "resolved_in_3": 0,
                "resolved_total": 0,
                "attempts_list": [],
                "examples": [],
            }

        bucket = self._drift_stats["by_type"][dtype]
        bucket["total"] += 1
        bucket["attempts_list"].append(episode_record["attempts"])
        if episode_record["resolved"]:
            bucket["resolved_total"] += 1
        if episode_record["resolved_within_3"]:
            bucket["resolved_in_3"] += 1
        if len(bucket["examples"]) < 2:
            bucket["examples"].append({
                "subgoal": episode_record["initial_subgoal"][:120],
                "reason": episode_record["first_reject_reason"][:200],
            })

    def get_coordinator_call_stats(self) -> Dict[str, int]:
        return dict(self._coordinator_call_stats)

    def get_drift_stats(self) -> Dict:
        return copy.deepcopy(self._drift_stats)

    def _coordinator_critique(
        self, state_text: str, subgoal: str, recipe_info: str, attempt: int,
    ) -> Tuple[str, str, str, str, str]:
        """
        One critique call via the coordinator adapter.

        Returns: (decision, reason, critique_text, raw_text, drift_label)
        """
        # ── 1) If the coordinator has critique_subgoal, delegate. ──
        if self._coordinator is not None and hasattr(self._coordinator, "critique_subgoal"):
            try:
                out = self._coordinator.critique_subgoal(
                    state_text=state_text,
                    subgoal=subgoal,
                    recipe_info=recipe_info,
                    actor_name=self.name,
                    max_new_tokens=self.critique_max_new_tokens,
                )
                if isinstance(out, tuple):
                    if len(out) >= 4:
                        raw = str(out[3] or "")
                        _, _, _, drift_label = _parse_critique_output(raw) if raw else ("", "", "", "")
                        return (
                            str(out[0]).upper(),
                            str(out[1] or ""),
                            str(out[2] or ""),
                            raw,
                            drift_label,
                        )
                    if len(out) == 3:
                        dec = str(out[0]).upper()
                        rsn = str(out[1] or "")
                        raw = str(out[2] or "")
                        ct = (
                            "Appropriate subgoal." if dec == "PASS"
                            else (f"Feedback: {rsn}" if rsn else "Feedback: (no feedback)")
                        )
                        _, _, _, drift_label = _parse_critique_output(raw) if raw else ("", "", "", "")
                        return dec, rsn, ct, raw, drift_label
                    if len(out) == 2:
                        dec = str(out[0]).upper()
                        rsn = str(out[1] or "")
                        ct = (
                            "Appropriate subgoal." if dec == "PASS"
                            else (f"Feedback: {rsn}" if rsn else "Feedback: (no feedback)")
                        )
                        return dec, rsn, ct, "", ""
                if isinstance(out, dict):
                    dec = str(out.get("decision", "PASS")).upper()
                    rsn = str(out.get("reason", "") or "")
                    ct = str(
                        out.get("critique_text", "")
                        or (
                            "Appropriate subgoal." if dec == "PASS"
                            else (f"Feedback: {rsn}" if rsn else "Feedback: (no feedback)")
                        )
                    )
                    raw = str(out.get("raw", "") or "")
                    drift_label = str(out.get("drift", "") or out.get("drift_label", "") or "")
                    if not drift_label and raw:
                        _, _, _, drift_label = _parse_critique_output(raw)
                    return dec, rsn, ct, raw, drift_label
                if isinstance(out, str):
                    dec, rsn, ct, drift_label = _parse_critique_output(out)
                    return dec, rsn, ct, out, drift_label
            except Exception as e:
                print(f"  [{self.name}] ⚠️ coordinator.critique_subgoal failed: {e}")

        # ── 2) Fallback: call build_coordinator_critique_prompt directly. ──
        try:
            from agent.prompt import build_coordinator_critique_prompt  # type: ignore
        except Exception:
            build_coordinator_critique_prompt = None  # type: ignore

        if build_coordinator_critique_prompt is None:
            return "PASS", "", "Appropriate subgoal.", "(no critique prompt builder available)", ""

        if self.name == "Chef":
            chef_sg = subgoal
            asst_sg = self._get_context_subgoal_for_agent(self.teammate)
        else:
            asst_sg = subgoal
            chef_sg = self._get_context_subgoal_for_agent(self.teammate)

        role_chef = ROLE_RULES.get("Chef", "")
        role_assistant = ROLE_RULES.get("Assistant", "")

        try:
            prompt = build_coordinator_critique_prompt(
                agent_name=self.name,
                recipe_info=recipe_info,
                state_text=state_text,
                role_chef=role_chef,
                role_assistant=role_assistant,
                chef_subgoal=chef_sg,
                assistant_subgoal=asst_sg,
            )
        except Exception as e:
            print(f"  [{self.name}] ⚠️ critique prompt build failed: {e}")
            return "PASS", "", "Appropriate subgoal.", "", ""

        raw = ""
        used_coordinator_obj = False
        if self._coordinator is not None:
            for gen_attr in ("generate", "_generate", "raw_generate"):
                gen_fn = getattr(self._coordinator, gen_attr, None)
                if callable(gen_fn):
                    try:
                        raw = gen_fn(prompt, max_new_tokens=self.critique_max_new_tokens)
                        used_coordinator_obj = True
                        break
                    except TypeError:
                        try:
                            raw = gen_fn(prompt)
                            used_coordinator_obj = True
                            break
                        except Exception:
                            pass
                    except Exception:
                        pass

        if not used_coordinator_obj:
            try:
                self.planner_hf.set_adapter("coordinator")
                raw = self.planner_hf.generate(
                    prompt, max_new_tokens=self.critique_max_new_tokens,
                )
            except Exception as e:
                print(f"  [{self.name}] ⚠️ coordinator adapter generate failed: {e}")
                return "PASS", "", "Appropriate subgoal.", "", ""
            finally:
                try:
                    self.planner_hf.set_adapter("planner")
                except Exception:
                    pass

        decision, reason, critique_text, drift_label = _parse_critique_output(raw or "")
        return decision, reason, critique_text, raw or "", drift_label

    def _planner_refine_subgoal(
        self, state, prev_subgoal: str, critique_text: str,
    ) -> str:
        """
        Hand the coordinator feedback to the planner and ask for a refine.
        """
        player = state.players[self.agent_index]
        partner = state.players[1 - self.agent_index]
        holding = player.held_object.name if player.held_object else "nothing"
        partner_holding = partner.held_object.name if partner.held_object else "nothing"

        recipe_info = ""
        if self.name == "Chef" and hasattr(self, "recipe") and self.recipe:
            for k, v in self.recipe.items():
                recipe_info += f"{v}\n"

        state_text = self.generate_state_prompt(state)

        base_shared_ctx = self._build_shared_context(
            state_text, holding, partner_holding, recipe_info,
        )

        try:
            from agent.prompt import append_critique_to_ctx  # type: ignore
            shared_ctx = append_critique_to_ctx(
                base_shared_ctx, prev_subgoal, critique_text,
            )
        except Exception as e:
            print(
                f"  [{self.name}] ⚠️ append_critique_to_ctx import failed: {e} "
                f"— using inline fallback"
            )
            shared_ctx = (
                (base_shared_ctx or "").rstrip()
                + f"\n\n[Previous Subgoal Feedback]\n"
                + f"Your last attempt: \"{prev_subgoal}\"\n"
                + critique_text.strip()
            )

        if self.name == "Chef":
            prompt = build_planner_chef_prompt(
                self.name, shared_ctx, recipe_info, state_text,
            )
        else:
            prompt = build_planner_assistant_prompt(
                self.name, shared_ctx, state_text,
            )

        self.planner_hf.set_adapter("planner")
        raw_output = self.planner_hf.generate(prompt, max_new_tokens=80)

        analysis, subgoal, assistant_task = parse_sys1_output(raw_output, self.name)

        self.planner_train_data.append({
            "prompt": prompt,
            "subgoal": subgoal,
            "analysis": analysis,
            "raw_output": raw_output,
            "state_text": state_text,
            "shared_context": shared_ctx,
            "timestep": self.current_timestep,
            "has_errors": len(self._error_history) > 0,
            "outcome": "pending",
            "is_refine": True,
            "prev_subgoal": prev_subgoal,
            "critique_text": critique_text,
        })

        if not subgoal:
            subgoal = prev_subgoal or "wait and observe the current state"

        return subgoal

    # ──────────────────────────────────────
    # Action queue filling (Actor calls)
    # ──────────────────────────────────────

    def _fill_action_queue(self, state):
        """Actor call -> push actions into the queue."""
        status, reason, actions_chunk, raw = self._actor_get_plan_chunk(state)

        if status == "SUBGOAL_DONE":
            print(f"  [{self.name}] 🏁 Actor says subgoal done: {reason}")

            # Even if done=True, an accompanying action must be executed first.
            if actions_chunk:
                for a in actions_chunk:
                    self._action_queue.append(a)
                self._pending_subgoal_done_after_action = True
                self._pending_subgoal_done_reason = reason or "Actor returned done=True"
                print(f"  [{self.name}] 📦 Final action queue loaded: {list(self._action_queue)}")
                return

            # done=True with no action -> finish the subgoal immediately.
            if self.planner_train_data:
                self.planner_train_data[-1]["outcome"] = "done"
            if self.actor_train_data:
                self.actor_train_data[-1]["reward"] = self.REWARD_SUBGOAL_DONE

            self._finalize_current_subgoal_record(
                state, done=True, termination="subgoal_done_actor"
            )

            self._generate_new_subgoal(state, clear_errors=True)
            status, reason, actions_chunk, raw = self._actor_get_plan_chunk(state)

            if status == "SUBGOAL_DONE":
                if actions_chunk:
                    for a in actions_chunk:
                        self._action_queue.append(a)
                    self._pending_subgoal_done_after_action = True
                    self._pending_subgoal_done_reason = reason or "Actor returned done=True"
                    print(f"  [{self.name}] 📦 Final action queue loaded: {list(self._action_queue)}")
                    return
                self._action_queue.append("wait(1)")
                return

            self._generate_new_subgoal(state, clear_errors=False)
            print(f"\n  [{self.name}] 🎯 Regenerated subgoal: \"{self._current_subgoal}\"")
            status, reason, actions_chunk, raw = self._actor_get_plan_chunk(state)

            if status == "SUBGOAL_DONE":
                if actions_chunk:
                    for a in actions_chunk:
                        self._action_queue.append(a)
                    self._pending_subgoal_done_after_action = True
                    self._pending_subgoal_done_reason = reason or "Actor returned done=True"
                    print(f"  [{self.name}] 📦 Final action queue loaded: {list(self._action_queue)}")
                    return
                print(f"  [{self.name}] ℹ️ Ignoring Actor SUBGOAL_DONE after regen")
                self._action_queue.append("wait(1)")
                return

        for a in actions_chunk:
            self._action_queue.append(a)

        if not self._action_queue:
            self._action_queue.append("wait(1)")

        print(f"  [{self.name}] 📦 Action queue loaded: {list(self._action_queue)}")

    # ──────────────────────────────────────
    # Execution (validate + path planning)
    # ──────────────────────────────────────

    def _execute_ml_action(self, state, start_pos_and_or):
        is_v110 = pkg_resources.get_distribution("overcooked_ai").version == "1.1.0"

        # Validate on a fresh ml_action.
        if self.current_ml_action_steps == 0:
            self.failed_message = self.validate_current_ml_action(state)
            if "success" not in self.failed_message:
                print(
                    f"  [{self.name}] ❌ Validation failed for "
                    f"'{self.current_ml_action}': {self.failed_message.strip()}"
                )
                self._clear_action_queue()
                self.current_ml_action = "wait(1)"
                self.time_to_wait = 1

        # wait / recipe handling
        if "wait" in str(self.current_ml_action) or "recipe" in str(self.current_ml_action):
            self.current_ml_action_steps += 1
            self.time_to_wait -= 1
            self._consecutive_waits += 1
            chosen_action = (0, 0)

            if self.auto_unstuck and self.prev_state is not None:
                if state.players == self.prev_state.players:
                    partner_idx = 1 - self.agent_index

                    partner_ml = None
                    if self.teammate is not None:
                        partner_ml = getattr(self.teammate, "current_ml_action", None)
                    if partner_ml is None and state.ml_actions and len(state.ml_actions) > partner_idx:
                        partner_ml = state.ml_actions[partner_idx]

                    partner_wants_to_move = (
                        partner_ml is not None
                        and "wait" not in str(partner_ml)
                        and "recipe" not in str(partner_ml)
                    )

                    if partner_wants_to_move:
                        ai_version = pkg_resources.get_distribution("overcooked_ai").version
                        my_pos = state.players[self.agent_index].position
                        partner_pos = state.players[partner_idx].position

                        # Check if yielding actually helps the partner.
                        helps_partner = False
                        try:
                            partner_motion_goals = self.teammate.find_motion_goals(state)
                        except Exception:
                            partner_motion_goals = []

                        if partner_motion_goals:
                            partner_pos_and_or = state.players_pos_and_or[partner_idx]
                            for goal in partner_motion_goals:
                                if self.mlam.motion_planner.is_valid_motion_start_goal_pair(
                                    partner_pos_and_or, goal
                                ):
                                    helps_partner = True
                                    break

                        if not helps_partner:
                            print(
                                f"  [{self.name}] 🚪 Wait-yield skipped "
                                f"(partner unreachable to goals — wall/separation)"
                            )
                        else:
                            if self.agent_index == 0:
                                joint_actions = list(itertools.product(
                                    Action.ALL_ACTIONS, [Action.STAY]))
                            else:
                                joint_actions = list(itertools.product(
                                    [Action.STAY], Action.ALL_ACTIONS))

                            unblocking_joint_actions = []
                            for j_a in joint_actions:
                                if (j_a == (Action.INTERACT, Action.STAY)
                                        or j_a == (Action.STAY, Action.INTERACT)):
                                    continue
                                try:
                                    if ai_version == "1.1.0":
                                        new_state, _ = self.mlam.mdp.get_state_transition(state, j_a)
                                    else:
                                        new_state, _, _ = self.mlam.mdp.get_state_transition(state, j_a)
                                except Exception:
                                    continue
                                new_my_pos = new_state.players[self.agent_index].position
                                if new_my_pos == my_pos:
                                    continue
                                if new_my_pos == partner_pos:
                                    continue
                                unblocking_joint_actions.append((j_a, new_my_pos))

                            if unblocking_joint_actions:
                                def dist_from_partner(item):
                                    _, np_pos = item
                                    return abs(np_pos[0] - partner_pos[0]) + abs(np_pos[1] - partner_pos[1])

                                unblocking_joint_actions.sort(key=dist_from_partner, reverse=True)
                                best_j_a, best_pos = unblocking_joint_actions[0]
                                chosen_action = best_j_a[self.agent_index]
                                print(
                                    f"  [{self.name}] 🚪 Wait-yield: {chosen_action} "
                                    f"(my_pos {my_pos} → {best_pos}, partner @ {partner_pos}, "
                                    f"partner_ml={partner_ml})"
                                )
                            else:
                                print(f"  [{self.name}] 🚪 Wait-yield: no movable direction")

            self.prev_state = state
            return (chosen_action, {}) if is_v110 else (chosen_action, "")

        # Motion-goal search.
        possible_motion_goals = self.find_motion_goals(state)
        current_motion_goal, chosen_action = self.choose_motion_goal(
            start_pos_and_or, possible_motion_goals, state
        )

        # auto_unstuck.
        if self.auto_unstuck and chosen_action != Action.INTERACT:
            if (self.prev_state is not None
                    and state.players == self.prev_state.players):
                if self.agent_index == 0:
                    joint_actions = list(itertools.product(
                        Action.ALL_ACTIONS, [Action.STAY]))
                elif self.agent_index == 1:
                    joint_actions = list(itertools.product(
                        [Action.STAY], Action.ALL_ACTIONS))
                else:
                    raise ValueError("Player index not recognized")

                ai_version = pkg_resources.get_distribution("overcooked_ai").version
                unblocking_joint_actions = []
                for j_a in joint_actions:
                    if (j_a != (Action.INTERACT, Action.STAY)
                            and j_a != (Action.STAY, Action.INTERACT)):
                        try:
                            if ai_version == "1.1.0":
                                new_state, _ = self.mlam.mdp.get_state_transition(state, j_a)
                            else:
                                new_state, _, _ = self.mlam.mdp.get_state_transition(state, j_a)
                        except Exception:
                            continue

                        if (new_state.players_pos_and_or
                                != self.prev_state.players_pos_and_or):
                            unblocking_joint_actions.append(j_a)

                unblocking_joint_actions.append((Action.STAY, Action.STAY))
                chosen_action = unblocking_joint_actions[
                    np.random.choice(len(unblocking_joint_actions))
                ][self.agent_index]

                self._deadlock_attempts += 1
                print(
                    f"  [{self.name}] 🚧 Auto-unstuck: chose {chosen_action} "
                    f"(attempt {self._deadlock_attempts})"
                )

        # Fall back to wait(1) when chosen_action is None.
        self.prev_state = state
        if chosen_action is None:
            self.current_ml_action = "wait(1)"
            self.time_to_wait = 1
            chosen_action = Action.STAY

        if self.current_ml_action_steps == 0:
            self.current_ml_action_steps = 1

        if is_v110:
            return chosen_action, {}
        else:
            if "pickup" in str(self.current_ml_action):
                return chosen_action, self.parse_action_params[0]
            elif any(s in str(self.current_ml_action) for s in self.mdp.interact_actions):
                return chosen_action, "[START]"
            else:
                return chosen_action, ""

    # ──────────────────────────────────────
    # Validation / completion check
    # ──────────────────────────────────────

    def check_current_ml_action_done(self, state) -> bool:
        """Check whether self.current_ml_action has finished."""
        action, params = self.parse_params_in_action(self.current_ml_action)
        self.parse_action_params = params
        player = state.players[self.agent_index]

        if "pickup" in self.current_ml_action:
            return (
                player.has_object()
                and player.get_object().name == self.parse_action_params[0]
            )
        elif any(s in self.current_ml_action for s in self.mdp.interact_actions):
            return (
                self.parse_action_params[0]
                in self.mdp.get_utensil_states(state)["cooking"]
                or state.error_message != []
            )
        elif "place" in self.current_ml_action:
            return not player.has_object()
        elif "fill" in self.current_ml_action:
            return player.held_object is not None and self.order in player.held_object.name
        elif "put" in self.current_ml_action:
            return not player.has_object()
        elif "deliver" in self.current_ml_action:
            return not player.has_object()
        elif "recipe" in self.current_ml_action:
            chef = self if self.actor == "chef" else self.teammate
            if self.actor == "chef":
                if self.time_to_wait == 0:
                    self.load_recipe_test()
                else:
                    self.time_to_wait -= 1
            return self.order in chef.recipe
        elif "wait" in self.current_ml_action:
            return self.time_to_wait <= 0
        return False

    def check_pickup_food_dish(self, food: str, utensil: str) -> bool:
        valide = True
        utensil = re.sub(r"\d+", "", utensil)
        if food in self.mdp.need_dish.keys():
            for utensil_name in self.mdp.recipes.keys():
                u = self.mdp.recipes[utensil_name]
                for f in u.keys():
                    if (food == f) and (utensil == utensil_name):
                        valide = False
        return valide or not (self.mdp.need_dish[food] == 1)

    def validate_current_ml_action(self, state) -> str:
        """Make sure self.current_ml_action exists and is valid. Returns 'success' or an error message."""
        failed_message = "success"
        if self.current_ml_action is None:
            return f"There is no action for {self.actor}.\n"
        player = state.players[self.agent_index]
        has_object = player.has_object()
        self.parse_action, self.parse_action_params = self.parse_params_in_action(
            self.current_ml_action
        )

        def valide_obj(obj):
            return player.has_object() and obj in player.get_object().name

        empty_counter = self.mdp.get_empty_counter_locations(state)
        utensil_state = self.mdp.get_utensil_states(state)

        # Action format check
        format_valide, format_error_message = self.parse_ml_action(self.current_ml_action)
        if not format_valide:
            return format_error_message
        elif "wait" in format_error_message:
            self.current_ml_action = format_error_message
            return failed_message

        # Logical soundness
        if "pickup" in self.parse_action:
            if (self.parse_action_params[1] in self.mdp.utensil_list) and (
                self.parse_action_params[1] in utensil_state["cooking"]
            ):
                return (
                    f"{self.actor} can not pick up {self.parse_action_params[0]} "
                    f"from {self.parse_action_params[1]}. The utensil "
                    f"{self.parse_action_params[1]} is cooking, and you should wait for it to be ready.\n"
                )
            if not self.check_pickup_food_dish(
                self.parse_action_params[0], self.parse_action_params[1]
            ):
                return (
                    f"{self.actor} can not pick up {self.parse_action_params[0]} "
                    f"from {self.parse_action_params[1]}. {self.order} need a dish.\n"
                )
            if self.parse_action_params[0] in self.mdp.utensil_list:
                return (
                    "You can not move utensil. It is fixed! If you can not access utensil, "
                    "you should use counter as transfer station\n"
                )
            flag2 = len(self.find_motion_goals(state)) == 0
            if flag2:
                failed_message = (
                    f"{self.actor} can not reach the destination. Please check if the destination "
                    f"is in your space. Please check if you can interact it. You can let your teammate "
                    f"pick the ingredient from utensil and put it on the counter, then pick up the "
                    f"ingredient from the counter.\n"
                )
                if "counter" in self.parse_action_params:
                    failed_message = (
                        f"There is no {self.parse_action_params[0]} on counter {self.actor} can visit."
                        + (
                            "Assistant can directly pick ingredients from dispenser.\n"
                            if self.actor == "assistant"
                            else "If assistant is already preparing ingredient for you, you should wait.\n"
                        )
                    )
                elif "dispenser" in self.parse_action_params[1] and self.actor == "chef":
                    failed_message = (
                        "Chef can not directly access dispenser. "
                        "Chef can gain ingredients with the help of assistant."
                    )
            elif has_object:
                failed_message = (
                    f"There is object in {self.actor}'s hand, so can not pick other thing.\n"
                )
            elif (
                (self.parse_action_params[1] in utensil_state["empty"])
                or (self.parse_action_params[1] in self.mdp.utensil_list)
                and (
                    self.parse_action_params[0]
                    != self.mdp.utensil_state_dict[self.parse_action_params[1]]["soup"].state[0]
                )
            ):
                failed_message = (
                    f"There is no {self.parse_action_params[0]} in {self.parse_action_params[1]}, "
                    f"please check the item you want to pick up.\n"
                )
            return failed_message + "\n"

        elif "put" in self.current_ml_action:
            if self.parse_action_params[0] in utensil_state["cooking"]:
                return (
                    f"{self.actor} can not put obj into {self.parse_action_params[0]}. "
                    f"The utensil {self.parse_action_params[0]} is cooking, and you should wait for it to be ready.\n"
                )
            if self.parse_action_params[0] in utensil_state["ready"]:
                return (
                    f"{self.actor} can not put obj into {self.parse_action_params[0]}. "
                    f"The utensil {self.parse_action_params[0]} is ready, and you should pick up it "
                    f"or fill with dish according to the recipe.\n"
                )

            if self.parse_action_params[0] in utensil_state["empty"]:
                self.mdp.utensil_state_dict[self.parse_action_params[0]]["order"] = self.order

            flag2 = len(self.find_motion_goals(state)) == 0
            if flag2:
                failed_message = (
                    f"{self.actor} can not reach the {self.parse_action_params[0]}. "
                    f"Please check if you can interact it. You can put ingredient on the counter, "
                    f"then let your teammate pick the ingredient from counter and put it into utensil.\n"
                )
            elif len(empty_counter) == 0:
                failed_message = "There is no empty counter to place object.\n"
            elif (
                self.parse_action_params[0] in utensil_state["ready"]
                or self.parse_action_params[0] in utensil_state["cooking"]
            ):
                failed_message = (
                    f"{self.parse_action_params[0]} is busy. You can not add more ingredients in it.\n"
                )
            elif not player.has_object():
                failed_message = (
                    f"There is no object in {self.actor}'s hand, so can not put it on "
                    f"{self.parse_action_params[0]}.\n"
                )
            elif player.get_object().name == "dish":
                failed_message = (
                    "You can not put dish into any utensil. Dish can only be placed on counter.\n"
                )
            return failed_message

        elif "place_obj_on_counter" in self.current_ml_action:
            if not has_object:
                failed_message = (
                    f"There is no object in {self.actor}'s hand, so can not place object on counter.\n"
                )
            elif len(empty_counter) == 0:
                failed_message = "There is no empty counter to place object.\n"
            return failed_message

        elif "fill" in self.current_ml_action:
            if self.mdp.need_dish[self.order] == 0:
                return (
                    f"{self.order} does not need dish. Please directly pick cooked food from "
                    f"utensil and deliver it to the service location.\n"
                )
            elif not (
                self.parse_action_params[0] in utensil_state["ready"]
                or self.parse_action_params[0] in utensil_state["cooking"]
            ):
                failed_message = (
                    f"{self.parse_action_params[0]} is not ready or cooking for filled.\n"
                )
            return (
                "There is no dish in hand.\n"
                if (not valide_obj("dish") and self.mdp.need_dish[self.order] == 1)
                else failed_message
            )

        elif "deliver" in self.current_ml_action:
            has_soup = False
            for s in self.mdp.need_dish.keys():
                if valide_obj(s):
                    has_soup = True
            if not has_soup:
                if has_object:
                    return (
                        "Item in your hand is not finished food. You should put it on counter or right "
                        "utensil first. Then check whether the order need dish to fill with. If it need "
                        "a dish, you should ask assistant for a dish and then you fill dish with food "
                        "from utensil. If not, you can directly pick up food from utensil. Finally you "
                        "can deliver soup again.\n"
                    )
                else:
                    return (
                        "Your hand is empty. You should check whether the order need dish to fill with "
                        "first. If it need a dish, you should ask assistant for a dish and then you "
                        "fill dish with food from utensil. If not, you can directly pick up food from "
                        "utensil. Finally you can deliver soup again.\n"
                    )
            else:
                return failed_message

        elif any(s in self.parse_action for s in self.mdp.interact_actions):
            flag2 = len(self.find_motion_goals(state)) == 0
            if flag2:
                return (
                    f"{self.actor} can not reach the {self.parse_action_params[0]}. "
                    f"Please check if the utensil is in your space.\n"
                )
            if self.parse_action_params[0] in utensil_state["empty"]:
                failed_message = (
                    f"Ingredients in {self.parse_action_params[0]} are not enough to begin the operation.\n"
                )
            elif (
                self.parse_action_params[0] in utensil_state["ready"]
                or self.parse_action_params[0] in utensil_state["cooking"]
            ):
                failed_message = (
                    f"{self.parse_action_params[0]} is busy. You can not operate it.\n"
                )
            elif has_object:
                failed_message = (
                    f"There is object in {self.actor}'s hand, so can not interact with utensil.\n"
                )
            return failed_message

        elif "check_recipe" in self.current_ml_action:
            if self.actor != "chef":
                failed_message = "Assistant can not check recipe. Only chef can do it.\n"
            elif self.order in self.recipe.keys():
                failed_message = (
                    "You have got the recipe before. Look at the <Recipe need to know> part.\n"
                )
            else:
                self.time_to_wait = 2
            return failed_message

        elif "wait" in self.current_ml_action:
            match = re.search(r"\d+", self.current_ml_action)
            number = match.group() if match else 30
            return (
                failed_message
                if 0 < int(number) <= 20
                else "Wait time is not valid.\n"
            )

        else:
            raise ValueError("Wrong action")

    # ──────────────────────────────────────
    # Low-level motion planning (Controller)
    # ──────────────────────────────────────

    def find_shared_counters(self, state, mlam):
        counter_dicts = query_counter_states(self.mdp, state)
        counter_list = get_intersect_counter(
            state.players_pos_and_or[self.agent_index],
            state.players_pos_and_or[1 - self.agent_index],
            self.mdp,
            self.mlam,
        )
        print("counter_list = {}".format(counter_list))
        lis = [i for i in counter_list if counter_dicts[i] == " "]
        return mlam._get_ml_actions_for_positions(lis)

    def find_motion_goals(self, state):
        am = self.mlam
        motion_goals = []
        player = state.players[self.agent_index]
        counter_objects = self.mdp.get_counter_objects_dict(
            state, list(self.mdp.terrain_pos_dict["X"])
        )
        self.parse_action, self.parse_action_params = self.parse_params_in_action(
            self.current_ml_action
        )

        if "pick" in self.current_ml_action:
            motion_goals = am.pickup_obj_actions(
                state,
                self.parse_action_params[0],
                self.parse_action_params[1],
                self.agent_index,
                counter_objects,
            )
        elif "add_toast" in self.current_ml_action:
            motion_goals = am.pickup_obj_actions(
                state, "toast", "counter", self.agent_index, counter_objects
            )
        elif "put" in self.current_ml_action:
            motion_goals = am.go_to_utensil_actions(
                state, self.parse_action_params[0], self.agent_index
            )
        elif "place_obj_on_counter" in self.current_ml_action:
            motion_goals = self.find_shared_counters(state, self.mlam)
            if len(motion_goals) == 0:
                motion_goals = am.place_obj_on_counter_actions(state)
        elif "fill_dish_with_food" in self.current_ml_action:
            motion_goals = am.go_to_utensil_actions(
                state, self.parse_action_params[0], self.agent_index
            )
        elif "deliver_soup" in self.current_ml_action:
            motion_goals = am.deliver_soup_actions()
        elif any(s in self.parse_action for s in ["cook", "cut", "stir", "bake"]):
            motion_goals = am.go_to_utensil_actions(
                state, self.parse_action_params[0], self.agent_index
            )
        elif "wait" in self.current_ml_action:
            motion_goals = am.wait_actions(player)
        else:
            raise ValueError("Invalid action: {}".format(self.current_ml_action))

        motion_goals = [
            mg for mg in motion_goals
            if self.mlam.motion_planner.is_valid_motion_start_goal_pair(
                player.pos_and_or, mg
            )
        ]
        return motion_goals

    def choose_motion_goal(self, start_pos_and_or, motion_goals, state=None):
        if self.controller_mode == "new":
            chosen_goal, chosen_goal_action = self.get_lowest_cost_action_and_goal_new(
                start_pos_and_or, motion_goals, state
            )
        else:
            chosen_goal, chosen_goal_action = self.get_lowest_cost_action_and_goal(
                start_pos_and_or, motion_goals
            )
        return chosen_goal, chosen_goal_action

    def get_lowest_cost_action_and_goal(self, start_pos_and_or, motion_goals):
        min_cost = np.Inf
        best_action, best_goal = None, None
        for goal in motion_goals:
            action_plan, _, plan_cost = self.mlam.motion_planner.get_plan(
                start_pos_and_or, goal
            )
            if plan_cost < min_cost:
                best_action = action_plan[0]
                min_cost = plan_cost
                best_goal = goal
        return best_goal, best_action

    def get_lowest_cost_action_and_goal_new(self, start_pos_and_or, motion_goals, state):
        min_cost = np.Inf
        best_action, best_goal = None, None
        for goal in motion_goals:
            action_plan, plan_cost = self.real_time_planner(start_pos_and_or, goal, state)
            if plan_cost < min_cost:
                best_action = action_plan
                min_cost = plan_cost
                best_goal = goal
        if best_action is None:
            if np.random.rand() < 0.5:
                return None, Action.STAY
            else:
                return self.get_lowest_cost_action_and_goal(start_pos_and_or, motion_goals)
        return best_goal, best_action

    def real_time_planner(self, start_pos_and_or, goal, state):
        terrain_matrix = {
            "matrix": copy.deepcopy(self.mlam.mdp.terrain_mtx),
            "height": len(self.mlam.mdp.terrain_mtx),
            "width": len(self.mlam.mdp.terrain_mtx[0]),
        }
        other_pos_and_or = state.players_pos_and_or[1 - self.agent_index]
        action_plan, plan_cost = find_path(
            start_pos_and_or, other_pos_and_or, goal, terrain_matrix
        )
        return action_plan, plan_cost

    # ──────────────────────────────────────
    # Planner: subgoal generation
    # ──────────────────────────────────────

    def _planner_get_subgoal(self, state) -> str:
        """Planner: generate a subgoal from the shared context."""
        print(f"\n### [{self.name}] [Planner] Subgoal Generation")

        player = state.players[self.agent_index]
        partner = state.players[1 - self.agent_index]
        holding = player.held_object.name if player.held_object else "nothing"
        partner_holding = partner.held_object.name if partner.held_object else "nothing"

        # Recipe: only the Chef has it.
        recipe_info = ""
        if self.name == "Chef" and hasattr(self, "recipe") and self.recipe:
            for k, v in self.recipe.items():
                recipe_info += f"{v}\n"

        state_text = self.generate_state_prompt(state)
        shared_ctx = self._build_shared_context(
            state_text, holding, partner_holding, recipe_info
        )

        if self.name == "Chef":
            prompt = build_planner_chef_prompt(self.name, shared_ctx, recipe_info, state_text)
        else:
            prompt = build_planner_assistant_prompt(self.name, shared_ctx, state_text)

        self.planner_hf.set_adapter("planner")
        raw_output = self.planner_hf.generate(prompt, max_new_tokens=50)

        analysis, subgoal, assistant_task = parse_sys1_output(raw_output, self.name)

        if not subgoal:
            subgoal = "wait and observe the current state"

        return subgoal

    # ──────────────────────────────────────
    # Shared Context
    # ──────────────────────────────────────

    def _build_shared_context(
        self, state: str, holding: str, partner_holding: str, recipe_info: str,
    ) -> str:
        """Build the shared context (via coordinator LLM when available)."""
        if self._coordinator is not None:
            return self._build_shared_context_with_coordinator(
                state, holding, partner_holding, recipe_info
            )
        return ""

    def _get_context_subgoal_for_agent(self, agent) -> str:
        if agent is None:
            return "(none)"
        current = getattr(agent, "_current_subgoal", "") or ""
        previous = getattr(agent, "_previous_subgoal", "") or ""
        if current.strip():
            return current.strip()
        if previous.strip():
            return previous.strip()
        return "(not started)"

    def _build_shared_context_with_coordinator(
        self, state: str, holding: str, partner_holding: str, recipe_info: str,
    ) -> str:
        recipe = recipe_info or ""
        if not recipe and self.teammate is not None:
            if hasattr(self.teammate, "recipe") and self.teammate.recipe:
                for k, v in self.teammate.recipe.items():
                    recipe += f"{v}\n"

        if self.name == "Chef":
            chef_sg = self._get_context_subgoal_for_agent(self)
            asst_sg = self._get_context_subgoal_for_agent(self.teammate)
        else:
            asst_sg = self._get_context_subgoal_for_agent(self)
            chef_sg = self._get_context_subgoal_for_agent(self.teammate)

        self._coordinator_call_stats["shared_context"] += 1
        self._coordinator_call_stats["total"] += 1

        return self._coordinator.generate_shared_context(
            order_name=getattr(self, "order", "") or "",
            recipe_info=recipe,
            chef_subgoal=chef_sg,
            assistant_subgoal=asst_sg,
            kitchen_text=state,
            observer=self.name,
            prev_shared_ctx=self._coordinator.get_last_context() or "",
        )

    # ──────────────────────────────────────
    # Actor: action planning
    # ──────────────────────────────────────

    def _parse_actor_done_flag(self, raw: str):
        """Read `done: true/false` directly from the actor output."""
        if not raw:
            return None
        m = re.search(r"(?im)^\s*done\s*[:=]\s*(true|false)\s*$", raw)
        if not m:
            return None
        return m.group(1).lower() == "true"

    def _actor_get_plan_chunk(self, state) -> Tuple[str, str, List[str], str]:
        """The Actor produces the next action chunk."""
        player = state.players[self.agent_index]
        holding = player.held_object.name if player.held_object else "nothing"
        state_details = self.generate_state_prompt(state)

        prompt = build_actor_prompt(state_details, self._current_subgoal)

        self.actor_hf.set_adapter("actor")
        raw = self.actor_hf.generate(prompt, max_new_tokens=30)
        self._last_plan_raw = raw
        print(f"  [{self.name} Actor raw]: {raw}")

        status, reason, actions = parse_sys2_status_and_chunk(
            raw=raw,
            parse_ml_action_fn=self.parse_ml_action,
            max_actions=self.ACTION_QUEUE_MAX_SIZE,
            agent_name=self.name,
            current_subgoal=self._current_subgoal,
            error_history=self._error_history,
        )

        done_flag = self._parse_actor_done_flag(raw)
        if done_flag is True:
            status = "SUBGOAL_DONE"
            reason = reason or "Actor returned done=True"
        elif done_flag is False:
            status = "CONTINUE"
            reason = reason or "Actor returned done=False"

        self._last_actor_status = status
        self._last_actor_reason = reason

        self.actor_train_data.append({
            "subgoal": self._current_subgoal,
            "state": state_details,
            "holding": holding,
            "status": status,
            "reason": reason,
            "ml_action": actions[0] if actions else "wait(1)",
            "ml_action_chunk": actions,
            "timestep": self.current_timestep,
            "reward": self.REWARD_STEP,
            "raw_output": raw[:800],
        })

        return status, reason, actions, raw

    def _actor_get_action_chunk(self, state) -> List[str]:
        """Backwards-compat wrapper."""
        status, reason, actions, raw = self._actor_get_plan_chunk(state)
        if status in ("SUBGOAL_DONE", "IMPOSSIBLE"):
            return []
        return actions

    def _actor_get_action(self, state) -> str:
        """Backwards-compat single-action wrapper."""
        status, reason, actions, raw = self._actor_get_plan_chunk(state)
        if status != "CONTINUE":
            return "wait(1)"
        return actions[0] if actions else "wait(1)"

    # ──────────────────────────────────────
    # State snapshots
    # ──────────────────────────────────────

    def _capture_subgoal_snapshot(self, state) -> Dict[str, Any]:
        """Snapshot used to judge subgoal completion."""
        player = state.players[self.agent_index]
        holding = player.held_object.name if player.held_object else None
        snapshot: Dict[str, Any] = {
            "holding": holding,
            "counter_items": [],
            "utensil_states": {},
            "orders": list(getattr(state, "current_k_order", []) or []),
        }
        try:
            cs = query_counter_states(self.mdp, state)
            snapshot["counter_items"] = sorted(
                [obj for obj in cs.values() if obj != " "], key=str
            )
        except Exception:
            pass
        try:
            if hasattr(self.mdp, "get_utensil_states"):
                us = self.mdp.get_utensil_states(state)
                compact = {}
                for key, value in us.items():
                    if isinstance(value, list):
                        compact[key] = sorted([str(v) for v in value])
                    else:
                        compact[key] = value
                snapshot["utensil_states"] = compact
        except Exception:
            pass
        return snapshot

    def _snapshot_to_text(self, snapshot: Dict[str, Any]) -> str:
        if not snapshot:
            return "(none)"
        parts = [
            f"holding={snapshot.get('holding', None)}",
            f"counter_items={snapshot.get('counter_items', [])}",
            f"utensil_states={snapshot.get('utensil_states', {})}",
            f"orders={snapshot.get('orders', [])}",
        ]
        return "\n".join(parts)

    def _serialize_env_state(self, state) -> Dict[str, Any]:
        """Capture the state-at-execution into a dataset-friendly dict."""
        data: Dict[str, Any] = {
            "timestep": getattr(state, "timestep", None),
            "layout": getattr(self, "layout", None),
            "orders": list(getattr(state, "current_k_order", []) or []),
            "state_prompt": self.generate_state_prompt(state),
            "agents": [],
            "ml_actions": list(getattr(state, "ml_actions", []) or []),
        }

        try:
            for idx, p in enumerate(state.players):
                held = p.held_object.name if getattr(p, "held_object", None) else None
                pos_and_or = None
                try:
                    pos_and_or = state.players_pos_and_or[idx]
                except Exception:
                    pass
                data["agents"].append({
                    "agent_index": idx,
                    "held_object": held,
                    "pos_and_or": pos_and_or,
                })
        except Exception:
            pass

        try:
            cs = query_counter_states(self.mdp, state)
            data["counter_objects"] = {str(k): str(v) for k, v in cs.items() if v != " "}
        except Exception:
            data["counter_objects"] = {}

        try:
            if hasattr(self.mdp, "get_utensil_states"):
                us = self.mdp.get_utensil_states(state)
                compact = {}
                for key, value in us.items():
                    if isinstance(value, list):
                        compact[key] = [str(v) for v in value]
                    else:
                        compact[key] = str(value)
                data["utensil_states"] = compact
            else:
                data["utensil_states"] = {}
        except Exception:
            data["utensil_states"] = {}

        return data

    def _start_subgoal_record(self, state, subgoal: str):
        snapshot = self._serialize_env_state(state)
        self._current_subgoal_record = {
            "agent_name": self.name,
            "agent_index": self.agent_index,
            "timestep_start": self.current_timestep,
            "subgoal": subgoal,
            "state_start": snapshot,
            "state_end": None,
            "actions": [],
            "action_count": 0,
            "done": False,
            "reward": 0.0,
            "termination": "pending",
            "planner_outcome": "pending",
        }

    def _record_action_step(self, state, ml_action: str):
        if self._current_subgoal_record is None:
            return
        self._current_subgoal_record["actions"].append({
            "timestep": self.current_timestep,
            "ml_action": ml_action,
            "state": self._serialize_env_state(state),
        })
        self._current_subgoal_record["action_count"] = len(
            self._current_subgoal_record["actions"]
        )

    def _finalize_current_subgoal_record(self, state, done: bool, termination: str):
        if self._current_subgoal_record is None:
            return

        prev_sg = self._current_subgoal_record.get("subgoal", "") or self._current_subgoal
        if prev_sg:
            self._previous_subgoal = prev_sg

        self._current_subgoal_record["state_end"] = self._serialize_env_state(state)
        self._current_subgoal_record["done"] = bool(done)
        self._current_subgoal_record["termination"] = termination
        self._current_subgoal_record["planner_outcome"] = "done" if done else termination
        self._current_subgoal_record["reward"] = (
            self.REWARD_SUBGOAL_DONE if done else 0.0
        )
        self.trajectory_dataset.append(copy.deepcopy(self._current_subgoal_record))
        self._current_subgoal_record = None

    def export_dataset_jsonl(self, output_path: str):
        with open(output_path, "w", encoding="utf-8") as f:
            for row in self.trajectory_dataset:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ──────────────────────────────────────
    # Per-subgoal reward shaping
    # ──────────────────────────────────────

    def _get_subgoal_reward(self, subgoal: str) -> float:
        sg = subgoal.lower()
        if "wait" in sg:
            return 0.0
        if "pick up" in sg or "pickup" in sg:
            return self.REWARD_SUBGOAL_DONE
        if "put" in sg and any(u in sg for u in ["oven", "pot", "chopping", "blender"]):
            return self.REWARD_SUBGOAL_DONE * 1.5
        if "place" in sg and "counter" in sg:
            return self.REWARD_SUBGOAL_DONE * 0.5
        if any(a in sg for a in ["cook", "bake", "cut", "stir"]):
            return self.REWARD_SUBGOAL_DONE * 1.5
        if "deliver" in sg:
            return self.REWARD_SUBGOAL_DONE * 3.0
        return self.REWARD_SUBGOAL_DONE * 0.3

    # ──────────────────────────────────────
    # Training-data accessors
    # ──────────────────────────────────────

    def get_planner_train_data(self) -> List[Dict]:
        return self.planner_train_data

    def get_trajectory_dataset(self) -> List[Dict]:
        return self.trajectory_dataset

    def get_actor_train_data(self) -> List[Dict]:
        return self.actor_train_data

    def get_critique_train_data(self) -> List[Dict]:
        return self.critique_train_data

    def get_critique_stats(self) -> Dict[str, int]:
        return dict(self._critique_stats)

    def get_coordinator_train_data(self) -> List[Dict]:
        if self._coordinator is not None:
            return self._coordinator.get_train_data()
        return []

    def clear_train_data(self):
        self.planner_train_data = []
        self.actor_train_data = []
        self.critique_train_data = []
        self._completed_actions = []
        self._current_subgoal = ""
        self._subgoal_steps = 0
        self._subgoal_errors = 0
        self._subgoal_start_holding = None
        self._subgoal_start_kitchen = None
        self._error_history = []
        self._shared_context = {}
        self._action_queue.clear()
        self.trajectory_dataset = []
        self._current_subgoal_record = None
        self._critique_stats = {
            "total": 0, "pass": 0, "reject": 0,
            "refine_helped": 0, "refine_failed": 0,
        }
        self._drift_stats = {
            "by_type": {},
            "subgoal_episodes": [],
        }
        if self._coordinator is not None:
            self._coordinator.clear_train_data()
