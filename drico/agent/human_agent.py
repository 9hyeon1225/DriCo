"""
human_agent.py — Human-controlled agent for Overcooked.

A human types numbered menu choices each time a new ml_action is needed.
The chosen ml_action stays active until it completes (auto-repeat across
timesteps). The human's most recent action is exposed as a natural-language
"subgoal" so that a partner LLM agent reading
`self.teammate._current_subgoal` sees something like:

    "Pick up carrot from ingredient_dispenser"

instead of the raw `pickup(carrot,ingredient_dispenser)`.

Interface-compatible with HFPlannerActorAgents:
  - same constructor-style kwargs (mlam, layout, actor, ...)
  - action(state) -> (Overcooked action, parm)
  - reset(teammate) / set_agent_index(...) / set_mdp(...)
  - exposes _current_subgoal, _previous_subgoal, recipe, order, teammate,
    teammate_ml_actions, current_ml_action so partner code can read them.

Loaders / training-data accessors return empty so eval code that calls
.get_planner_train_data() etc. still works.
"""

from __future__ import annotations

import copy
import itertools
import os
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pkg_resources

from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.planning.search import (
    find_path,
    get_intersect_counter,
    query_counter_states,
)

cwd = os.getcwd()
PROMPT_DIR = os.path.join(cwd, "prompts")


# ──────────────────────────────────────────────
# ml_action -> natural-language subgoal
# ──────────────────────────────────────────────

def ml_action_to_nl_subgoal(ml_action: str) -> str:
    """Convert an ml_action string to a natural-language subgoal."""
    s = (ml_action or "").strip()
    if not s:
        return "wait and observe"

    # wait(n)
    m = re.match(r"wait\s*\(?\s*(\d+)?\s*\)?", s, re.IGNORECASE)
    if m:
        n = m.group(1) or "1"
        return f"wait for {n} step(s)"

    # pickup(obj, src)
    m = re.match(r"pickup\s*\(\s*([\w_]+)\s*,\s*([\w_]+)\s*\)", s, re.IGNORECASE)
    if m:
        obj, src = m.group(1), m.group(2)
        return f"pick up {obj} from {src}"

    # put_obj_in_utensil(utensil)
    m = re.match(r"put_obj_in_utensil\s*\(\s*([\w_]+)\s*\)", s, re.IGNORECASE)
    if m:
        u = m.group(1)
        return f"put the held object into {u}"

    # place_obj_on_counter()
    if re.match(r"place_obj_on_counter\s*\(\s*\)", s, re.IGNORECASE):
        return "place the held object on a counter"

    # fill_dish_with_food(utensil)
    m = re.match(r"fill_dish_with_food\s*\(\s*([\w_]+)\s*\)", s, re.IGNORECASE)
    if m:
        u = m.group(1)
        return f"fill the dish with food from {u}"

    # deliver_soup()
    if re.match(r"deliver_soup\s*\(\s*\)", s, re.IGNORECASE):
        return "deliver the soup to the service location"

    # check_recipe()
    if re.match(r"check_recipe\s*\(\s*\)", s, re.IGNORECASE):
        return "check the recipe"

    # interact actions: cook/cut/stir/bake/...(utensil)
    m = re.match(r"(\w+)\s*\(\s*([\w_]+)\s*\)", s)
    if m:
        verb, target = m.group(1), m.group(2)
        return f"{verb} {target}"

    return s  # fallback: raw


# ──────────────────────────────────────────────
# Action grammar (one-shot help for the human)
# ──────────────────────────────────────────────

def _build_help_text(mdp, actor: str) -> str:
    """
    Compact cheat-sheet shown once at the start of an episode (and on `h`).
    Just the action grammar — concrete suggestions are printed every turn
    via `_suggest_actions_for_state`.
    """
    interact_actions = getattr(mdp, "interact_actions", {}) or {}

    lines = []
    lines.append("")
    lines.append("  ── ACTION GRAMMAR ─────────────────────────────────────────")
    lines.append("    wait(N)                       e.g. wait(1), wait(3)   (1..5)")
    lines.append("    pickup(<obj>, <source>)       e.g. pickup(carrot, ingredient_dispenser)")
    lines.append("    put_obj_in_utensil(<utensil>) e.g. put_obj_in_utensil(pot0)")
    lines.append("    place_obj_on_counter()")
    lines.append("    fill_dish_with_food(<utensil>)")
    if interact_actions:
        verbs = ", ".join(sorted(interact_actions.keys()))
        lines.append(f"    <verb>(<utensil>)             verbs: {verbs}")
    lines.append("    deliver_soup()")
    if actor == "chef":
        lines.append("    check_recipe()                (chef only)")
    lines.append("")
    lines.append("  ── COMMANDS ───────────────────────────────────────────────")
    lines.append("    (Enter) repeat last action     r  repeat last action")
    lines.append("    h       show this help again    q  quit episode")
    lines.append("")
    lines.append("  Tip: whitespace inside () is ignored. Quote-style not needed.")
    lines.append("")
    return "\n".join(lines)


# ──────────────────────────────────────────────
# HumanAgent
# ──────────────────────────────────────────────

class HumanAgent:
    """
    Human-controlled agent. Same external surface as HFPlannerActorAgents.

    The human is prompted ONCE per ml_action (not every timestep). The
    chosen action auto-repeats across timesteps until it completes; then
    the menu shows again.

    Pressing Enter without a choice repeats the last action.
    Typing 'r' also repeats the last action.
    Typing 'q' aborts the episode (sets _episode_should_end = True).
    """

    ACTION_QUEUE_MAX_SIZE = 3  # kept for API symmetry; unused

    def __init__(
        self,
        mlam,
        layout,
        actor: str = "chef",
        auto_unstuck: bool = True,
        controller_mode: str = "new",
        agent_index: Optional[int] = None,
        outdir: Optional[str] = None,
        recipe_dir: Optional[str] = None,
        **kwargs,
    ):
        if kwargs:
            print(f"[HumanAgent] Ignoring legacy kwargs: {sorted(kwargs.keys())}")

        # Env handles
        self.mlam = mlam
        self.mdp = mlam.mdp
        self.layout = layout
        self.controller_mode = controller_mode
        self.auto_unstuck = auto_unstuck
        self.out_dir = outdir

        # Recipe folder this agent should load recipes from.
        self.recipe_dir = recipe_dir or os.path.join(PROMPT_DIR, "test", "recipe")

        # Identity
        self.agent_index = agent_index
        self.actor = actor
        self.name = "Chef" if actor == "chef" else "Assistant"
        self.teammate: Optional[Any] = None

        # Task state
        self.recipe: Dict[str, str] = {}
        self.order: str = ""
        self.state = None
        self.prev_state = None
        self.current_timestep: int = 0

        # ml_action execution state
        self.current_ml_action: Optional[str] = None
        self.current_ml_action_steps: int = 0
        self.time_to_wait: int = 0
        self.parse_action: str = ""
        self.parse_action_params: List[str] = []
        self.failed_message: str = ""

        # Teammate-visible state
        self.teammate_ml_actions: List[Dict[str, Any]] = []
        self._current_subgoal: str = ""
        self._previous_subgoal: str = ""
        self.subgoal_started_at: Optional[int] = None

        # Misc bookkeeping (kept so partner code can read it)
        self._action_queue = []  # unused but harmless
        self._completed_actions: List[str] = []
        self._episode_should_end = False
        self._last_chosen_action: Optional[str] = None

        # Help text (built lazily on first action call, once mdp is populated)
        self._help_text: str = ""
        self._help_shown: bool = False

        # Stats stubs
        self._coordinator_call_stats = {
            "shared_context": 0, "critique_initial": 0,
            "critique_refine": 0, "total": 0,
        }
        self._drift_stats = {"by_type": {}, "subgoal_episodes": []}

    # ──────────────────────────────────────
    # Lifecycle
    # ──────────────────────────────────────

    def set_agent_index(self, agent_index: int):
        self.agent_index = agent_index

    def set_mdp(self, mdp: OvercookedGridworld):
        self.mdp = mdp

    def reset(self, teammate=None):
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
        self.subgoal_started_at = None
        self._completed_actions = []
        self._episode_should_end = False
        self._last_chosen_action = None
        self._help_text = ""
        self._help_shown = False

    # ──────────────────────────────────────
    # Recipe loading
    # ──────────────────────────────────────

    def load_recipe_test(self):
        if self.order in self.recipe:
            warnings.warn("Prompt has loaded the recipe")
            return
        recipe_dir = self.recipe_dir
        if not os.path.isdir(recipe_dir):
            print(f"  [HumanAgent {self.name}] ⚠️ recipe dir not found: {recipe_dir}")
            return
        for r in os.listdir(recipe_dir):
            r_name = r[2:-4]
            if self.order == r_name:
                with open(os.path.join(recipe_dir, r)) as f:
                    self.recipe[self.order] = f.read()
                return

    # ──────────────────────────────────────
    # Utensil-list discovery (shared with LLM agents)
    # ──────────────────────────────────────

    def build_access_utensil(self, state):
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

    # ──────────────────────────────────────
    # Help text + input
    # ──────────────────────────────────────

    def _ensure_help(self):
        if not self._help_text:
            self._help_text = _build_help_text(self.mdp, self.actor)

    def _print_state_overview(self, state):
        """Show the human the current map and a brief status line."""
        try:
            map_str = self.mdp.state_string(state).replace("ø", "o")
            print(map_str)
        except Exception:
            pass

        try:
            me = state.players[self.agent_index]
            partner = state.players[1 - self.agent_index]
            me_h = me.held_object.name if me.held_object else "nothing"
            par_h = partner.held_object.name if partner.held_object else "nothing"
        except Exception:
            me_h = par_h = "?"

        print(f"  [HUMAN {self.name}]  t={self.current_timestep}  "
              f"holding={me_h}  | partner holds={par_h}  "
              f"| order={self.order}")
        if self._last_chosen_action:
            print(f"  last action : {self._last_chosen_action}")

    def _my_utensils(self) -> List[str]:
        """Utensils reachable by this agent's side."""
        if self.actor == "chef":
            return list(getattr(self.mdp, "utensil_list_chef", []) or [])
        return list(getattr(self.mdp, "utensil_list_assist", []) or [])

    def _suggest_actions_for_state(self, state) -> List[str]:
        """
        Compute a list of ml_actions that are *plausibly* legal right now,
        given hand state + utensil states. This is a fast heuristic, not a
        full validator — the human can still type anything, and bad
        choices will be rejected by validate_current_ml_action.
        """
        suggestions: List[str] = []

        try:
            me = state.players[self.agent_index]
            held = me.held_object.name if me.held_object else None
        except Exception:
            held = None

        my_utensils = self._my_utensils()

        try:
            utensil_states = self.mdp.get_utensil_states(state) or {}
        except Exception:
            utensil_states = {}
        empty_utensils      = set(utensil_states.get("empty", []) or [])
        cooking_utensils    = set(utensil_states.get("cooking", []) or [])
        ready_utensils      = set(utensil_states.get("ready", []) or [])
        full_utensils       = set(utensil_states.get("full", []) or [])
        partial_utensils    = set(utensil_states.get("partially_full", []) or [])

        interact_actions = getattr(self.mdp, "interact_actions", {}) or {}

        # ── Counter contents I can pick up ──
        counter_objects = set()
        try:
            cs = query_counter_states(self.mdp, state)
            for v in cs.values():
                if v and v != " ":
                    counter_objects.add(v)
        except Exception:
            pass

        # ── Suggest based on what I'm holding ──
        if held is None:
            # ── Hands empty: I can pick things up. ──
            if self.actor == "assistant":
                # Assistant has direct dispenser access.
                ingredients = list(getattr(self.mdp, "default_ingredients", []) or [])
                for ing in ingredients:
                    suggestions.append(f"pickup({ing}, ingredient_dispenser)")
                suggestions.append("pickup(dish, dish_dispenser)")

            # Counter pickups (whatever happens to be sitting on a counter).
            for obj in sorted(counter_objects):
                suggestions.append(f"pickup({obj}, counter)")

            # Pickup from my utensils that are ready (cooked food / mash).
            for u in my_utensils:
                if u in ready_utensils:
                    # We don't always know the exact food name reliably; suggest a generic.
                    try:
                        food = self.mdp.utensil_state_dict[u]["soup"].state[0]
                        if isinstance(food, (list, tuple)):
                            food = food[0] if food else "soup"
                        suggestions.append(f"pickup({food}, {u})")
                    except Exception:
                        pass

            # Interact verbs on partially-full utensils I can reach.
            for u in my_utensils:
                if u in partial_utensils or u in full_utensils:
                    u_type = re.sub(r"\d+$", "", u)
                    for verb, allowed_utensils in interact_actions.items():
                        if u in allowed_utensils:
                            suggestions.append(f"{verb}({u})")

        else:
            # ── Holding something: I can put it down. ──
            suggestions.append("place_obj_on_counter()")
            if held == "dish":
                # Dish + a ready utensil -> fill_dish_with_food
                for u in my_utensils:
                    if u in ready_utensils or u in cooking_utensils:
                        suggestions.append(f"fill_dish_with_food({u})")
            else:
                # Ingredient/food -> put into one of my utensils that is empty/partial
                for u in my_utensils:
                    if u in empty_utensils or u in partial_utensils:
                        suggestions.append(f"put_obj_in_utensil({u})")
                # If holding a finished dish-style soup, allow deliver.
                try:
                    need_dish = getattr(self.mdp, "need_dish", {}) or {}
                    if held in need_dish:
                        suggestions.append("deliver_soup()")
                except Exception:
                    pass

        # Always allow these.
        suggestions.append("wait(1)")
        suggestions.append("wait(3)")
        if self.actor == "chef" and self.order not in self.recipe:
            suggestions.append("check_recipe()")

        # Dedup but preserve order.
        seen = set()
        ordered = []
        for s in suggestions:
            if s not in seen:
                seen.add(s)
                ordered.append(s)
        return ordered

    def _print_suggestions(self, state):
        sugg = self._suggest_actions_for_state(state)
        if not sugg:
            return
        print("  ── Likely-valid actions right now ─────────────────────────")
        # Print 2 per line for compactness
        for i in range(0, len(sugg), 2):
            row = sugg[i:i + 2]
            print("    " + "    ".join(f"{s:<40}" for s in row))

    @staticmethod
    def _normalize_action_string(raw: str) -> str:
        """
        Make typed input forgiving:
          - lowercase
          - strip whitespace inside ()
          - strip quotes
          - bare 'wait' -> 'wait(1)'
        """
        s = raw.strip().lower()
        s = s.replace("'", "").replace('"', "")
        # Collapse spaces around commas / parens.
        s = re.sub(r"\s*\(\s*", "(", s)
        s = re.sub(r"\s*\)\s*", ")", s)
        s = re.sub(r"\s*,\s*", ",", s)
        s = re.sub(r"\s+", "", s)
        if s == "wait":
            s = "wait(1)"
        return s

    def _prompt_user_for_action(self, state) -> str:
        """Block until the human gives a syntactically OK ml_action."""
        self._ensure_help()
        print("\n" + "=" * 70)
        print(f"  YOUR TURN ({self.name})")
        print("=" * 70)
        self._print_state_overview(state)

        # Show the cheat-sheet only on the first prompt; thereafter only on `h`.
        if not self._help_shown:
            print(self._help_text)
            self._help_shown = True

        # Every turn: show the likely-valid actions for the current state.
        self._print_suggestions(state)

        while True:
            try:
                raw = input(f"  [{self.name}] action> ").strip()
            except EOFError:
                print("  [HumanAgent] EOF on input — ending episode.")
                self._episode_should_end = True
                return "wait(1)"

            if raw == "" or raw.lower() == "r":
                if self._last_chosen_action:
                    print(f"  → repeat: {self._last_chosen_action}")
                    return self._last_chosen_action
                print("  (no previous action — type one)")
                continue

            if raw.lower() == "q":
                print("  [HumanAgent] quitting episode.")
                self._episode_should_end = True
                return "wait(1)"

            if raw.lower() == "h":
                print(self._help_text)
                self._print_suggestions(state)
                continue

            ml_action = self._normalize_action_string(raw)

            # Quick structural check via parse_ml_action; the deeper
            # semantic check happens in validate_current_ml_action() later.
            ok, parsed_or_err = self.parse_ml_action(ml_action)
            if not ok:
                print(f"  ✗ couldn't parse '{raw}': {parsed_or_err}")
                print(f"    (type h for grammar)")
                continue

            print(f"  → {ml_action}")
            return ml_action

    # ──────────────────────────────────────
    # action() — the main loop
    # ──────────────────────────────────────

    def action(self, state):
        self.state = state
        self.build_access_utensil(state)
        self.current_timestep = state.timestep
        self.order = state.current_k_order[0]

        # Recipe load (Chef only)
        if self.actor == "chef" and self.order and self.order not in self.recipe:
            try:
                self.load_recipe_test()
            except Exception as e:
                print(f"  [HumanAgent {self.name}] Failed to load recipe: {e}")

        # Record teammate ml_action
        if state.ml_actions[1 - self.agent_index] is not None:
            self.teammate_ml_actions.append({
                "timestamp": self.current_timestep,
                "action": state.ml_actions[1 - self.agent_index],
            })

        # Check if current ml_action finished
        if self.current_ml_action is not None and self.current_ml_action_steps > 0:
            if self.check_current_ml_action_done(state):
                completed = self.current_ml_action
                print(f"  [HUMAN {self.name}] ✓ completed: {completed}")
                self._completed_actions.append(completed)
                self.current_ml_action = None
            elif "wait" in str(self.current_ml_action) and self.time_to_wait <= 0:
                self.current_ml_action = None

        # If we need a new ml_action, ask the human.
        if self.current_ml_action is None:
            ml_action = self._prompt_user_for_action(state)
            self.current_ml_action = ml_action
            self.current_ml_action_steps = 0
            self._last_chosen_action = ml_action

            # Update subgoal exposure (partner LLM reads this)
            self._previous_subgoal = self._current_subgoal
            self._current_subgoal = ml_action_to_nl_subgoal(ml_action)
            self.subgoal_started_at = state.timestep

            print(f"  [HUMAN {self.name}] 🎯 subgoal exposed to partner: "
                  f"\"{self._current_subgoal}\"")

        start_pos_and_or = state.players_pos_and_or[self.agent_index]
        return self._execute_ml_action(state, start_pos_and_or)

    # ──────────────────────────────────────
    # Execution (validate + path planning) — shared logic
    # ──────────────────────────────────────

    def _execute_ml_action(self, state, start_pos_and_or):
        is_v110 = pkg_resources.get_distribution("overcooked_ai").version == "1.1.0"

        if self.current_ml_action_steps == 0:
            self.failed_message = self.validate_current_ml_action(state)
            if "success" not in self.failed_message:
                print(f"  [HUMAN {self.name}] ❌ Validation failed for "
                      f"'{self.current_ml_action}': {self.failed_message.strip()}")
                print(f"  [HUMAN {self.name}] (falling back to wait(1); "
                      f"choose a new action next turn)")
                self.current_ml_action = "wait(1)"
                self.time_to_wait = 1
                self._current_subgoal = "wait (last action was invalid)"

        # wait handling
        if "wait" in str(self.current_ml_action) or "recipe" in str(self.current_ml_action):
            self.current_ml_action_steps += 1
            self.time_to_wait -= 1
            chosen_action = (0, 0)
            self.prev_state = state
            return (chosen_action, {}) if is_v110 else (chosen_action, "")

        possible_motion_goals = self.find_motion_goals(state)
        current_motion_goal, chosen_action = self.choose_motion_goal(
            start_pos_and_or, possible_motion_goals, state
        )

        # auto_unstuck (same as LLM agents)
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
                unblocking = []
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
                            unblocking.append(j_a)
                unblocking.append((Action.STAY, Action.STAY))
                chosen_action = unblocking[
                    np.random.choice(len(unblocking))
                ][self.agent_index]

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
    # Action parsing (mirrors hf_agent.py)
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
            return function_name, params
        return function_name, params

    def parse_wait_string(self, s: str) -> int:
        if s == "wait":
            return 1
        s = (s.replace("wait", "").replace("(", "").replace(")", "")
             .replace('"', "").replace(".", ""))
        if s.isdigit():
            return int(s)
        return 1

    def parse_ml_action(self, action_string: str) -> Tuple[bool, str]:
        action, params = self.parse_params_in_action(action_string)
        self.parse_action = action
        self.parse_action_params = params

        for index, p in enumerate(self.parse_action_params):
            for u in self.mdp.utensil_list:
                if p == u.lower():
                    self.parse_action_params[index] = u
            for i in self.mdp.default_ingredients:
                if p == i.lower():
                    self.parse_action_params[index] = i

        if self.parse_action == "":
            return False, "Unparseable action — try e.g. wait(1) or pickup(carrot, ingredient_dispenser)."

        # ── wait(N) ──
        if "wait" in action_string:
            t = self.parse_wait_string(action_string)
            if t > 5:
                return False, "Too long wait time. Must be 1..5."
            self.time_to_wait = t
            return True, action_string

        # ── pickup(obj, src) ──
        if "pickup(" in action_string:
            if len(params) != 2:
                return False, "pickup() needs 2 args: pickup(<obj>, <source>)"
            if params[0] not in self.mdp.all_ingredients + ["dish"]:
                return False, f"Unknown object '{params[0]}'. Valid: {self.mdp.all_ingredients + ['dish']}"
            if (params[1] not in self.mdp.utensil_list
                    and "counter" not in params[1]
                    and "dispenser" not in params[1]):
                return False, f"Unknown source '{params[1]}'. Valid: counter, dispensers, or a utensil."
            if "dispenser" in params[1] and params[0] not in self.mdp.default_ingredients + ["dish"]:
                return False, f"Can only get raw ingredients/dish from dispenser, not '{params[0]}'."
            if "dish" in params[0] and "ingredient_dispenser" in params[1]:
                return False, "Dish comes from dish_dispenser, not ingredient_dispenser."
            if "dish" not in params[0] and "dish_dispenser" in params[1]:
                return False, "Only dish comes from dish_dispenser."
            return True, f"pickup({params[0]},{params[1]})"

        # ── put_obj_in_utensil(utensil) ──
        if "put_obj_in_utensil(" in action_string:
            if len(params) != 1 or params[0] not in self.mdp.utensil_list:
                return False, f"put_obj_in_utensil(<utensil>) — valid utensils: {self.mdp.utensil_list}"
            return True, f"put_obj_in_utensil({params[0]})"

        # ── fill_dish_with_food(utensil) ──
        if "fill_dish_with_food(" in action_string:
            if len(params) != 1 or params[0] not in self.mdp.utensil_list:
                return False, f"fill_dish_with_food(<utensil>) — valid utensils: {self.mdp.utensil_list}"
            return True, f"fill_dish_with_food({params[0]})"

        # ── deliver / place / recipe ──
        if action_string == "place_obj_on_counter()":
            return True, "place_obj_on_counter()"
        if action_string == "deliver_soup()":
            return True, "deliver_soup()"
        if action_string == "check_recipe()":
            return True, "check_recipe()"

        # ── interact verbs (cook/cut/bake/stir/...) ──
        interact_actions = getattr(self.mdp, "interact_actions", {}) or {}
        for verb, utensils in interact_actions.items():
            if verb in action_string:
                if len(params) != 1:
                    return False, f"{verb}(<utensil>) needs 1 arg"
                if params[0] not in utensils:
                    return False, f"{verb} can only operate on: {utensils}"
                return True, f"{verb}({params[0]})"

        return False, (
            f"Unknown action '{action_string}'. Type h for the grammar."
        )

    # ──────────────────────────────────────
    # Completion check (mirrors hf_agent.py)
    # ──────────────────────────────────────

    def check_current_ml_action_done(self, state) -> bool:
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

    # ──────────────────────────────────────
    # Validation (mirrors hf_agent.py)
    # ──────────────────────────────────────

    def validate_current_ml_action(self, state) -> str:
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

        format_valide, format_error_message = self.parse_ml_action(self.current_ml_action)
        if not format_valide:
            return format_error_message
        elif "wait" in format_error_message:
            self.current_ml_action = format_error_message
            return failed_message

        if "pickup" in self.parse_action:
            if (self.parse_action_params[1] in self.mdp.utensil_list) and (
                self.parse_action_params[1] in utensil_state["cooking"]
            ):
                return (
                    f"{self.actor} can not pick up {self.parse_action_params[0]} "
                    f"from {self.parse_action_params[1]} (cooking).\n"
                )
            if not self.check_pickup_food_dish(
                self.parse_action_params[0], self.parse_action_params[1]
            ):
                return f"{self.order} need a dish.\n"
            if self.parse_action_params[0] in self.mdp.utensil_list:
                return "You can not move utensil. It is fixed!\n"
            flag2 = len(self.find_motion_goals(state)) == 0
            if flag2:
                return f"{self.actor} can not reach the destination.\n"
            elif has_object:
                return f"There is object in {self.actor}'s hand.\n"
            elif (
                (self.parse_action_params[1] in utensil_state["empty"])
                or (self.parse_action_params[1] in self.mdp.utensil_list)
                and (
                    self.parse_action_params[0]
                    != self.mdp.utensil_state_dict[self.parse_action_params[1]]["soup"].state[0]
                )
            ):
                return (
                    f"There is no {self.parse_action_params[0]} in "
                    f"{self.parse_action_params[1]}.\n"
                )
            return failed_message

        elif "put" in self.current_ml_action:
            if self.parse_action_params[0] in utensil_state["cooking"]:
                return f"{self.parse_action_params[0]} is cooking.\n"
            if self.parse_action_params[0] in utensil_state["ready"]:
                return f"{self.parse_action_params[0]} is ready.\n"
            if self.parse_action_params[0] in utensil_state["empty"]:
                self.mdp.utensil_state_dict[self.parse_action_params[0]]["order"] = self.order
            if len(self.find_motion_goals(state)) == 0:
                return f"{self.actor} can not reach the {self.parse_action_params[0]}.\n"
            if len(empty_counter) == 0:
                return "There is no empty counter to place object.\n"
            if (
                self.parse_action_params[0] in utensil_state["ready"]
                or self.parse_action_params[0] in utensil_state["cooking"]
            ):
                return f"{self.parse_action_params[0]} is busy.\n"
            if not player.has_object():
                return f"There is no object in {self.actor}'s hand.\n"
            if player.get_object().name == "dish":
                return "You can not put dish into any utensil.\n"
            return failed_message

        elif "place_obj_on_counter" in self.current_ml_action:
            if not has_object:
                return f"There is no object in {self.actor}'s hand.\n"
            if len(empty_counter) == 0:
                return "There is no empty counter to place object.\n"
            return failed_message

        elif "fill" in self.current_ml_action:
            if self.mdp.need_dish[self.order] == 0:
                return f"{self.order} does not need dish.\n"
            if not (
                self.parse_action_params[0] in utensil_state["ready"]
                or self.parse_action_params[0] in utensil_state["cooking"]
            ):
                return f"{self.parse_action_params[0]} is not ready.\n"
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
                return "You don't have a finished dish to deliver.\n"
            return failed_message

        elif any(s in self.parse_action for s in self.mdp.interact_actions):
            if len(self.find_motion_goals(state)) == 0:
                return f"{self.actor} can not reach the {self.parse_action_params[0]}.\n"
            if self.parse_action_params[0] in utensil_state["empty"]:
                return f"Ingredients in {self.parse_action_params[0]} are not enough.\n"
            if (
                self.parse_action_params[0] in utensil_state["ready"]
                or self.parse_action_params[0] in utensil_state["cooking"]
            ):
                return f"{self.parse_action_params[0]} is busy.\n"
            if has_object:
                return f"There is object in {self.actor}'s hand.\n"
            return failed_message

        elif "check_recipe" in self.current_ml_action:
            if self.actor != "chef":
                return "Assistant can not check recipe.\n"
            if self.order in self.recipe.keys():
                return "You already have the recipe.\n"
            self.time_to_wait = 2
            return failed_message

        elif "wait" in self.current_ml_action:
            match = re.search(r"\d+", self.current_ml_action)
            number = match.group() if match else 30
            return failed_message if 0 < int(number) <= 20 else "Wait time invalid.\n"

        return failed_message

    # ──────────────────────────────────────
    # Motion planning (mirrors hf_agent.py)
    # ──────────────────────────────────────

    def find_shared_counters(self, state, mlam):
        counter_dicts = query_counter_states(self.mdp, state)
        counter_list = get_intersect_counter(
            state.players_pos_and_or[self.agent_index],
            state.players_pos_and_or[1 - self.agent_index],
            self.mdp,
            self.mlam,
        )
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
            return []

        motion_goals = [
            mg for mg in motion_goals
            if self.mlam.motion_planner.is_valid_motion_start_goal_pair(
                player.pos_and_or, mg
            )
        ]
        return motion_goals

    def choose_motion_goal(self, start_pos_and_or, motion_goals, state=None):
        if self.controller_mode == "new":
            return self.get_lowest_cost_action_and_goal_new(
                start_pos_and_or, motion_goals, state
            )
        return self.get_lowest_cost_action_and_goal(start_pos_and_or, motion_goals)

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
            return self.get_lowest_cost_action_and_goal(start_pos_and_or, motion_goals)
        return best_goal, best_action

    def real_time_planner(self, start_pos_and_or, goal, state):
        terrain_matrix = {
            "matrix": copy.deepcopy(self.mlam.mdp.terrain_mtx),
            "height": len(self.mlam.mdp.terrain_mtx),
            "width": len(self.mlam.mdp.terrain_mtx[0]),
        }
        other_pos_and_or = state.players_pos_and_or[1 - self.agent_index]
        return find_path(start_pos_and_or, other_pos_and_or, goal, terrain_matrix)

    # ──────────────────────────────────────
    # Stubs so eval code that calls these still works
    # ──────────────────────────────────────

    def get_planner_train_data(self) -> List[Dict]: return []
    def get_actor_train_data(self) -> List[Dict]: return []
    def get_critique_train_data(self) -> List[Dict]: return []
    def get_trajectory_dataset(self) -> List[Dict]: return []
    def get_coordinator_train_data(self) -> List[Dict]: return []
    def get_critique_stats(self) -> Dict[str, int]:
        return {"total": 0, "pass": 0, "reject": 0,
                "refine_helped": 0, "refine_failed": 0}
    def get_drift_stats(self) -> Dict: return copy.deepcopy(self._drift_stats)
    def get_coordinator_call_stats(self) -> Dict[str, int]:
        return dict(self._coordinator_call_stats)
    def clear_train_data(self): pass
    def export_dataset_jsonl(self, output_path: str):
        with open(output_path, "w") as f:
            pass
