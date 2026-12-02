import os
import re
import json
import time
import datetime
import warnings
from argparse import ArgumentParser
from collections import defaultdict
from distutils.util import strtobool
import traceback
import numpy as np
import torch
from rich import print as rprint

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*cuBLAS factory.*")


def boolean_argument(value):
    return bool(strtobool(value))


# ── Benchmark imports ──
import importlib_metadata
VERSION = importlib_metadata.version("overcooked_ai")
cwd = os.getcwd()
PROMPT_DIR = os.path.join(cwd, "prompts")
print(f"\n----This overcook version is {VERSION}----\n")

from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.agents.agent import AgentGroup
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.planning.planners import MediumLevelPlanner

from agent.hf_model import HFModel
from agent.hf_agent import HFPlannerActorAgents
from agent.human_agent import HumanAgent  # ← NEW
# NOTE: The coordinator-agent class lives in an external module. If you
# also rename agent/leader.py -> agent/coordinator.py and the class to
# CoordinatorAgent, change this line accordingly. Keeping the original
# import here preserves backwards compatibility.
from agent.leader import LeaderAgent as CoordinatorAgent

from peft import PeftModel


# ──────────────────────────────────────────────────────────────────────
# Recipe / difficulty utils
# ──────────────────────────────────────────────────────────────────────
DIFFICULTY_PREFIX_RE = re.compile(r"^(\d+)_(.+?)\.txt$", re.IGNORECASE)


def list_recipes_with_difficulty(recipe_dirs):
    """
    Collect recipes from one or more folders.

    Args:
        recipe_dirs : str  -> single folder
                    | list -> multiple folders (results are merged & deduped
                              by order name; the first occurrence wins).

    Returns:
        List of dicts: {"order", "difficulty", "filename", "recipe_dir"}.
    """
    if isinstance(recipe_dirs, str):
        recipe_dirs = [recipe_dirs]

    items = []
    seen_orders = set()
    for rdir in recipe_dirs:
        if not rdir:
            continue
        if not os.path.isdir(rdir):
            raise ValueError(f"recipe dir not found: {rdir}")

        for fname in sorted(os.listdir(rdir)):
            m = DIFFICULTY_PREFIX_RE.match(fname)
            if not m:
                continue
            difficulty = int(m.group(1))
            order_name = m.group(2).lower()
            if order_name in seen_orders:
                # Already collected from an earlier (higher-priority) folder.
                continue
            seen_orders.add(order_name)
            items.append({
                "order": order_name,
                "difficulty": difficulty,
                "filename": fname,
                "recipe_dir": rdir,
            })

    if not items:
        joined = ", ".join(d for d in recipe_dirs if d)
        raise ValueError(f"No '<digit>_<name>.txt' recipes in: {joined}")
    return items


def _resolve_recipe_dirs(variant) -> list:
    """Decide which recipe folder(s) to use from --recipe_split."""
    split = (variant.get("recipe_split") or "test").lower()
    test_dir = os.path.join("prompts", "test", "recipe")
    train_dir = os.path.join("prompts", "recipe")

    if split == "test":
        return [test_dir]
    if split == "train":
        return [train_dir]
    if split == "both":
        # 'test' first so unseen recipes win on name conflicts.
        return [test_dir, train_dir]
    return [test_dir]


def check_recipe_parse(order_name: str, recipe_dir: str):
    for r in os.listdir(recipe_dir):
        if order_name in r.lower():
            return True
    raise ValueError(f"Not valid order name: {order_name}")


# ──────────────────────────────────────────────────────────────────────
# Recipe milestone parsing (DriCo-style PC)
# ──────────────────────────────────────────────────────────────────────
#
# DriCo paper's PC definition:
#   Progress(e) = (completed milestone count) / (total milestone count)
#
# Each recipe file's "COOKING STEPs:" list is used as the milestone set.
# Milestone completion is judged by matching ml_action events emitted
# during the episode.
# ──────────────────────────────────────────────────────────────────────

# Milestone type -> ml_action prefix(es) that complete it.
MILESTONE_KEYWORDS = [
    # (type, keywords found in the step text, ml_action prefixes that fulfill it)
    ("pickup_ingredient",
     ["pick", "pick up", "take", "get"],
     ["pickup"]),
    ("place_on_chopping",
     ["chopping board", "on chopping", "on the chopping"],
     ["put_obj_in_utensil"]),
    ("cut",
     ["cut", "slice", "chop"],
     ["cut"]),
    ("place_in_pot",
     ["in a pot", "in pot", "into a pot", "into the pot"],
     ["put_obj_in_utensil"]),
    ("place_in_oven",
     ["in the oven", "in oven", "in an oven"],
     ["put_obj_in_utensil"]),
    ("place_in_blender",
     ["blender", "in blender", "in the blender"],
     ["put_obj_in_utensil"]),
    ("cook",
     ["cook", "boil", "boiling"],
     ["cook"]),
    ("bake",
     ["bake", "baking", "baked"],
     ["bake"]),
    ("stir",
     ["stir", "mash", "blend"],
     ["stir"]),
    ("fill_dish",
     ["fill a dish", "fill the dish", "transfer the", "into a dish"],
     ["fill_dish_with_food", "pickup"]),
    ("deliver",
     ["deliver", "serve", "submit"],
     ["deliver"]),
]


def parse_recipe_milestones(recipe_dir: str, order_name: str):
    """
    Convert the 'COOKING STEPs:' lines in a recipe file into a list of
    milestones. Each milestone is a dict:
        {
          "step_idx": int,                # 1-based step index
          "raw_text": str,                # original step text
          "type": str,                    # 'cut', 'bake', 'pickup_ingredient', ...
          "match_prefixes": [str, ...],   # ml_action prefixes that complete it
        }
    """
    fpath = None
    for r in os.listdir(recipe_dir):
        if order_name in r.lower() and r.endswith(".txt"):
            fpath = os.path.join(recipe_dir, r)
            break
    if fpath is None:
        return []

    with open(fpath, "r", encoding="utf-8") as f:
        text = f.read()

    # Parse steps that appear after the "COOKING STEPs:" header.
    lines = text.splitlines()
    in_steps = False
    raw_steps = []
    for line in lines:
        if "COOKING STEP" in line.upper():
            in_steps = True
            continue
        if not in_steps:
            continue
        line_strip = line.strip()
        if not line_strip:
            continue
        # Strip leading "1.", "2)" style prefixes.
        m = re.match(r"^\s*(\d+)\s*[\.\)]\s*(.+)$", line_strip)
        if m:
            raw_steps.append(m.group(2).strip())
        else:
            # Unnumbered line: continuation of the previous step.
            if raw_steps:
                raw_steps[-1] += " " + line_strip

    # Classify each step into a milestone type.
    milestones = []
    for i, step_text in enumerate(raw_steps, start=1):
        step_low = step_text.lower()
        m_type = None
        m_prefixes = []
        # Priority order: more specific keywords first
        # (deliver > fill_dish > bake > cook > ...).
        priority_order = [
            "deliver", "fill_dish", "bake", "cook", "stir", "cut",
            "place_in_oven", "place_in_pot", "place_in_blender",
            "place_on_chopping", "pickup_ingredient",
        ]
        type_to_entry = {t[0]: t for t in MILESTONE_KEYWORDS}
        for ptype in priority_order:
            entry = type_to_entry[ptype]
            _, kw_list, prefix_list = entry
            if any(kw in step_low for kw in kw_list):
                m_type = ptype
                m_prefixes = prefix_list
                break

        # Fallback when classification fails.
        if m_type is None:
            m_type = f"step_{i}"
            m_prefixes = []

        milestones.append({
            "step_idx": i,
            "raw_text": step_text,
            "type": m_type,
            "match_prefixes": m_prefixes,
        })

    return milestones


def check_milestone_match(milestone, ml_action_str: str) -> bool:
    """
    Decide whether a milestone is completed by the given ml_action string.
    Example ml_action_str values: 'cut(chopping_board0)', 'bake(oven0)',
    'deliver_soup()'.
    """
    if not ml_action_str:
        return False
    ml_low = ml_action_str.strip().lower()
    prefixes = milestone.get("match_prefixes", [])
    if not prefixes:
        return False
    for p in prefixes:
        if ml_low.startswith(p.lower()):
            return True
    return False


# ──────────────────────────────────────────────────────────────────────
# Agent / model loading
# ──────────────────────────────────────────────────────────────────────
def _build_mlam(mdp):
    """Build a MediumLevelPlanner shared by both make_hf_agent / make_human_agent."""
    MLAM_PARAMS = {
        "start_orientations": False,
        "wait_allowed": True,
        "counter_goals": [],
        "counter_drop": [],
        "counter_pickup": [],
        "same_motion_goals": True,
    }
    counter_locations = mdp.get_counter_locations()
    MLAM_PARAMS["counter_goals"] = counter_locations
    MLAM_PARAMS["counter_drop"] = counter_locations
    MLAM_PARAMS["counter_pickup"] = counter_locations

    return MediumLevelPlanner.from_pickle_or_compute(
        mdp, MLAM_PARAMS, force_compute=False
    ).ml_action_manager


def make_hf_agent(mdp, layout, planner_hf, actor_hf, actor,
                   coordinator=None, use_critique=True, recipe_dir=None):
    mlam = _build_mlam(mdp)
    agent = HFPlannerActorAgents(
        mlam=mlam,
        layout=layout,
        planner_hf=planner_hf,
        actor_hf=actor_hf,
        actor=actor,
        coordinator=coordinator,
        use_critique=use_critique,
        max_refine_retries=2,
        recipe_dir=recipe_dir,
    )
    agent.set_mdp(mdp)
    return agent


def make_human_agent(mdp, layout, actor, recipe_dir=None):
    """Build a HumanAgent with the same external surface as HFPlannerActorAgents."""
    mlam = _build_mlam(mdp)
    agent = HumanAgent(mlam=mlam, layout=layout, actor=actor, recipe_dir=recipe_dir)
    agent.set_mdp(mdp)
    return agent


def load_shared_model_with_three_adapters(
    base_model_path: str,
    adapter_root: str,
    max_new_tokens: int,
    use_coordinator: bool = True,
    dtype: str = "bf16",
):
    planner_path = os.path.join(adapter_root, "planner")
    actor_path = os.path.join(adapter_root, "actor")
    coordinator_path = os.path.join(adapter_root, "coordinator")

    for p, name in [(planner_path, "planner"), (actor_path, "actor")]:
        if not os.path.isdir(p):
            raise ValueError(f"[{name}] adapter dir not found: {p}")
    if use_coordinator and not os.path.isdir(coordinator_path):
        raise ValueError(f"[coordinator] adapter dir not found: {coordinator_path}")

    hf = HFModel(base_model_path, max_new_tokens=max_new_tokens)

    if torch.cuda.is_available():
        if dtype == "bf16" and torch.cuda.is_bf16_supported():
            target_dtype = torch.bfloat16
        elif dtype == "fp16":
            target_dtype = torch.float16
        else:
            target_dtype = torch.float32
        try:
            hf.model = hf.model.to(dtype=target_dtype)
            print(f"[load] cast base model to {target_dtype}")
        except Exception as e:
            print(f"[load] dtype cast failed ({e}) — leaving as-is")
    else:
        target_dtype = torch.float32

    hf.model = PeftModel.from_pretrained(
        hf.model, planner_path,
        is_trainable=False, adapter_name="planner",
        torch_dtype=target_dtype,
    )
    print(f"[load] planner adapter ← {planner_path}")

    hf.model.load_adapter(
        actor_path, adapter_name="actor",
        is_trainable=False, torch_dtype=target_dtype,
    )
    print(f"[load] actor   adapter ← {actor_path}")

    if use_coordinator:
        hf.model.load_adapter(
            coordinator_path, adapter_name="coordinator",
            is_trainable=False, torch_dtype=target_dtype,
        )
        print(f"[load] coord   adapter ← {coordinator_path}")

    for p in hf.model.parameters():
        p.requires_grad = False

    hf.model.set_adapter("planner")

    def _use_planner():     hf.model.set_adapter("planner")
    def _use_actor():       hf.model.set_adapter("actor")
    def _use_coordinator(): hf.model.set_adapter("coordinator")
    def _use_base():
        if hasattr(hf.model, "disable_adapter"):
            hf.model.disable_adapter()
        elif hasattr(hf.model, "disable_adapters"):
            hf.model.disable_adapters()

    hf.use_planner = _use_planner
    hf.use_actor = _use_actor
    hf.use_coordinator = _use_coordinator
    hf.use_base = _use_base

    print("[load] All adapters attached. Active adapter: planner")
    return hf


def build_eval_models(variant):
    base_model_path = variant["base_model"]
    adapter_root = variant["adapter_root"]
    use_coordinator = variant.get("use_coordinator", True)

    max_new_tokens = max(
        int(variant.get("planner_max_tokens", 128)),
        int(variant.get("actor_max_tokens", 64)),
    )

    shared_hf = load_shared_model_with_three_adapters(
        base_model_path=base_model_path,
        adapter_root=adapter_root,
        max_new_tokens=max_new_tokens,
        use_coordinator=use_coordinator,
        dtype=variant.get("dtype", "bf16"),
    )

    planner_hf = shared_hf
    actor_hf = shared_hf

    coordinator = None
    if use_coordinator:
        # NOTE: CoordinatorAgent's constructor signature is whatever
        # agent/leader.py (currently aliased) exposes. If you rename the
        # class, update the kwarg names too.
        coordinator = CoordinatorAgent(shared_hf, adapter_name="coordinator")
        print("[load] Coordinator agent created (using 'coordinator' adapter)")

    return planner_hf, actor_hf, coordinator


# ──────────────────────────────────────────────────────────────────────
# Episode runner — DriCo-style PC
# ──────────────────────────────────────────────────────────────────────
def run_eval_episode(env, team, agents, horizon, milestones,
                     test_mode="fix_task",
                     save_path=None, stall_limit=20):
    """
    Returns:
        reward                : total episode reward
        steps                 : steps consumed
        success               : reward > 0
        first_reward_t        : first reward emission timestep (None if no reward)
        progress_completeness : DriCo-paper PC
            - PC = (completed milestones) / (total milestones)
            - Milestone completion is decided from ml_action events.
            - Successful episodes are assumed to have completed every
              milestone -> PC = 1.0.
        milestones_completed  : set of completed milestone indices
        n_milestones          : total milestone count
        terminated_reason     : "success" | "done" | "stall" | "deadlock_flag" | "horizon"
    """
    env.reset()
    r_total = 0
    first_reward_t = None
    terminated_reason = "horizon"

    # ── stall detection ──
    prev_state_sig = None
    stall_count = 0

    # ── milestone tracking ──
    n_milestones = len(milestones)
    completed_mask = [False] * n_milestones  # in-order completion mask

    episode_log = {
        "total_timestamp": [],
        "total_score": 0,
        "total_order_finished": [],
        "events": [],
        "milestones": [
            {
                "step_idx": m["step_idx"],
                "type": m["type"],
                "raw_text": m["raw_text"],
                "match_prefixes": m["match_prefixes"],
            }
            for m in milestones
        ],
        "milestone_completion_log": [],  # [(t, milestone_idx, ml_action_str), ...]
    }
    def _try_complete_milestone(t, ml_action_str):
        if not ml_action_str:
            return

        # Only check the next milestone that still needs to be completed.
        for idx, done in enumerate(completed_mask):
            if not done:
                next_idx = idx
                break
        else:
            return  # all already complete

        m = milestones[next_idx]

        if check_milestone_match(m, ml_action_str):
            completed_mask[next_idx] = True

            episode_log["milestone_completion_log"].append({
                "t": t,
                "milestone_idx": next_idx,
                "step_idx": m["step_idx"],
                "type": m["type"],
                "raw_text": m["raw_text"],
                "ml_action": ml_action_str,
            })

            rprint(f"[green]✔ milestone {next_idx+1}/{n_milestones} "
                f"({m['type']}) completed at t={t}: {ml_action_str}[/green]")

    t = 0
    for t in range(horizon):
        s_t = env.state
        map_str = env.mdp.state_string(s_t).replace("ø", "o")

        print(f"\n>>>>>>>>>>>>>time: {t}<<<<<<<<<<<<<<<<<<<<<\n")
        print(map_str)

        a_t, parm = team.joint_action(s_t)
        print(f"action: P0 {Action.to_char(a_t[0])} | P1 {Action.to_char(a_t[1])}")

        obs, reward, done, env_info = env.step(a_t, parm)

        # ── Match milestones against ml_action events. ──
        ml_actions = obs.ml_actions
        for j, ml_action in enumerate(ml_actions):
            if ml_action is not None:
                ml_str = str(ml_action)
                print(f"P{j} finished <{ml_str}>")
                _try_complete_milestone(t, ml_str)

        r_total += reward
        if reward > 0 and first_reward_t is None:
            first_reward_t = t
        if reward > 0:
            try:
                episode_log["total_order_finished"].append(s_t.current_k_order[0])
            except Exception:
                pass
            # Treat any positive reward as a successful delivery, and also
            # mark the deliver milestone complete.
            _try_complete_milestone(t, "deliver_soup()")

        rprint("[red]" + f"r: {reward} | total: {r_total}\n")

        episode_log["total_timestamp"].append(t)
        episode_log["total_score"] = r_total
        episode_log["events"].append({
            "t": t,
            "map": map_str,
            "joint_action": [Action.to_char(a_t[0]), Action.to_char(a_t[1])],
            "reward": reward,
            "done": done,
            "milestones_done_so_far": int(sum(completed_mask)),
        })

        if save_path and (t % 10 == 0 or reward > 0):
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(episode_log, f, indent=2, ensure_ascii=False)

        # ── Success / termination checks ──
        if test_mode == "fix_task" and reward != 0:
            print(f"\n★★★ Task SUCCESS at t={t}! reward={reward} ★★★\n")
            terminated_reason = "success"
            break
        if done:
            print(f"\n[Episode done at t={t}]")
            terminated_reason = "done"
            break

        if any(getattr(a, "_episode_should_end", False) for a in agents):
            print(f"\n[Episode TERMINATED at t={t} due to unresolvable deadlock]")
            terminated_reason = "deadlock_flag"
            break

        # ── Stall detection ──
        next_state = env.state
        try:
            next_sig = env.mdp.state_string(next_state)
        except Exception:
            try:
                sig_parts = []
                for p in next_state.players:
                    held = p.held_object.name if p.held_object else "none"
                    sig_parts.append(f"{p.position}|{p.orientation}|{held}")
                next_sig = "||".join(sig_parts)
            except Exception:
                next_sig = None

        if next_sig is not None:
            if next_sig == prev_state_sig:
                stall_count += 1
            else:
                stall_count = 0
                prev_state_sig = next_sig

            if stall_count >= stall_limit:
                print(f"\n[Episode TERMINATED at t={t} — same state repeated "
                      f"{stall_count + 1} times in a row (stall_limit={stall_limit})]")
                terminated_reason = "stall"
                break

    # ── Aggregate results (DriCo-style PC) ──
    success = r_total > 0
    if n_milestones == 0:
        # Milestone parsing failed -> conservatively fall back to success-based PC.
        pc = 1.0 if success else 0.0
    else:
        if success:
            # A successful episode is treated as having completed all milestones.
            pc = 1.0
        else:
            pc = float(sum(completed_mask)) / float(n_milestones)

    # ── Collect per-agent drift stats. ──
    drift_per_agent = []
    coordinator_calls_total = {
        "shared_context": 0,
        "critique_initial": 0,
        "critique_refine": 0,
        "total": 0,
    }
    for a in agents:
        if hasattr(a, "get_drift_stats"):
            drift_per_agent.append({
                "agent": getattr(a, "name", "?"),
                "stats": a.get_drift_stats(),
            })
        if hasattr(a, "get_coordinator_call_stats"):
            calls = a.get_coordinator_call_stats()
            for k in coordinator_calls_total:
                coordinator_calls_total[k] += calls.get(k, 0)

    if save_path:
        episode_log["progress_completeness"] = pc
        episode_log["first_reward_t"] = first_reward_t
        episode_log["success"] = bool(success)
        episode_log["terminated_reason"] = terminated_reason
        episode_log["stall_count_at_end"] = stall_count
        episode_log["n_milestones"] = n_milestones
        episode_log["n_milestones_completed"] = int(sum(completed_mask))
        episode_log["completed_mask"] = completed_mask
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(episode_log, f, indent=2, ensure_ascii=False)

    return {
            "reward": r_total,
            "steps": t + 1,
            "success": success,
            "first_reward_t": first_reward_t,
            "progress_completeness": pc,
            "milestones_completed": int(sum(completed_mask)),
            "n_milestones": n_milestones,
            "terminated_reason": terminated_reason,
            "drift_per_agent": drift_per_agent,
            "coordinator_calls": coordinator_calls_total,
        }
# ──────────────────────────────────────────────────────────────────────
# One recipe (= one order) eval
# ──────────────────────────────────────────────────────────────────────
def eval_one_recipe(variant, order_name, planner_hf, actor_hf, coordinator, save_dir,
                    recipe_dir=None):
    layout = variant["layout"]
    horizon = variant["horizon"]
    episode = variant["episode"]
    # Recipe-dir is set per-recipe by main(). Fall back to test split if not given.
    if recipe_dir is None:
        recipe_dir = os.path.join("prompts", "test", "recipe")

    mdp = OvercookedGridworld.from_layout_name(layout)
    if check_recipe_parse(order_name, recipe_dir):
        mdp.start_order_list = [order_name]
        mdp.one_task_mode = True

    # ── Parse milestones (DriCo-style PC). ──
    milestones = parse_recipe_milestones(recipe_dir, order_name)
    print(f"\n[milestone] '{order_name}' → {len(milestones)} milestones parsed:")
    for m in milestones:
        print(f"  step{m['step_idx']:>2} | {m['type']:<22} | {m['raw_text']}")

    env = OvercookedEnv(mdp, horizon=horizon)
    env.reset()

    actor_list = ["chef", "assistant"]
    human_player = variant.get("human_player", "none")  # "none" | "p1" | "p2" | "chef" | "assistant"

    agents = []
    for idx, actor in enumerate(actor_list):
        # p1 = index 0 (Chef), p2 = index 1 (Assistant)
        is_human = (
            (human_player == "p1" and idx == 0)
            or (human_player == "p2" and idx == 1)
            or (human_player == "chef" and actor == "chef")
            or (human_player == "assistant" and actor == "assistant")
        )
        if is_human:
            print(f"[setup] {actor} (P{idx}) → HUMAN")
            agents.append(make_human_agent(mdp, layout, actor, recipe_dir=recipe_dir))
        else:
            print(f"[setup] {actor} (P{idx}) → LLM")
            agents.append(make_hf_agent(
                mdp, layout, planner_hf, actor_hf, actor,
                coordinator=coordinator, use_critique=variant["use_critique"],
                recipe_dir=recipe_dir,
            ))

    rewards, successes, pcs, first_ts = [], [], [], []
    ms_done_list = []
    drift_episodes_all = []
    coordinator_calls_per_episode = []

    for ep in range(episode):
        team = AgentGroup(*agents)
        agents[0].reset(agents[1])
        agents[1].reset(agents[0])
        agents[0].set_agent_index(0)
        agents[1].set_agent_index(1)

        current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = os.path.join(
            save_dir, f"{order_name}_ep{ep+1}_{current_time}.json"
        )

        print(f"\n{'='*60}")
        print(f"  ORDER='{order_name}'  EPISODE {ep+1}/{episode}")
        print(f"{'='*60}")

        out = run_eval_episode(
            env=env,
            team=team,
            agents=agents,
            horizon=horizon,
            milestones=milestones,
            test_mode=variant["test_mode"],
            save_path=filename,
        )

        rewards.append(out["reward"])
        successes.append(int(out["success"]))
        pcs.append(out["progress_completeness"])
        first_ts.append(out["first_reward_t"])
        ms_done_list.append(out["milestones_completed"])

        for a_info in out.get("drift_per_agent", []):
            agent_name = a_info["agent"]
            for ep_rec in a_info["stats"].get("subgoal_episodes", []):
                drift_episodes_all.append({
                    **ep_rec,
                    "agent": agent_name,
                    "ep_idx": ep,
                })
        coordinator_calls_per_episode.append(out.get("coordinator_calls", {
            "shared_context": 0, "critique_initial": 0,
            "critique_refine": 0, "total": 0,
        }))

        print(
            f"[{order_name}] ep {ep+1}/{episode}: "
            f"reward={out['reward']} success={out['success']} "
            f"PC={out['progress_completeness']:.3f} "
            f"({out['milestones_completed']}/{out['n_milestones']} milestones) "
            f"first_r_t={out['first_reward_t']}"
        )

    n = len(rewards)
    return {
        "order": order_name,
        "n_episodes": n,
        "n_milestones": len(milestones),
        "avg_reward": float(np.mean(rewards)) if n else 0.0,
        "success_count": int(sum(successes)),
        "success_rate": float(np.mean(successes)) if n else 0.0,
        "avg_progress_completeness": float(np.mean(pcs)) if n else 0.0,
        "avg_milestones_completed": float(np.mean(ms_done_list)) if n else 0.0,
        "rewards": rewards,
        "successes": successes,
        "progress_completeness": pcs,
        "milestones_completed": ms_done_list,
        "first_reward_t": first_ts,
        "drift_episodes": drift_episodes_all,
        "coordinator_calls_per_episode": coordinator_calls_per_episode,
    }

def parse_levels_arg(levels_str: str):
    """
    '1'        -> {1}
    '1,3,5'    -> {1,3,5}
    '2-4'      -> {2,3,4}
    '1,3-5'    -> {1,3,4,5}
    ''         -> None  (= all levels)
    """
    levels_str = (levels_str or "").strip()
    if not levels_str:
        return None
    out = set()
    for part in levels_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = int(a.strip()), int(b.strip())
            if a > b:
                a, b = b, a
            for v in range(a, b + 1):
                out.add(v)
        else:
            out.add(int(part))
    return out

# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main(variant):
    save_dir = variant.get("statistics_save_dir", "data/eval")
    os.makedirs(save_dir, exist_ok=True)

    # ── If a human is playing, default episode to 1 (you don't want to make
    #    a human play 5 episodes back-to-back).
    if variant.get("human_player", "none") != "none":
        if variant.get("episode", 1) > 1:
            print(f"[main] human_player={variant['human_player']} "
                  f"→ forcing episode=1 (was {variant['episode']})")
            variant["episode"] = 1

    # ── Resolve recipe folder(s) from --recipe_split. ──
    recipe_dirs = _resolve_recipe_dirs(variant)
    if len(recipe_dirs) == 1:
        print(f"\n[recipe] folder: {recipe_dirs[0]}")
    else:
        print(f"\n[recipe] folders (search order): {recipe_dirs}")

    recipes = list_recipes_with_difficulty(recipe_dirs)
    print(f"[recipe] {len(recipes)} recipes found")

    # ── Apply level filter before loading the model. ──
    level_filter = parse_levels_arg(variant.get("levels", ""))
    if level_filter is not None:
        before = len(recipes)
        recipes = [r for r in recipes if r["difficulty"] in level_filter]
        print(f"[filter] levels={sorted(level_filter)} → {before} → {len(recipes)}")

    # ── Apply recipe-name filter. ──
    orders_str = (variant.get("orders") or "").strip()
    if orders_str:
        wanted = {x.strip().lower() for x in orders_str.split(",") if x.strip()}
        before = len(recipes)
        recipes = [r for r in recipes if r["order"].lower() in wanted]
        print(f"[filter] orders={sorted(wanted)} → {before} → {len(recipes)}")

    if not recipes:
        raise ValueError("No recipes match the given filters.")

    # Final list after filtering.
    print(f"\n[recipe] {len(recipes)} recipes will be evaluated:")
    for r in recipes:
        # Compact tag for the source folder (e.g. 'test' / 'train').
        rd = r.get("recipe_dir", "")
        if "test" in rd:
            tag = "test"
        elif rd.endswith("recipe"):
            tag = "train"
        else:
            tag = rd
        print(f"  - difficulty={r['difficulty']}  order={r['order']}  "
              f"[{tag}]  ({r['filename']})")

    # Load the model only after filtering, so we don't load if nothing to run.
    planner_hf, actor_hf, coordinator = build_eval_models(variant)

    per_recipe_results = []
    by_difficulty = defaultdict(list)
    start_time = time.time()

    # ── Main evaluation loop. ──
    for r in recipes:
        order = r["order"]
        diff = r["difficulty"]

        recipe_save_dir = os.path.join(save_dir, f"diff{diff}_{order}")
        os.makedirs(recipe_save_dir, exist_ok=True)

        try:
            res = eval_one_recipe(
                variant=variant,
                order_name=order,
                planner_hf=planner_hf,
                actor_hf=actor_hf,
                coordinator=coordinator,
                save_dir=recipe_save_dir,
                recipe_dir=r["recipe_dir"],
            )
        except Exception as e:
            print(f"[ERROR] order='{order}' failed: {e}")
            traceback.print_exc()
            res = {
                "order": order,
                "n_episodes": 0,
                "n_milestones": 0,
                "avg_reward": 0.0,
                "success_count": 0,
                "success_rate": 0.0,
                "avg_progress_completeness": 0.0,
                "avg_milestones_completed": 0.0,
                "rewards": [],
                "successes": [],
                "progress_completeness": [],
                "milestones_completed": [],
                "first_reward_t": [],
                "drift_episodes": [],
                "error": str(e),
            }

        res["difficulty"] = diff
        per_recipe_results.append(res)

        for s, pc, frt in zip(
            res["successes"],
            res["progress_completeness"],
            res["first_reward_t"],
        ):
            by_difficulty[diff].append({"success": s, "pc": pc, "first_reward_t": frt})

    # Per-difficulty aggregation.
    difficulty_summary = {}

    coordinator_by_difficulty = defaultdict(lambda: {
        "n_episodes": 0,
        "shared_context": 0,
        "critique_initial": 0,
        "critique_refine": 0,
        "total": 0,
    })

    # Accumulate coordinator calls per difficulty.
    for r in per_recipe_results:
        diff = r.get("difficulty", -1)
        for ep_calls in r.get("coordinator_calls_per_episode", []):
            bucket = coordinator_by_difficulty[diff]
            bucket["n_episodes"] += 1
            for k in ("shared_context", "critique_initial", "critique_refine", "total"):
                bucket[k] += ep_calls.get(k, 0)

    for diff in sorted(by_difficulty.keys()):
        eps = by_difficulty[diff]
        if not eps:
            continue
        succ = [e["success"] for e in eps]
        pcs = [e["pc"] for e in eps]

        # first_reward_t for successful episodes only.
        success_first_ts = [
            e["first_reward_t"] for e in eps
            if e["success"] and e["first_reward_t"] is not None
        ]

        difficulty_summary[str(diff)] = {
            "difficulty": diff,
            "n_episodes": len(eps),
            "success_rate": float(np.mean(succ)),
            "success_count": int(sum(succ)),
            "avg_progress_completeness": float(np.mean(pcs)),
            # Average completion time for successful episodes.
            "avg_first_reward_t_success": (
                float(np.mean(success_first_ts)) if success_first_ts else None
            ),
            "min_first_reward_t_success": (
                int(min(success_first_ts)) if success_first_ts else None
            ),
            "max_first_reward_t_success": (
                int(max(success_first_ts)) if success_first_ts else None
            ),
        }

    # Overall aggregation.
    all_succ, all_pc = [], []
    for r in per_recipe_results:
        all_succ.extend(r["successes"])
        all_pc.extend(r["progress_completeness"])

    overall = {
        "n_recipes": len(per_recipe_results),
        "n_episodes_total": len(all_succ),
        "success_rate": float(np.mean(all_succ)) if all_succ else 0.0,
        "avg_progress_completeness": float(np.mean(all_pc)) if all_pc else 0.0,
    }

    summary = {
        "config": {
            "layout": variant["layout"],
            "horizon": variant["horizon"],
            "episode_per_recipe": variant["episode"],
            "test_mode": variant["test_mode"],
            "base_model": variant["base_model"],
            "adapter_root": variant["adapter_root"],
            "use_coordinator": variant.get("use_coordinator", True),
            "recipe_split": variant.get("recipe_split", "test"),
            "recipe_dirs_used": recipe_dirs,
            "levels_filter": variant.get("levels", ""),
            "orders_filter": variant.get("orders", ""),
            "human_player": variant.get("human_player", "none"),
            "pc_definition": "DriCo-style: completed_milestones / total_milestones, success=>1.0",
        },
        "overall": overall,
        "by_difficulty": difficulty_summary,
        "per_recipe": per_recipe_results,
    }

    # Split the summary filename by filter to avoid overwriting.
    suffix = f"_{variant.get('recipe_split', 'test')}"
    if variant.get("levels"):
        suffix += f"_lv{variant['levels'].replace(',', '-')}"
    if variant.get("orders"):
        clean = re.sub(r"[^a-z0-9_,-]", "", variant["orders"].lower())
        if len(clean) > 40:
            clean = clean[:40] + "…"
        suffix += f"_orders-{clean}"
    if variant.get("human_player", "none") != "none":
        suffix += f"_human-{variant['human_player']}"

    base_path = os.path.join(save_dir, f"eval_summary{suffix}.json")
    summary_path = base_path
    counter = 2
    while os.path.exists(summary_path):
        summary_path = os.path.join(save_dir, f"eval_summary{suffix}_v{counter}.json")
        counter += 1

    # Print results.
    print("\n" + "=" * 70)
    print("  EVALUATION FINISHED  (PC = DriCo-style milestone completion)")
    print("=" * 70)

    print("\n[ Overall ]")
    print(f"  recipes={overall['n_recipes']}  episodes={overall['n_episodes_total']}")
    print(f"  success_rate = {overall['success_rate']*100:.2f}%")
    print(f"  avg PC       = {overall['avg_progress_completeness']:.3f}")

    print("\n[ By Difficulty ]")
    print(f"  {'diff':<6}{'n_ep':<6}{'SR':<10}{'avg PC':<10}"
        f"{'avg t*':<10}{'range':<14}")
    print(f"  {'-'*6}{'-'*6}{'-'*10}{'-'*10}{'-'*10}{'-'*14}")
    for k in sorted(difficulty_summary.keys(), key=int):
        d = difficulty_summary[k]
        avg_t = d.get("avg_first_reward_t_success")
        min_t = d.get("min_first_reward_t_success")
        max_t = d.get("max_first_reward_t_success")

        avg_t_str = f"{avg_t:.1f}" if avg_t is not None else "—"
        range_str = (
            f"[{min_t}-{max_t}]"
            if (min_t is not None and max_t is not None)
            else "—"
        )

        print(
            f"  {d['difficulty']:<6}{d['n_episodes']:<6}"
            f"{d['success_rate']*100:>5.1f}%    "
            f"{d['avg_progress_completeness']:<10.3f}"
            f"{avg_t_str:<10}{range_str:<14}"
        )

    print(f"\n  Legend:")
    print(f"    SR     : success rate")
    print(f"    avg PC : DriCo-style progress completeness")
    print(f"    avg t* : average first_reward_t over successful episodes "
          f"(lower = faster completion)")
    print(f"    range  : [min-max] first_reward_t over successful episodes")

    print("\n[ Per Recipe ]")
    print(f"  {'diff':<6}{'order':<28}{'n':<5}{'#ms':<6}{'SR':<10}{'PC':<8}")
    for r in per_recipe_results:
        print(
            f"  {r['difficulty']:<6}{r['order'][:26]:<28}"
            f"{r['n_episodes']:<5}"
            f"{r.get('n_milestones', 0):<6}"
            f"{r['success_rate']*100:>6.2f}%   "
            f"{r['avg_progress_completeness']:.3f}"
        )
    # ──────────────────────────────────────
    # Drift analysis
    # ──────────────────────────────────────
    drift_aggregate = defaultdict(lambda: {
        "total": 0,
        "resolved_in_3": 0,
        "resolved_total": 0,
        "attempts_list": [],
        "examples": [],
    })
    total_drift_episodes = 0
    total_resolved_in_3 = 0
    total_resolved = 0

    for r in per_recipe_results:
        for ep in r.get("drift_episodes", []):
            dtype = ep.get("drift_type") or "other"
            bucket = drift_aggregate[dtype]
            bucket["total"] += 1
            bucket["attempts_list"].append(ep.get("attempts", 0))
            if ep.get("resolved"):
                bucket["resolved_total"] += 1
                total_resolved += 1
            if ep.get("resolved_within_3"):
                bucket["resolved_in_3"] += 1
                total_resolved_in_3 += 1
            total_drift_episodes += 1
            if len(bucket["examples"]) < 2:
                bucket["examples"].append({
                    "subgoal": (ep.get("initial_subgoal") or "")[:120],
                    "reason": (ep.get("first_reject_reason") or "")[:200],
                    "agent": ep.get("agent", "?"),
                })

    # Add to summary.
    summary["drift_analysis"] = {
        "total_drift_episodes": total_drift_episodes,
        "total_resolved": total_resolved,
        "total_resolved_within_3": total_resolved_in_3,
        "by_type": {k: dict(v) for k, v in drift_aggregate.items()},
    }

    summary["coordinator_call_analysis"] = {
            "by_difficulty": {
                str(k): dict(v) for k, v in coordinator_by_difficulty.items()
            },
        }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # ── Print drift analysis. ──
    print("\n" + "=" * 70)
    print("  DRIFT ANALYSIS  (Coordinator REJECT events)")
    print("=" * 70)

    if total_drift_episodes == 0:
        print("  ⚪ No drift events recorded (no Coordinator REJECT during eval).")
    else:
        print(f"\n[ Overall Drift ]")
        print(f"  total drift episodes      : {total_drift_episodes}")
        print(f"  resolved within 3 attempts: {total_resolved_in_3}  "
              f"({total_resolved_in_3/total_drift_episodes*100:.1f}%)")
        print(f"  resolved (any)            : {total_resolved}  "
              f"({total_resolved/total_drift_episodes*100:.1f}%)")
        print(f"  unresolved                : {total_drift_episodes - total_resolved}")

        # Sort by frequency.
        sorted_types = sorted(
            drift_aggregate.items(),
            key=lambda kv: kv[1]["total"],
            reverse=True,
        )

        print(f"\n[ Drift Types (by frequency) ]")
        print(f"  {'type':<28}{'count':<8}{'res/3':<10}{'res/3 %':<10}{'avg att':<8}")
        print(f"  {'-'*28}{'-'*8}{'-'*10}{'-'*10}{'-'*8}")
        for dtype, stats in sorted_types:
            cnt = stats["total"]
            r3 = stats["resolved_in_3"]
            r3_pct = (r3 / cnt * 100) if cnt else 0.0
            avg_att = (
                float(np.mean(stats["attempts_list"]))
                if stats["attempts_list"] else 0.0
            )
            print(f"  {dtype[:26]:<28}{cnt:<8}"
                  f"{r3:<10}{r3_pct:>5.1f}%    "
                  f"{avg_att:<8.2f}")

        # Examples (top-5 types only).
        print(f"\n[ Drift Examples ]")
        for dtype, stats in sorted_types[:5]:
            if not stats["examples"]:
                continue
            print(f"\n  ▸ {dtype}")
            for ex in stats["examples"][:1]:
                print(f"    subgoal : {ex['subgoal']}")
                print(f"    feedback: {ex['reason']}")
                print(f"    agent   : {ex.get('agent', '?')}")

    # ── Coordinator call analysis. ──
    print("\n" + "=" * 70)
    print("  COORDINATOR CALL ANALYSIS  (by difficulty)")
    print("=" * 70)

    if not coordinator_by_difficulty:
        print("  ⚪ No coordinator call data.")
    else:
        # Header
        print(f"\n  {'diff':<6}{'n_ep':<6}{'sharedCtx':<12}"
            f"{'critIni':<10}{'critRef':<10}{'total':<8}"
            f"{'avg/ep':<10}")
        print(f"  {'-'*6}{'-'*6}{'-'*12}{'-'*10}{'-'*10}{'-'*8}{'-'*10}")

        # Per-difficulty rows.
        all_total = 0
        all_eps = 0
        for diff in sorted(coordinator_by_difficulty.keys()):
            b = coordinator_by_difficulty[diff]
            n_ep = b["n_episodes"]
            avg = b["total"] / n_ep if n_ep else 0.0
            print(f"  {diff:<6}{n_ep:<6}"
                f"{b['shared_context']:<12}"
                f"{b['critique_initial']:<10}"
                f"{b['critique_refine']:<10}"
                f"{b['total']:<8}"
                f"{avg:<10.2f}")
            all_total += b["total"]
            all_eps += n_ep

        # Totals row.
        print(f"  {'-'*6}{'-'*6}{'-'*12}{'-'*10}{'-'*10}{'-'*8}{'-'*10}")
        all_avg = all_total / all_eps if all_eps else 0.0
        print(f"  {'ALL':<6}{all_eps:<6}"
            f"{sum(b['shared_context'] for b in coordinator_by_difficulty.values()):<12}"
            f"{sum(b['critique_initial'] for b in coordinator_by_difficulty.values()):<10}"
            f"{sum(b['critique_refine'] for b in coordinator_by_difficulty.values()):<10}"
            f"{all_total:<8}"
            f"{all_avg:<10.2f}")

        print(f"\n  Legend:")
        print(f"    sharedCtx : shared-context generation (one per subgoal)")
        print(f"    critIni   : initial critique (right after a subgoal is drafted)")
        print(f"    critRef   : refine critique (re-check after REJECT)")
        print(f"    total     : sum (= sharedCtx + critIni + critRef)")
        print(f"    avg/ep    : average calls per episode")

    print(f"\nSaved summary → {summary_path}")
    print(f"Cost: {time.time() - start_time:.1f}s")
if __name__ == "__main__":
    parser = ArgumentParser(
        description="Sweep-evaluate Planner+Actor+Coordinator LoRA adapters across "
                    "all recipes (PC computed in DriCo style: milestone completion rate)"
    )

    # Env
    parser.add_argument("--layout", "-l", type=str, default="new_env")
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--episode", type=int, default=1,
                        help="number of episodes per recipe")
    parser.add_argument("--test_mode", type=str, default="fix_task",
                        choices=["fix_task", "fix_time"])

    # Recipes
    parser.add_argument(
        "--recipe_split", type=str, default="test",
        choices=["test", "train", "both"],
        help="Which recipe split to evaluate on. "
             "'test'  = prompts/test/recipe (unseen). "
             "'train' = prompts/recipe (seen). "
             "'both'  = combine both folders (test wins on name conflicts).",
    )
    parser.add_argument("--orders", type=str, default="",
                        help="Comma-separated recipe names to run "
                             "(e.g. 'pea_soup,mashed_zucchini_and_pea_patty').")

    # Model + adapters
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--adapter_root", type=str, required=False, default="out/",
                        help="folder that contains subdirs: planner/ actor/ coordinator/")
    parser.add_argument("--use_coordinator", type=boolean_argument, default=True)

    # Generation
    parser.add_argument("--planner_max_tokens", type=int, default=128)
    parser.add_argument("--actor_max_tokens", type=int, default=64)
    parser.add_argument("--retrival_method", type=str, default="recent_k")
    parser.add_argument("--K", type=int, default=0)

    # Output
    parser.add_argument("--statistics_save_dir", type=str, default="data/eval")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--dtype", type=str, default="bf16",
                        choices=["bf16", "fp16", "fp32"],
                        help="dtype for base model loading (default: bf16)")
    parser.add_argument("--levels", type=str, default="",
                            help="Filter recipes by difficulty level. "
                                "Examples: '1' (only level 1), '1,3,5' (levels 1,3,5), "
                                "'2-4' (levels 2,3,4), '' (all levels)")

    parser.add_argument("--use_critique", type=boolean_argument, default=True,)

    # ── NEW: human player flag ──
    parser.add_argument(
        "--human_player", type=str, default="none",
        choices=["none", "p1", "p2", "chef", "assistant"],
        help="Which player is controlled by a human via the CLI menu. "
             "p1/chef = first player (Chef), p2/assistant = second player (Assistant). "
             "'none' (default) = both players are LLM agents.",
    )

    args = parser.parse_args()
    variant = vars(args)

    import random
    random.seed(variant["seed"])
    np.random.seed(variant["seed"])
    torch.manual_seed(variant["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(variant["seed"])

    main(variant)
