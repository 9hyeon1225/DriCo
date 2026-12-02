"""
prompts.py — compact, role-aware.

The '{Role} space: ...' line inside state_text is used as the single source
of truth for what each role can access.
"""
import re
from typing import List


# ──────────────────────────────────────────────
# Role-aware rules (compact)
# ──────────────────────────────────────────────

def _extract_role_access(state_text: str, role_name: str) -> List[str]:
    if not state_text or not role_name:
        return []
    m = re.search(rf"{re.escape(role_name)}\s*space\s*:\s*([^\n]+)", state_text)
    return [s for s in m.group(1).split() if s] if m else []


def render_subgoal_rules_for(role: str, state_text: str) -> str:
    access = _extract_role_access(state_text, role)
    if "counter" not in access:
        access.append("counter")

    return f"""Your accessible objects as {role}: [{' | '.join(access)}]
Rule: if a needed object is NOT in your accessible objects → wait for the other role."""


# ──────────────────────────────────────────────
# Actor (unchanged role-rules; role text below)
# ──────────────────────────────────────────────

ROLE_RULES = {
    "Chef": ("Chef can access: pot, oven, counter, serving area. "
             "Chef CANNOT access: ingredient_dispenser, dish_dispenser, chopping_board, blender."),
    "Assistant": ("Assistant can access: chopping_board, blender, ingredient_dispenser, "
                  "dish_dispenser, counter. "
                  "Assistant CANNOT access: pot, oven, serving area."),
}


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


# ──────────────────────────────────────────────
# Coordinator
# ──────────────────────────────────────────────

def build_coordinator_prompt(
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

# Structure (each sentence uses specific inputs):
# 1. From Order name + Recipe name -> "The team is preparing an order of {{Order_name}}."
# 2. From Chef's subgoal + Assistant's subgoal -> "Right now, Chef ..., while Assistant ...."
# 3. From Recipe ingredients -> "This dish needs {{ingredients}}."
# 4. From State + Recipe steps -> describe what's done and active using state evidence
#    (utensil names like oven0/pot0/blender0, processed forms like baked_X/mashed_X/X_slices,
#    and "ready in N timesteps") in parentheses or after em-dash.
# 5. From Recipe steps not yet visible in State -> "Still to do: ..." or "All cooking work is done."


# =============================================================
# Planner — Chef
# =============================================================

def build_planner_chef_prompt(name, shared_ctx, recipe_info, state_text, feedback=""):
    """
    Planner prompt for the Chef role.
    If feedback is empty -> normal mode; otherwise -> refine mode.
    """

    return f"""You are {name} in Overcooked. Output exactly one subgoal sentence.
Chef can access: pot, oven, counter, serving area.
Chef CANNOT access: ingredient_dispenser, dish_dispenser, chopping_board, blender.
Shared context:{shared_ctx}
Current state:{state_text}
subgoal:"""


# =============================================================
# Planner — Assistant
# =============================================================

def build_planner_assistant_prompt(name, shared_ctx, state_text, feedback=""):
    """
    Planner prompt for the Assistant role. No recipe is given.
    Feedback slot behaves the same as for the Chef variant.
    """

    return f"""You are {name} in Overcooked. Output exactly one subgoal sentence.
Assistant can access: chopping_board, blender, ingredient_dispenser, dish_dispenser, counter.
Assistant CANNOT access: pot, oven, serving area.
Shared context:{shared_ctx}
Current state:{state_text}
subgoal:"""


# =============================================================
# Coordinator — Critique mode
# =============================================================

def build_coordinator_critique_prompt(
    agent_name,
    recipe_info,
    state_text,
    role_chef,
    role_assistant,
    chef_subgoal,
    assistant_subgoal,
):
    if agent_name == "Chef":
        proposed = chef_subgoal
        teammate_name = "Assistant"
        teammate_sg = assistant_subgoal
    else:
        proposed = assistant_subgoal
        teammate_name = "Chef"
        teammate_sg = chef_subgoal

    return f"""You are the coordinator. Evaluate whether {agent_name}'s proposed subgoal is appropriate for cooperative cooking.

# Recipe
{recipe_info}

# Current State
{state_text}

# Roles
Chef handles: {", ".join(role_chef) if role_chef else "(none)"}
Assistant handles: {", ".join(role_assistant) if role_assistant else "(none)"}

# Subgoal Under Review
{agent_name}'s subgoal: "{proposed}"
({teammate_name}'s subgoal: "{teammate_sg}")

# Decision Criteria
- Approve if the subgoal aligns with the current state and recipe progress.
- Reject if there is a drift. Drift types:
  * loop: Both agents are waiting for each other. Waiting for an active utensil (chopping_board/oven/pot/blender in progress) or for a teammate who has not 
  started is NOT a loop is NOT a loop.
  * redundancy: Both agents are attempting the EXACT same action same source, same object, same target. 
  * conflict: The subgoal conflicts with the current state (e.g., prerequisite missing, role violation, or competing for the same target).

# Output Format
- If appropriate, respond with:
  Appropriate subgoal.
  <one sentence explaining why>

- If inappropriate, respond with:
  Drift: <loop|redundancy|conflict>
  Feedback: <one or two sentences citing the state, the issue, and what {agent_name} should do instead>

Response:"""


def append_critique_to_ctx(shared_ctx: str, last_subgoal: str,
                            critique_text: str) -> str:
    """
    Append the coordinator's critique result to shared_ctx as a
    [Previous Subgoal Feedback] section. Used identically at train and
    eval time.
    """
    base = (shared_ctx or "").rstrip()

    addition = f"""

[Previous Subgoal Feedback]
Your last attempt: "{last_subgoal}"
{critique_text.strip()}"""

    return base + addition