"""
parsers.py — System 1/2 출력 파싱 + 자연어 검증 유틸리티

New output formats:

  System 1 (Planner) — natural-language subgoal, one short sentence:
      Pick up carrot from counter and put it into pot0.

  System 2 (Actor) — one or more `action:` / `done:` lines:
      action: bake(oven0)
      done: true

      (or multiple actions:)
      action: pickup(carrot, ingredient_dispenser)
      action: put_obj_in_utensil(pot0)
      done: false

Legacy formats (with `Chef analysis:` / `Chef subgoal:` headers, or
`Status:` / `Plan:` blocks) are still tolerated as fallbacks so old
checkpoints keep working.
"""

from __future__ import annotations
import re
from typing import List, Tuple, Optional


# ──────────────────────────────────────────────
# 자연어 텍스트 정제
# ──────────────────────────────────────────────

def sanitize_short_nl_text(text: str, default: str = "") -> str:
    """짧은 자연어 문장만 남기고 코드/프롬프트 오염을 제거."""
    if not text:
        return default

    cleaned = text.strip()
    cleaned = cleaned.replace("[OUTPUT]", " ").replace("```", " ").replace("===", " ")
    cleaned = cleaned.replace("\t", " ").replace("\r", " ")
    cleaned = re.split(r'\n+', cleaned)[0].strip()
    cleaned = re.split(
        r'(?i)\b(?:you are|assistant analysis:|chef analysis:|assistant subgoal:'
        r'|chef subgoal:|assistant next task:|status:|reason:|plan:|action:|done:)\b',
        cleaned,
    )[0].strip()
    cleaned = re.split(
        r'(?i)\b(?:feedback:|output format:|good:|bad:|note:)\b',
        cleaned,
    )[0].strip()
    cleaned = re.sub(r'\s+', ' ', cleaned).strip(" -:;,.")
    if len(cleaned) > 200:
        cleaned = cleaned[:200].rsplit(" ", 1)[0].strip()

    if looks_like_action_code(cleaned):
        return default

    return cleaned or default


def looks_like_action_code(text: str) -> bool:
    """System 1 natural-language 영역에 action code가 섞였는지 검사."""
    if not text:
        return False
    lowered = text.lower()
    # Function-call patterns like `pickup(...)`, `bake(...)`, etc.
    code_patterns = [
        r'\bpickup\s*\(', r'\bput_obj_in_utensil\s*\(',
        r'\bplace_obj_on_counter\s*\(', r'\bdeliver_soup\s*\(',
        r'\bcook\s*\(', r'\bcut\s*\(', r'\bbake\s*\(', r'\bstir\s*\(',
        r'\bfill_dish_with_food\s*\(', r'\bwait\s*\(',
        r'\brequest\s*\(', r'\bgive\s*\(', r'\bcheck_recipe\s*\(',
    ]
    if any(re.search(p, lowered) for p in code_patterns):
        return True
    # Bare empty parens like `()` (also a code-ish signal).
    if re.search(r'\)\s*\(', text):
        return True
    return False


def is_valid_natural_language_subgoal(text: str) -> bool:
    """System 1 서브골 검증: 짧고 자연어여야 함."""
    cleaned = sanitize_short_nl_text(text, default="")
    if not cleaned:
        return False
    if looks_like_action_code(cleaned):
        return False
    if len(cleaned.split()) > 30:
        return False
    return True


# ──────────────────────────────────────────────
# System 1 (Planner) 출력 파싱
# ──────────────────────────────────────────────

def parse_sys1_output(raw: str, role_name: str) -> Tuple[str, str, str]:
    """
    Parse the planner's output.

    Returns:
        (analysis, subgoal, assistant_task)

    Strategy:
      1. New format: one natural-language sentence, no headers.
         → take the first non-empty line as the subgoal.
      2. Legacy format: `<role> analysis:` / `<role> subgoal:` /
         `Assistant Next Task:` headers.
    """
    if not raw or not raw.strip():
        return "", "wait for partner", ""

    role_lower = role_name.lower()
    lines = [ln.strip() for ln in raw.strip().split("\n") if ln.strip()]

    analysis = ""
    subgoal = ""
    assistant_task = ""

    # ── Legacy headers (only if explicitly present) ──
    have_legacy_headers = False
    for line in lines:
        lower = line.lower()
        if f"{role_lower} analysis:" in lower:
            have_legacy_headers = True
            after = line.split(":", 1)[1].strip() if ":" in line else ""
            if not analysis:
                analysis = after
        elif f"{role_lower} subgoal:" in lower:
            have_legacy_headers = True
            after = line.split(":", 1)[1].strip() if ":" in line else ""
            if not subgoal:
                subgoal = after
        elif "assistant next task:" in lower:
            have_legacy_headers = True
            after = line.split(":", 1)[1].strip() if ":" in line else ""
            if not assistant_task:
                assistant_task = after

    # ── New format: first non-empty natural-language line is the subgoal ──
    if not have_legacy_headers and not subgoal:
        # Skip lines that look like action code, status/reason/done/action
        # leftovers, or empty residue.
        skip_prefixes = ("action:", "done:", "status:", "reason:", "plan:")
        for line in lines:
            if line.lower().startswith(skip_prefixes):
                continue
            cleaned = sanitize_short_nl_text(line, default="")
            if cleaned:
                subgoal = cleaned
                break

    # ── Sanitize ──
    analysis = sanitize_short_nl_text(analysis, default="")
    subgoal = sanitize_short_nl_text(subgoal, default="")
    assistant_task = sanitize_short_nl_text(assistant_task, default="")

    # ── Subgoal fallback ──
    if not subgoal:
        if analysis and is_valid_natural_language_subgoal(analysis):
            subgoal = analysis
        else:
            subgoal = "wait for partner"

    return analysis[:300], subgoal[:200], assistant_task[:120]


# ──────────────────────────────────────────────
# Assistant task 정규화 (legacy)
# ──────────────────────────────────────────────

def normalize_assistant_task(assistant_task: str) -> str:
    """Assistant task를 정규화. 빈 값 / none-like → 'None'."""
    task = (assistant_task or "").strip()

    for sep in ["[OUTPUT]", "[/OUTPUT]", "===", "```", "\n"]:
        if sep in task:
            task = task.split(sep, 1)[0].strip()

    if ". " in task:
        task = task.split(". ", 1)[0].strip()

    task = task.strip(" .")

    if not task:
        return "None"

    low = task.lower()
    none_like = [
        "none", "[nothing]", "nothing", "none, as", "no task",
        "no immediate task", "assistant's role is complete",
        "assistant role is complete", "task was completed",
        "task is complete", "completed",
    ]
    if any(x in low for x in none_like):
        return "None"

    return task or "None"


# ──────────────────────────────────────────────
# System 2 (Actor) 출력 파싱 — 헬퍼
# ──────────────────────────────────────────────

# All known action verbs (used to detect bare action lines without
# the leading `action:` prefix).
_ACTION_VERBS = (
    "pickup", "put_obj_in_utensil", "place_obj_on_counter",
    "deliver_soup", "fill_dish_with_food",
    "cook", "cut", "bake", "stir", "wait", "check_recipe",
)

# Compile once.
_ACTION_LINE_PREFIX_RE = re.compile(
    r"^\s*action\s*[:=]\s*(.+?)\s*$", re.IGNORECASE,
)
_DONE_LINE_RE = re.compile(
    r"^\s*done\s*[:=]\s*(true|false|yes|no|1|0)\s*$", re.IGNORECASE,
)
_STATUS_LINE_RE = re.compile(
    r"^\s*status\s*[:=]\s*(\w+)", re.IGNORECASE,
)
_REASON_LINE_RE = re.compile(
    r"^\s*reason\s*[:=]\s*(.+)", re.IGNORECASE,
)

# Inline action-call detector for legacy / mixed outputs.
_INLINE_ACTION_RE = re.compile(
    r"((?:pickup|put_obj_in_utensil|place_obj_on_counter|deliver_soup"
    r"|cook|cut|bake|stir|fill_dish_with_food|wait|check_recipe)"
    r"\s*\([^)]*\))",
    re.IGNORECASE,
)


def _parse_done_value(s: str) -> Optional[bool]:
    """`true/yes/1` -> True, `false/no/0` -> False, else None."""
    if s is None:
        return None
    s = s.strip().lower()
    if s in ("true", "yes", "1"):
        return True
    if s in ("false", "no", "0"):
        return False
    return None


# ──────────────────────────────────────────────
# System 2 (Actor) 출력 파싱
# ──────────────────────────────────────────────

def parse_sys2_status_and_chunk(
    raw: str,
    parse_ml_action_fn,
    max_actions: int = 3,
    agent_name: str = "",
    current_subgoal: str = "",
    error_history: List[str] = None,
) -> Tuple[str, str, List[str]]:
    """
    Parse the actor's output.

    Recognises the new format:
        action: pickup(carrot, ingredient_dispenser)
        action: put_obj_in_utensil(pot0)
        done: false

    And falls back gracefully to the legacy format:
        Status: CONTINUE
        Reason: ...
        Plan: pickup(...); put_obj_in_utensil(...)

    Returns:
        (status, reason, actions)
            status  in {"CONTINUE", "SUBGOAL_DONE", "IMPOSSIBLE"}
            reason  : free-form string
            actions : list of validated ml_action strings (size ≤ max_actions)

    Note on `status`: in the new format, the *real* SUBGOAL_DONE / CONTINUE
    decision is decided by `done: true|false`. That is parsed by the caller
    (see hf_agent._parse_actor_done_flag), which overrides this function's
    return. So here we return CONTINUE by default unless a legacy
    `Status:` line is present.
    """
    if error_history is None:
        error_history = []

    if not raw or not raw.strip():
        return "CONTINUE", "empty output", ["wait(1)"]

    lines = [ln.strip() for ln in raw.strip().split("\n") if ln.strip()]

    status: str = "CONTINUE"
    reason: str = ""
    done_flag: Optional[bool] = None
    actions: List[str] = []
    seen = set()

    def _try_add_action(candidate: str) -> bool:
        """Validate via parse_ml_action_fn and append if new."""
        candidate = candidate.strip().rstrip(";,. ").strip()
        if not candidate:
            return False
        # Skip request/give/etc. that aren't real ml_actions.
        if re.match(r"\s*(request|give|ask|tell|say)\s*\(", candidate, re.IGNORECASE):
            return False
        try:
            valid, result = parse_ml_action_fn(candidate)
        except Exception:
            return False
        if not valid:
            return False
        if result in seen:
            return False
        actions.append(result)
        seen.add(result)
        return True

    for line in lines:
        if len(actions) >= max_actions and done_flag is not None and reason:
            break

        # ── 1) `done: true/false` ──
        m_done = _DONE_LINE_RE.match(line)
        if m_done:
            done_flag = _parse_done_value(m_done.group(1))
            continue

        # ── 2) `action: <ml_action>` (new format) ──
        m_act = _ACTION_LINE_PREFIX_RE.match(line)
        if m_act:
            payload = m_act.group(1).strip().rstrip(";,. ").strip()
            # Strip optional surrounding quotes / brackets.
            payload = payload.strip("`\"' []")
            # If there are multiple actions separated by ';', try each.
            for piece in payload.split(";"):
                if len(actions) >= max_actions:
                    break
                _try_add_action(piece)
            continue

        # ── 3) Legacy `status:` / `reason:` ──
        m_status = _STATUS_LINE_RE.match(line)
        if m_status:
            val = m_status.group(1).upper()
            if val in {"SUBGOAL_DONE", "CONTINUE", "IMPOSSIBLE"}:
                status = val
            continue

        m_reason = _REASON_LINE_RE.match(line)
        if m_reason:
            reason = m_reason.group(1).strip()
            continue

        # ── 4) Legacy `plan:` block start — ignore the header itself ──
        if line.lower().startswith("plan:"):
            after = line.split(":", 1)[1].strip()
            if after:
                # Inline plan like `Plan: pickup(...); put_obj_in_utensil(...)`
                for piece in after.split(";"):
                    if len(actions) >= max_actions:
                        break
                    _try_add_action(piece)
            continue

        # ── 5) Bare action call on its own line (no `action:` prefix) ──
        for m in _INLINE_ACTION_RE.finditer(line):
            if len(actions) >= max_actions:
                break
            _try_add_action(m.group(1))

    # ── Resolve `done` -> status ──
    if done_flag is True:
        status = "SUBGOAL_DONE"
        if not reason:
            reason = "Actor returned done=True"
    elif done_flag is False:
        # Keep CONTINUE unless a legacy `Status:` line said otherwise.
        if status == "CONTINUE" and not reason:
            reason = "Actor returned done=False"

    # ── Final trims ──
    if not actions:
        # No action at all → safest fallback. CONTINUE with wait keeps the
        # episode alive; SUBGOAL_DONE with no action is fine too if done=True.
        if done_flag is True:
            return status, reason or "subgoal done", []
        return "CONTINUE", reason or "no actions parsed", ["wait(1)"]

    # Truncate to the first wait (legacy behaviour: nothing should follow a wait).
    trimmed: List[str] = []
    for a in actions:
        trimmed.append(a)
        if "wait" in a:
            break

    return status, reason or "continue subgoal", trimmed