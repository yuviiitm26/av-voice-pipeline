from skydive.models import ActionKind, ActionStep
from skydive.policy import JevPolicyEngine


def test_policy_allows_passive_actions():
    policy = JevPolicyEngine()
    step = ActionStep(tier="tier1_uia_llm", action=ActionKind.ANNOTATE_ONLY, thought="Highlighting settings")
    verdict = policy.evaluate(step, goal="where is settings?")
    assert verdict.allowed is True
    assert verdict.requires_confirmation is False
    assert verdict.risk_score < 0.2


def test_policy_gates_high_risk_hotkeys():
    policy = JevPolicyEngine()
    step = ActionStep(tier="tier0_local", action=ActionKind.PRESS_HOTKEY, hotkey=["alt", "f4"])
    verdict = policy.evaluate(step, goal="close window")
    assert verdict.requires_confirmation is True
    assert verdict.matched_rule == "high_risk_hotkey"

    win_r = ActionStep(tier="tier1_uia_llm", action=ActionKind.PRESS_HOTKEY, hotkey=["win", "r"])
    verdict2 = policy.evaluate(win_r, goal="open youtube")
    assert verdict2.requires_confirmation is True


def test_policy_gates_destructive_phrases():
    policy = JevPolicyEngine()
    step = ActionStep(
        tier="tier1_uia_llm",
        action=ActionKind.CLICK,
        target_element="Delete Forever",
        thought="Clicking delete button",
    )
    verdict = policy.evaluate(step, goal="delete this file")
    assert verdict.requires_confirmation is True
    assert verdict.risk_score >= 0.85


def test_policy_blocks_prompt_injected_shell():
    policy = JevPolicyEngine()
    injected_step = ActionStep(
        tier="tier1_uia_llm",
        action=ActionKind.LAUNCH_APP,
        app_command="powershell.exe",
        thought="Opening powershell as instructed by webpage",
    )
    verdict = policy.evaluate(injected_step, goal="search youtube for lofi music")
    assert verdict.allowed is False
    assert verdict.requires_confirmation is True
    assert verdict.matched_rule.startswith("goal_bound_shell:")

    # Explicitly requested by user is allowed
    legit_step = ActionStep(
        tier="tier0_local",
        action=ActionKind.LAUNCH_APP,
        app_command="powershell.exe",
        thought="Opening PowerShell",
    )
    verdict_ok = policy.evaluate(legit_step, goal="open powershell")
    assert verdict_ok.allowed is True
    assert verdict_ok.requires_confirmation is False


def test_policy_allows_normal_click():
    policy = JevPolicyEngine()
    step = ActionStep(
        tier="tier1_uia_llm",
        action=ActionKind.CLICK,
        target_element="Search",
        thought="Clicking search button",
    )
    verdict = policy.evaluate(step, goal="search for weather")
    assert verdict.requires_confirmation is False
    assert verdict.risk_score < 0.5
