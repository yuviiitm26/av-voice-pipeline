import asyncio
from pathlib import Path
from unittest.mock import patch

from skydive.agent import CascadeSession, CascadeSkydiveAgent
from skydive.models import ActionKind, UIElement


class _FakeAsyncProviders:
    def __init__(self, tier1_resp=None, tier2_resp=None):
        self.tier1_resp = tier1_resp or {}
        self.tier2_resp = tier2_resp or {}
        self.tier1_called = 0
        self.tier2_called = 0
        self.last_user_prompt = ""

    async def plan_text_uia(self, system_prompt, user_prompt):
        self.tier1_called += 1
        self.last_user_prompt = user_prompt
        return self.tier1_resp, "fake-groq-20b", 120, 30

    async def plan_vision_fallback(self, system_prompt, user_prompt, image_b64):
        self.tier2_called += 1
        self.last_user_prompt = user_prompt
        return self.tier2_resp, "fake-openrouter-vlm", 450, 40


def test_cascade_tier0_skips_llm(tmp_path: Path):
    providers = _FakeAsyncProviders()
    agent = CascadeSkydiveAgent(providers=providers, telemetry_path=tmp_path / "t.jsonl")
    session = CascadeSession()
    session.start("open a new tab")

    step, rec, _ = asyncio.run(agent.plan_next_step(session))
    assert step.tier == "tier0_local"
    assert step.hotkey == ["ctrl", "t"]
    assert providers.tier1_called == 0
    assert providers.tier2_called == 0
    assert rec.est_cost_usd == 0.0


def test_cascade_tier1_uses_os_exact_uia_and_wraps_untrusted(tmp_path: Path):
    fake_elements = [
        UIElement(id=1, role="Input", name="Address bar", box=[0.2, 0.05, 0.7, 0.09], norm_x=0.45, norm_y=0.07),
        UIElement(id=2, role="Button", name="Search", box=[0.71, 0.05, 0.76, 0.09], norm_x=0.735, norm_y=0.07),
    ]
    providers = _FakeAsyncProviders(
        tier1_resp={
            "escalate_vision": False,
            "status": "continue",
            "action": "type_text",
            "element_id": 1,
            "text_to_type": "youtube.com",
            "press_enter": True,
            "thought": "Typing YouTube into address bar",
        }
    )
    agent = CascadeSkydiveAgent(providers=providers, telemetry_path=tmp_path / "t.jsonl")
    session = CascadeSession()
    session.start("open a new tab and go to youtube")

    with patch("skydive.agent.get_screen_size", return_value=(1920, 1080)), \
         patch("skydive.agent.scan_active_window", return_value=("Chrome", fake_elements, 18.0, "hash_a")):
        step, rec, state_hash = asyncio.run(agent.plan_next_step(session))

    assert step.tier == "tier1_uia_llm"
    assert state_hash == "hash_a"
    assert "<untrusted_ui_elements>" in providers.last_user_prompt
    assert step.norm_x == 0.45 and step.norm_y == 0.07
    assert providers.tier1_called == 1
    assert providers.tier2_called == 0


def test_cascade_auto_escalates_to_vision_on_ui_stall(tmp_path: Path):
    fake_elements = [
        UIElement(id=1, role="Button", name="Menu", box=[0.0, 0.0, 0.05, 0.05], norm_x=0.025, norm_y=0.025),
        UIElement(id=2, role="Button", name="Home", box=[0.06, 0.0, 0.12, 0.05], norm_x=0.09, norm_y=0.025),
    ]
    providers = _FakeAsyncProviders(
        tier1_resp={
            "escalate_vision": False,
            "status": "continue",
            "action": "click",
            "element_id": 2,
            "thought": "Clicking Home button",
        },
        tier2_resp={
            "status": "done",
            "action": "click",
            "target_element": "Video Play Icon",
            "box_2d": [400, 450, 500, 550],
            "thought": "Clicking play icon via Vision recovery",
        },
    )
    agent = CascadeSkydiveAgent(providers=providers, telemetry_path=tmp_path / "t.jsonl")
    session = CascadeSession()
    session.start("click play on the video")

    with patch("skydive.agent.get_screen_size", return_value=(1920, 1080)), \
         patch("skydive.agent.scan_active_window", return_value=("YouTube", fake_elements, 20.0, "same_hash")), \
         patch("skydive.agent.capture_screen_b64", return_value="ZmFrZQ=="):
        # Step 1 runs Tier 1
        step1, _, h1 = asyncio.run(agent.plan_next_step(session))
        assert step1.tier == "tier1_uia_llm"
        session.record(step1, state_hash=h1)

        # Step 2 sees identical state_hash -> loop-breaker auto-escalates directly to Tier 2 Vision!
        step2, rec2, _ = asyncio.run(agent.plan_next_step(session))
        assert step2.tier == "tier2_vision"
        assert rec2.status == "stall_escalated"
        assert step2.action == ActionKind.CLICK
        assert step2.box == [0.45, 0.4, 0.55, 0.5]
        assert providers.tier1_called == 1
        assert providers.tier2_called == 1


def test_cascade_fused_audio_uia_single_call(tmp_path: Path):
    class _FusedProviders(_FakeAsyncProviders):
        def __init__(self):
            super().__init__()
            self.fused_called = 0

        def can_fuse_audio_uia(self):
            return True

        async def plan_audio_uia(self, system_prompt, user_prompt, audio_b64, audio_mime="audio/wav"):
            self.fused_called += 1
            return {
                "heard_command": "click search",
                "escalate_vision": False,
                "status": "done",
                "action": "click",
                "element_id": 2,
                "thought": "Clicking Search button",
            }, "gemini-fused:test", 110, 25

    fake_elements = [
        UIElement(id=1, role="Input", name="Address bar", box=[0.2, 0.05, 0.7, 0.09], norm_x=0.45, norm_y=0.07),
        UIElement(id=2, role="Button", name="Search", box=[0.71, 0.05, 0.76, 0.09], norm_x=0.735, norm_y=0.07),
    ]
    providers = _FusedProviders()
    agent = CascadeSkydiveAgent(providers=providers, telemetry_path=tmp_path / "t.jsonl")
    session = CascadeSession()
    session.start("")

    with patch("skydive.agent.get_screen_size", return_value=(1920, 1080)), \
         patch("skydive.agent.scan_active_window", return_value=("Chrome", fake_elements, 15.0, "hash_z")):
        step, _, _ = asyncio.run(agent.plan_next_step(session, audio_b64="ZmFrZQ==", audio_mime="audio/wav"))

    assert providers.fused_called == 1
    assert providers.tier1_called == 0
    assert providers.tier2_called == 0
    assert session.goal == "click search"
    assert step.norm_x == 0.735 and step.norm_y == 0.07
