from skydive.models import ActionKind
from skydive.router import Tier0Router


def test_tier0_matches_simple_hotkeys():
    router = Tier0Router()
    step = router.route("open a new tab")
    assert step is not None
    assert step.tier == "tier0_local"
    assert step.action == ActionKind.PRESS_HOTKEY
    assert step.hotkey == ["ctrl", "t"]
    assert step.status == "done"


def test_tier0_matches_scroll_and_stop():
    router = Tier0Router()
    s1 = router.route("scroll down")
    assert s1 is not None and s1.action == ActionKind.SCROLL and s1.scroll_delta < 0

    s2 = router.route("Stop!")
    assert s2 is not None and s2.action == ActionKind.DONE


def test_tier0_matches_direct_app_launch():
    router = Tier0Router()
    step = router.route("open notepad")
    assert step is not None
    assert step.action == ActionKind.LAUNCH_APP
    assert step.app_command == "notepad.exe"


def test_tier0_passes_compound_commands_to_tier1():
    router = Tier0Router()
    assert router.route("open a new tab and search YouTube for lofi music") is None
    assert router.route("click the search bar and type hello") is None
