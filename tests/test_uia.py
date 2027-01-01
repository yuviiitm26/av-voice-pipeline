from skydive.models import UIElement
from skydive.uia_scanner import compute_uia_hash, normalize_bbox, rank_and_filter_elements, sanitize_ui_label


def test_normalize_bbox_exact_and_clamped():
    box, nx, ny = normalize_bbox(192, 108, 384, 216, 1920, 1080)
    assert box == [0.1, 0.1, 0.2, 0.2]
    assert round(nx, 4) == 0.15
    assert round(ny, 4) == 0.15

    box2, nx2, ny2 = normalize_bbox(-50, -10, 2500, 1200, 1920, 1080)
    assert box2 == [0.0, 0.0, 1.0, 1.0]
    assert nx2 == 0.5 and ny2 == 0.5


def test_ui_element_compact_line_and_sanitization():
    assert sanitize_ui_label("Click <here>\n`ignore`") == "Click here ignore"
    el = UIElement(id=3, role="Button", name="New Tab\nExtra", box=[0.1, 0.0, 0.2, 0.05], norm_x=0.15, norm_y=0.025)
    assert el.to_compact_line() == '[3] Button "New Tab Extra" @(15%,2%)'


def test_rank_and_filter_elements_drops_chrome_and_prioritizes_goal():
    els = [
        UIElement(id=1, role="Button", name="Minimize", box=[0.9, 0.0, 0.93, 0.03], norm_x=0.91, norm_y=0.01),
        UIElement(id=2, role="Link", name="Footer Terms", box=[0.1, 0.9, 0.2, 0.95], norm_x=0.15, norm_y=0.92),
        UIElement(id=3, role="Input", name="YouTube Search", box=[0.3, 0.05, 0.6, 0.09], norm_x=0.45, norm_y=0.07),
    ]
    ranked = rank_and_filter_elements(els, goal="search youtube for music", max_keep=10)
    names = [e.name for e in ranked]
    assert "Minimize" not in names
    assert ranked[0].name == "YouTube Search"


def test_compute_uia_hash_detects_state_change():
    els1 = [UIElement(id=1, role="Button", name="Play", box=[0.1, 0.1, 0.2, 0.2], norm_x=0.15, norm_y=0.15)]
    els2 = [UIElement(id=1, role="Button", name="Pause", box=[0.1, 0.1, 0.2, 0.2], norm_x=0.15, norm_y=0.15)]
    h1 = compute_uia_hash("YouTube", els1)
    h1_same = compute_uia_hash("YouTube", els1)
    h2 = compute_uia_hash("YouTube", els2)
    assert h1 == h1_same
    assert h1 != h2
