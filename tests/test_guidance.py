from dataclasses import replace

import pytest

from slr.common.config import GuidanceConfig
from slr.common.types import FOUND, PENDING, Detection, ListItem
from slr.server import guidance as g
from slr.server.guidance import Control, Frame, Mode, Say, Stream, Tick, Tone

CFG = GuidanceConfig()
NO_TONES = GuidanceConfig(tones_enabled=False)


def items(*names):
    return tuple(ListItem(n) for n in names)


def det(cls="pasta", conf=0.9, cx=0.5, cy=0.5, w=0.1, h=0.2):
    return Detection.centered(cls, conf, cx, cy, w, h)


def frame(*dets, purpose="find", burst_id=0, motion=0.0):
    return Frame(tuple(dets), purpose, burst_id, motion)


def says(fx):
    return [e for e in fx if isinstance(e, Say)]


def keys(fx):
    return [e.key for e in says(fx)]


def streams(fx):
    return [e for e in fx if isinstance(e, Stream)]


def tones(fx):
    return [e for e in fx if isinstance(e, Tone)]


class Driver:
    def __init__(self, state=None, cfg=NO_TONES, now=0.0):
        self.s = state if state is not None else replace(g.initial_state(items("pasta", "coffee", "rice")),
                                                          mode=Mode.IDLE)
        self.cfg = cfg
        self.now = now
        self.log = []

    def send(self, event, dt=0.0):
        self.now += dt
        self.s, fx = g.step(self.s, event, self.now, self.cfg)
        self.log.extend(fx)
        return fx

    def control(self, name, dt=0.0, value=None):
        return self.send(Control(name, value), dt)

    def frames(self, n, *dets, dt=0.1):
        out = []
        for _ in range(n):
            out += self.send(frame(*dets), dt)
        return out

    def tick(self, dt):
        return self.send(Tick(), dt)


def searching_driver(**kw):
    d = Driver(**kw)
    d.control("enter")
    return d


def guiding_driver(**kw):
    d = searching_driver(**kw)
    d.frames(3, det(cx=0.2, h=0.1))
    assert d.s.mode == Mode.GUIDING
    return d


@pytest.mark.parametrize("cx,expected", [
    (0.5, "straight"), (0.43, "straight"), (0.57, "straight"),
    (0.41, "slightly_left"), (0.30, "slightly_left"), (0.59, "slightly_right"),
    (0.25, "left"), (0.0, "left"), (0.75, "right"), (1.0, "right"),
])
def test_horizontal_zones(cx, expected):
    assert g.classify_horizontal(cx, None, CFG) == expected


@pytest.mark.parametrize("cy,expected", [
    (0.1, "high"), (0.329, "high"), (0.33, "eye"), (0.5, "eye"), (0.66, "eye"), (0.67, "low"), (0.95, "low"),
])
def test_vertical_zones(cy, expected):
    assert g.classify_vertical(cy, None, CFG) == expected


def test_horizontal_hysteresis_holds_previous_zone_near_boundary():
    assert g.classify_horizontal(0.415, None, CFG) == "slightly_left"
    assert g.classify_horizontal(0.415, "straight", CFG) == "straight"
    assert g.classify_horizontal(0.39, "straight", CFG) == "slightly_left"
    assert g.classify_horizontal(0.425, "slightly_left", CFG) == "slightly_left"
    assert g.classify_horizontal(0.45, "slightly_left", CFG) == "straight"


def test_vertical_hysteresis():
    assert g.classify_vertical(0.335, "high", CFG) == "high"
    assert g.classify_vertical(0.36, "high", CFG) == "eye"
    assert g.classify_vertical(0.65, "low", CFG) == "low"


def test_flip_horizontal_mirrors_direction():
    cfg = GuidanceConfig(flip_horizontal=True)
    cx, _ = g.adjusted_center(det(cx=0.1), cfg)
    assert g.classify_horizontal(cx, None, cfg) == "right"


def test_vertical_offset_shifts_zones():
    cfg = GuidanceConfig(vertical_offset=0.2)
    _, cy = g.adjusted_center(det(cy=0.25), cfg)
    assert g.classify_vertical(cy, None, cfg) == "eye"


def test_select_target_ignores_low_confidence_and_other_classes():
    dets = (det("rice", 0.99), det("pasta", 0.25))
    assert g.select_target(dets, "pasta", None, CFG) is None


def test_select_target_prefers_highest_confidence():
    a, b = det(conf=0.6, cx=0.2), det(conf=0.8, cx=0.8)
    assert g.select_target((a, b), "pasta", None, CFG) == b


def test_select_target_prefers_tracked_box():
    tracked = det(conf=0.9, cx=0.2)
    near = det(conf=0.6, cx=0.21)
    far = det(conf=0.95, cx=0.8)
    assert g.select_target((near, far), "pasta", tracked, CFG) == near


def test_next_and_prev_announce_items_and_wrap():
    d = Driver()
    fx = d.control("next_item")
    assert says(fx) == [Say("item_announce", {"n": 2, "total": 3, "item": "coffee"}, True)]
    d.control("next_item")
    fx = d.control("next_item")
    assert says(fx)[0].params["item"] == "pasta"
    fx = d.control("prev_item")
    assert says(fx)[0].params == {"n": 3, "total": 3, "item": "rice"}


def test_announce_found_item():
    s = replace(g.initial_state((ListItem("pasta", FOUND), ListItem("coffee"))), mode=Mode.IDLE, index=1)
    d = Driver(state=s)
    fx = d.control("next_item")
    assert keys(fx) == ["item_announce_found"]


def test_empty_list():
    d = Driver(state=replace(g.initial_state(()), mode=Mode.IDLE))
    assert keys(d.control("next_item")) == ["list_empty"]
    assert keys(d.control("enter")) == ["list_empty"]
    assert keys(d.control("status")) == ["list_empty"]
    assert d.s.mode == Mode.IDLE


def test_next_item_during_search_stops_stream():
    d = searching_driver()
    fx = d.control("next_item")
    assert Stream(on=False) in fx
    assert d.s.mode == Mode.IDLE and d.s.target is None


def test_enter_starts_search_and_stream():
    d = Driver()
    fx = d.control("enter")
    assert says(fx) == [Say("searching", {"item": "pasta"}, True)]
    assert streams(fx) == [Stream(on=True, purpose="find")]
    assert d.s.mode == Mode.SEARCHING and d.s.target == "pasta"


def test_enter_during_search_cancels():
    d = searching_driver()
    fx = d.control("enter")
    assert keys(fx) == ["search_stopped"]
    assert Stream(on=False) in fx
    assert d.s.mode == Mode.IDLE


def test_enter_during_guiding_cancels_and_stops_tone():
    d = guiding_driver(cfg=CFG)
    fx = d.control("enter")
    assert keys(fx) == ["search_stopped"]
    assert Tone(interval_ms=None) in fx
    assert d.s.mode == Mode.IDLE


def test_not_seeing_prompt_after_timeout_and_rate_limited():
    d = searching_driver()
    assert keys(d.tick(3.9)) == []
    assert says(d.tick(0.1)) == [Say("not_seeing", {"item": "pasta"})]
    assert keys(d.tick(4.0)) == []
    assert keys(d.tick(3.9)) == []
    assert keys(d.tick(0.1)) == ["not_seeing"]


def test_not_seeing_timer_resets_on_raw_detection():
    d = searching_driver()
    d.tick(3.0)
    d.frames(1, det())
    assert keys(d.tick(3.5)) == []
    assert keys(d.tick(0.6)) == ["not_seeing"]


def test_stable_detection_needs_k_of_n():
    d = searching_driver()
    d.frames(1, det())
    d.frames(1)
    d.frames(1)
    d.frames(1, det())
    assert d.s.mode == Mode.SEARCHING
    fx = d.frames(1, det())
    assert d.s.mode == Mode.GUIDING
    assert keys(fx)[0] == "found"


def test_single_frame_false_positive_is_filtered():
    d = searching_driver()
    for _ in range(4):
        d.frames(1, det())
        d.frames(2)
    assert d.s.mode == Mode.SEARCHING
    assert "found" not in keys(d.log)


def test_low_confidence_target_never_found():
    d = searching_driver()
    d.frames(10, det(conf=0.25))
    assert d.s.mode == Mode.SEARCHING


def test_found_then_direction_with_vertical_zone():
    d = searching_driver()
    fx = d.frames(3, det(cx=0.2, cy=0.2, h=0.1))
    assert says(fx) == [
        Say("found", {"item": "pasta"}, True),
        Say("direction", {"h": "left", "v": "high"}),
    ]


def test_direction_repeats_only_when_changed_or_after_interval():
    d = guiding_driver()
    d.log.clear()
    d.frames(5, det(cx=0.2, h=0.1), dt=0.2)
    assert keys(d.log) == []
    d.frames(3, det(cx=0.2, h=0.1), dt=0.2)
    assert keys(d.log) == ["direction_h"]
    d.log.clear()
    fx = d.frames(1, det(cx=0.35, h=0.1))
    assert says(fx) == [Say("direction_h", {"h": "slightly_left"})]


def test_vertical_zone_spoken_again_when_it_changes():
    d = guiding_driver()
    fx = d.frames(1, det(cx=0.2, cy=0.8, h=0.1))
    assert says(fx) == [Say("direction", {"h": "left", "v": "low"})]


def test_within_reach_requires_centered_and_big_for_hold_time():
    d = guiding_driver()
    d.frames(1, det(cx=0.5, h=0.4), dt=0.1)
    assert d.s.mode == Mode.GUIDING
    d.frames(9, det(cx=0.5, h=0.4), dt=0.1)
    assert d.s.mode == Mode.GUIDING
    fx = d.frames(1, det(cx=0.5, h=0.4), dt=0.1)
    assert d.s.mode == Mode.WITHIN_REACH
    assert Say("within_reach", {"item": "pasta"}, True) in fx


def test_within_reach_timer_resets_if_condition_breaks():
    d = guiding_driver()
    d.frames(8, det(cx=0.5, h=0.4), dt=0.1)
    d.frames(1, det(cx=0.5, h=0.2), dt=0.1)
    d.frames(8, det(cx=0.5, h=0.4), dt=0.1)
    assert d.s.mode == Mode.GUIDING


def test_off_center_big_box_is_not_within_reach():
    d = guiding_driver()
    d.frames(20, det(cx=0.35, h=0.6), dt=0.1)
    assert d.s.mode == Mode.GUIDING


def within_reach_driver(**kw):
    d = guiding_driver(**kw)
    d.frames(11, det(cx=0.5, h=0.4), dt=0.1)
    assert d.s.mode == Mode.WITHIN_REACH
    return d


def test_within_reach_exit_when_target_drifts():
    d = within_reach_driver()
    d.frames(3, det(cx=0.5, h=0.32), dt=0.1)
    assert d.s.mode == Mode.WITHIN_REACH
    fx = d.frames(1, det(cx=0.25, h=0.4), dt=0.1)
    assert d.s.mode == Mode.GUIDING
    assert keys(fx) == ["direction_h"] or keys(fx) == ["direction"]


def test_enter_within_reach_checks_off_and_advances():
    d = within_reach_driver()
    fx = d.control("enter")
    assert says(fx) == [Say("checked_off_next", {"item": "pasta", "next": "coffee"}, True)]
    assert Stream(on=False) in fx
    assert d.s.mode == Mode.IDLE
    assert d.s.items[0].status == FOUND
    assert d.s.index == 1


def test_check_off_skips_found_items_and_wraps():
    s = replace(g.initial_state((ListItem("pasta"), ListItem("coffee", FOUND), ListItem("rice"))),
                mode=Mode.IDLE, index=2)
    d = Driver(state=s)
    d.control("enter")
    d.frames(3, det("rice", h=0.4))
    d.frames(11, det("rice", h=0.4))
    fx = d.control("enter")
    assert says(fx)[0].params == {"item": "rice", "next": "pasta"}
    assert d.s.index == 0


def test_check_off_last_item():
    s = replace(g.initial_state((ListItem("pasta"),)), mode=Mode.IDLE)
    d = Driver(state=s)
    d.control("enter")
    d.frames(14, det(h=0.4))
    assert d.s.mode == Mode.WITHIN_REACH
    assert keys(d.control("enter")) == ["checked_off_done"]
    assert d.s.items[0].status == FOUND


def test_lost_target_after_timeout_returns_to_searching():
    d = guiding_driver(cfg=CFG)
    d.frames(5)
    assert d.s.mode == Mode.GUIDING
    d.tick(0.9)
    assert d.s.mode == Mode.GUIDING
    fx = d.tick(0.2)
    assert d.s.mode == Mode.SEARCHING
    assert keys(fx) == ["lost"]
    assert Tone(interval_ms=None) in fx
    fx = d.frames(3, det())
    assert keys(fx)[0] == "found"


def test_lost_from_within_reach():
    d = within_reach_driver()
    fx = d.tick(1.6)
    assert keys(fx) == ["lost"] and d.s.mode == Mode.SEARCHING


def test_after_lost_not_seeing_prompt_restarts():
    d = guiding_driver()
    d.tick(1.6)
    assert keys(d.tick(3.9)) == []
    assert keys(d.tick(0.2)) == ["not_seeing"]


def test_wrong_item_warning_requires_stable_centered_confident_other():
    d = searching_driver()
    fx = d.frames(3, det("rice", 0.9))
    assert says(fx) == [Say("wrong_item", {"other": "rice", "item": "pasta"})]


def test_wrong_item_rate_limited():
    d = searching_driver()
    d.frames(3, det("rice", 0.9))
    d.log.clear()
    d.frames(20, det("rice", 0.9), dt=0.2)
    assert "wrong_item" not in keys(d.log)
    d.frames(6, det("rice", 0.9), dt=0.2)
    assert keys(d.log).count("wrong_item") == 1


def test_wrong_item_ignores_off_center_or_low_confidence():
    d = searching_driver()
    d.frames(5, det("rice", 0.9, cx=0.85))
    d.frames(5, det("rice", 0.31))
    assert "wrong_item" not in keys(d.log)


def test_wrong_item_can_be_disabled():
    d = searching_driver(cfg=GuidanceConfig(wrong_item_enabled=False, tones_enabled=False))
    d.frames(5, det("rice", 0.95))
    assert "wrong_item" not in keys(d.log)


def test_identify_from_idle_votes_and_returns_to_idle():
    d = Driver()
    fx = d.control("identify")
    assert d.s.mode == Mode.IDENTIFYING
    burst = d.s.identify.burst_id
    assert Stream(on=True, purpose="identify", burst=5, burst_id=burst) in fx
    for _ in range(4):
        d.send(frame(det("tea", 0.8), purpose="identify", burst_id=burst), 0.1)
    assert d.s.mode == Mode.IDENTIFYING
    fx = d.send(frame(det("tea", 0.8), purpose="identify", burst_id=burst), 0.1)
    assert says(fx) == [Say("identified", {"item": "tea"}, True)]
    assert Stream(on=False) in fx
    assert d.s.mode == Mode.IDLE


def test_identify_on_list_adds_note():
    d = Driver()
    d.control("identify")
    b = d.s.identify.burst_id
    for _ in range(5):
        fx = d.send(frame(det("rice", 0.8), purpose="identify", burst_id=b), 0.1)
    assert keys(fx) == ["identified_on_list"]


def test_identify_not_on_list_when_already_found():
    s = replace(g.initial_state((ListItem("rice", FOUND),)), mode=Mode.IDLE)
    d = Driver(state=s)
    d.control("identify")
    b = d.s.identify.burst_id
    for _ in range(5):
        fx = d.send(frame(det("rice", 0.8), purpose="identify", burst_id=b), 0.1)
    assert keys(fx) == ["identified"]


def test_identify_not_sure_when_votes_low_confidence():
    d = Driver()
    d.control("identify")
    b = d.s.identify.burst_id
    for _ in range(5):
        fx = d.send(frame(det("rice", 0.30), purpose="identify", burst_id=b), 0.1)
    assert keys(fx) == ["not_sure"]


def test_identify_not_sure_when_votes_split():
    d = Driver()
    d.control("identify")
    b = d.s.identify.burst_id
    for cls in ("rice", "pasta", "rice", "pasta", "tea"):
        fx = d.send(frame(det(cls, 0.9), purpose="identify", burst_id=b), 0.1)
    assert keys(fx) == ["not_sure"]


def test_identify_too_few_frames_says_not_sure_without_guessing():
    d = Driver()
    d.control("identify")
    b = d.s.identify.burst_id
    d.send(frame(det("rice", 0.99), purpose="identify", burst_id=b), 0.1)
    d.send(frame(det("rice", 0.99), purpose="identify", burst_id=b), 0.1)
    fx = d.tick(1.3)
    assert keys(fx) == ["not_sure_loss"]
    assert d.s.mode == Mode.IDLE


def test_identify_timeout_with_enough_frames_still_votes():
    d = Driver()
    d.control("identify")
    b = d.s.identify.burst_id
    for _ in range(3):
        d.send(frame(det("rice", 0.9), purpose="identify", burst_id=b), 0.1)
    fx = d.tick(1.2)
    assert keys(fx) == ["identified_on_list"]


def test_identify_reports_multiple_visible_objects():
    cfg = GuidanceConfig(tones_enabled=False, identify_max_objects=3)
    d = Driver(cfg=cfg)
    d.control("identify")
    b = d.s.identify.burst_id
    for _ in range(5):
        fx = d.send(frame(det("pasta", 0.9, cx=0.3), det("milk", 0.85, cx=0.7),
                          det("hand", 0.99, cx=0.5), purpose="identify", burst_id=b), 0.1)
    assert keys(fx) == ["identified_many"]
    assert fx[0].params == {"items": ["pasta", "milk"]}


def test_identify_multiple_ignores_classes_below_the_vote_floor():
    cfg = GuidanceConfig(tones_enabled=False, identify_max_objects=3)
    d = Driver(cfg=cfg)
    d.control("identify")
    b = d.s.identify.burst_id
    for i in range(5):
        extra = (det("tea", 0.95, cx=0.8),) if i == 0 else ()
        fx = d.send(frame(det("pasta", 0.9), *extra, purpose="identify", burst_id=b), 0.1)
    assert keys(fx) == ["identified_on_list"]
    assert fx[0].params == {"item": "pasta"}


def test_identify_picks_center_detection_per_frame():
    dets = (det("rice", 0.95, cx=0.05, cy=0.05), det("tea", 0.85, cx=0.5, cy=0.5))
    assert g.pick_identify_candidate(dets, CFG) == ("tea", 0.85)


def test_identify_ignores_stale_or_find_frames():
    d = Driver()
    d.control("identify")
    b = d.s.identify.burst_id
    d.send(frame(det("rice"), purpose="identify", burst_id=b + 7), 0.1)
    d.send(frame(det("rice"), purpose="find"), 0.1)
    assert d.s.identify.picks == ()


def test_identify_during_search_resumes_search():
    d = guiding_driver(cfg=CFG)
    fx = d.control("identify")
    assert Tone(interval_ms=None) in fx
    b = d.s.identify.burst_id
    for _ in range(5):
        fx = d.send(frame(det("coffee", 0.9), purpose="identify", burst_id=b), 0.1)
    assert keys(fx) == ["identified_on_list"]
    assert Stream(on=True, purpose="find") in fx
    assert d.s.mode == Mode.SEARCHING and d.s.target == "pasta"


def test_controls_ignored_while_identifying():
    d = Driver()
    d.control("identify")
    assert d.control("next_item") == []
    assert d.control("identify") == []
    assert d.s.mode == Mode.IDENTIFYING


def test_burst_ids_increment():
    d = Driver()
    d.control("identify")
    first = d.s.identify.burst_id
    d.tick(2.0)
    d.control("identify")
    assert d.s.identify.burst_id == first + 1


def test_mode_off_from_any_state_goes_standby_and_stops_stream():
    d = guiding_driver(cfg=CFG)
    fx = d.control("mode_off")
    assert d.s.mode == Mode.STANDBY
    assert keys(fx) == []
    assert Stream(on=False) in fx and Tone(interval_ms=None) in fx


def test_mode_off_keeps_stream_and_is_silent_when_configured():
    cfg = GuidanceConfig(tones_enabled=False, stream_in_off=True)
    d = guiding_driver(cfg=cfg)
    fx = d.control("mode_off")
    assert d.s.mode == Mode.STANDBY
    assert keys(fx) == []
    assert Stream(on=True, purpose="find") in fx
    assert d.frames(3, det()) == []


def test_mode_off_starts_stream_even_if_idle_stream_was_off():
    cfg = GuidanceConfig(tones_enabled=False, stream_in_off=True, stream_in_idle=False)
    d = Driver(state=replace(g.initial_state(items("pasta")), mode=Mode.IDLE), cfg=cfg)
    fx = d.control("mode_off")
    assert Stream(on=True, purpose="find") in fx
    assert d.s.mode == Mode.STANDBY


def test_mode_on_from_standby_says_ready():
    d = Driver(state=g.initial_state(items("pasta")))
    assert d.s.mode == Mode.STANDBY
    fx = d.control("mode_on")
    assert keys(fx) == ["ready"] and d.s.mode == Mode.IDLE
    assert streams(fx) == []


def test_mode_on_while_active_is_ignored():
    d = searching_driver()
    assert d.control("mode_on") == []
    assert d.s.mode == Mode.SEARCHING


def test_mode_on_can_start_idle_stream():
    cfg = GuidanceConfig(tones_enabled=False, stream_in_idle=True)
    d = Driver(state=g.initial_state(items("pasta")), cfg=cfg)
    fx = d.control("mode_on")
    assert keys(fx) == ["ready"]
    assert streams(fx) == [Stream(on=True, purpose="find")]
    assert d.s.mode == Mode.IDLE and d.s.target is None
    assert d.frames(5, det()) == []


def test_mode_on_auto_starts_find_for_current_item():
    cfg = GuidanceConfig(tones_enabled=False, auto_find_on_mode_on=True)
    d = Driver(state=g.initial_state(items("pasta", "coffee")), cfg=cfg)
    fx = d.control("mode_on")
    assert keys(fx) == ["searching"]
    assert Stream(on=True, purpose="find") in fx
    assert d.s.mode == Mode.SEARCHING and d.s.target == "pasta"
    assert d.s.index == 0


def test_mode_on_auto_does_not_guide_a_found_item():
    cfg = GuidanceConfig(tones_enabled=False, auto_find_on_mode_on=True)
    state = g.initial_state((ListItem("pasta", FOUND), ListItem("coffee")))
    d = Driver(state=state, cfg=cfg)
    fx = d.control("mode_on")
    assert keys(fx) == ["item_announce_found"]
    assert d.s.mode == Mode.IDLE and d.s.target is None


def test_mode_on_auto_with_empty_list_stays_idle():
    cfg = GuidanceConfig(tones_enabled=False, auto_find_on_mode_on=True)
    d = Driver(state=g.initial_state(()), cfg=cfg)
    fx = d.control("mode_on")
    assert keys(fx) == ["list_empty"]
    assert d.s.mode == Mode.IDLE


def test_browsing_with_auto_find_keeps_guiding():
    cfg = GuidanceConfig(tones_enabled=False, auto_find_on_mode_on=True)
    d = Driver(state=replace(g.initial_state(items("pasta", "coffee")), mode=Mode.IDLE), cfg=cfg)
    fx = d.control("next_item")
    assert keys(fx) == ["item_announce"]
    assert d.s.mode == Mode.SEARCHING and d.s.target == "coffee"
    assert Stream(on=True, purpose="find") in fx


def test_browsing_to_a_found_item_does_not_start_a_search():
    cfg = GuidanceConfig(tones_enabled=False, auto_find_on_mode_on=True)
    state = replace(g.initial_state((ListItem("pasta"), ListItem("coffee", FOUND))),
                    mode=Mode.IDLE)
    d = Driver(state=state, cfg=cfg)
    fx = d.control("next_item")
    assert keys(fx) == ["item_announce_found"]
    assert d.s.mode == Mode.IDLE and d.s.target is None
    assert Stream(on=True, purpose="find") not in fx


def test_check_off_with_auto_find_continues_to_next_item():
    cfg = GuidanceConfig(tones_enabled=False, auto_find_on_mode_on=True)
    state = replace(g.initial_state(items("pasta", "coffee")),
                    mode=Mode.WITHIN_REACH, target="pasta")
    d = Driver(state=state, cfg=cfg)
    fx = d.control("enter")
    assert keys(fx) == ["checked_off_next"]
    assert d.s.items[0].status == FOUND
    assert d.s.mode == Mode.SEARCHING and d.s.target == "coffee" and d.s.index == 1
    assert Stream(on=True, purpose="find") in fx


def test_stopping_search_keeps_idle_stream_when_enabled():
    cfg = GuidanceConfig(tones_enabled=False, stream_in_idle=True)
    d = Driver(state=g.initial_state(items("pasta")), cfg=cfg)
    d.control("mode_on")
    d.control("enter")
    fx = d.control("enter")
    assert keys(fx) == ["search_stopped"]
    assert Stream(on=True, purpose="find") in fx
    assert d.s.mode == Mode.IDLE
    fx = d.control("mode_off")
    assert Stream(on=False) in fx
    assert d.s.mode == Mode.STANDBY


def test_next_item_keeps_idle_stream_when_enabled():
    cfg = GuidanceConfig(tones_enabled=False, stream_in_idle=True)
    d = Driver(state=g.initial_state(items("pasta", "coffee")), cfg=cfg)
    d.control("mode_on")
    fx = d.control("next_item")
    assert keys(fx) == ["item_announce"]
    assert Stream(on=True, purpose="find") in fx


def test_check_off_keeps_idle_stream_when_enabled():
    cfg = GuidanceConfig(tones_enabled=False, stream_in_idle=True)
    state = replace(g.initial_state(items("pasta", "coffee")),
                    mode=Mode.WITHIN_REACH, target="pasta")
    d = Driver(state=state, cfg=cfg)
    fx = d.control("enter")
    assert Stream(on=True, purpose="find") in fx
    assert d.s.mode == Mode.IDLE and d.s.target is None


def test_identify_from_idle_restarts_idle_stream_when_enabled():
    cfg = GuidanceConfig(tones_enabled=False, stream_in_idle=True)
    d = Driver(state=g.initial_state(items("pasta")), cfg=cfg)
    d.control("mode_on")
    d.control("identify")
    b = d.s.identify.burst_id
    for _ in range(5):
        fx = d.send(frame(det("rice", 0.8), purpose="identify", burst_id=b), 0.1)
    assert d.s.mode == Mode.IDLE
    assert Stream(on=True, purpose="find") in fx


def test_standby_ignores_normal_buttons():
    d = Driver(state=g.initial_state(items("pasta")))
    for ev in ("enter", "next_item", "help", "status"):
        fx = d.control(ev)
        assert keys(fx) == []
        assert d.s.mode == Mode.STANDBY


def test_toggle_found_works_in_standby_and_advances():
    d = Driver(state=g.initial_state(items("pasta", "coffee")))
    fx = d.control("toggle_found")
    assert keys(fx) == ["item_marked_found_next"]
    assert d.s.mode == Mode.STANDBY
    assert d.s.items[0].status == FOUND and d.s.index == 1
    fx = d.control("toggle_found")
    assert keys(fx) == ["item_marked_found_done"]
    assert d.s.items[1].status == FOUND and d.s.index == 1


def test_off_toggle_advances_then_on_guides_the_next_item():
    cfg = GuidanceConfig(tones_enabled=False, auto_find_on_mode_on=True)
    d = Driver(state=g.initial_state(items("pasta", "coffee")), cfg=cfg)
    assert keys(d.control("toggle_found")) == ["item_marked_found_next"]
    assert d.s.index == 1 and d.s.mode == Mode.STANDBY
    fx = d.control("mode_on")
    assert keys(fx) == ["searching"]
    assert d.s.mode == Mode.SEARCHING and d.s.target == "coffee"


def test_toggle_found_with_empty_list_says_so():
    d = Driver(state=g.initial_state(()))
    assert keys(d.control("toggle_found")) == ["list_empty"]


def test_toggle_found_during_search_advances_and_guides_next_item():
    cfg = GuidanceConfig(tones_enabled=False, auto_find_on_mode_on=True)
    d = guiding_driver(cfg=cfg)
    fx = d.control("toggle_found")
    assert keys(fx) == ["item_marked_found_next"]
    assert d.s.items[0].status == FOUND
    assert d.s.mode == Mode.SEARCHING and d.s.target == "coffee"
    assert d.s.index == 1
    assert Stream(on=True, purpose="find") in fx


def test_toggle_found_last_pending_item_stays_put():
    state = replace(g.initial_state((ListItem("pasta", FOUND), ListItem("coffee"))),
                    mode=Mode.IDLE, index=1)
    d = Driver(state=state)
    fx = d.control("toggle_found")
    assert keys(fx) == ["item_marked_found_done"]
    assert d.s.items[1].status == FOUND and d.s.index == 1
    assert d.s.mode == Mode.IDLE


def test_toggle_pending_restarts_search_when_on():
    cfg = GuidanceConfig(tones_enabled=False, auto_find_on_mode_on=True)
    state = replace(g.initial_state((ListItem("pasta", FOUND), ListItem("coffee"))),
                    mode=Mode.IDLE)
    d = Driver(state=state, cfg=cfg)
    fx = d.control("toggle_found")
    assert keys(fx) == ["item_marked_pending"]
    assert d.s.items[0].status == PENDING
    assert d.s.mode == Mode.SEARCHING and d.s.target == "pasta"
    assert Stream(on=True, purpose="find") in fx


def test_identify_works_in_standby_and_returns_to_standby():
    cfg = GuidanceConfig(tones_enabled=False, stream_in_off=False)
    d = Driver(state=g.initial_state(items("pasta")), cfg=cfg)
    fx = d.control("identify")
    assert keys(fx) == ["identifying"]
    assert d.s.mode == Mode.IDENTIFYING
    burst = d.s.identify.burst_id
    out = []
    for _ in range(cfg.identify_burst):
        out += d.send(frame(det("coffee"), purpose="identify", burst_id=burst), 0.1)
    assert keys(out) == ["identified"]
    assert d.s.mode == Mode.STANDBY
    assert Stream(on=False) in out


def test_frames_ignored_when_not_searching():
    d = Driver()
    assert d.frames(5, det()) == []
    assert d.s.mode == Mode.IDLE


def test_volume_is_recorded_silently():
    d = Driver()
    assert d.control("volume_set", value=7) == []
    assert d.s.volume == 7


def test_status_and_help():
    s = replace(g.initial_state((ListItem("pasta", FOUND), ListItem("milk"))), mode=Mode.IDLE, index=1)
    d = Driver(state=s)
    assert says(d.control("status")) == [Say("status", {"found": 1, "total": 2, "item": "milk"}, True)]
    assert keys(d.control("help")) == ["help"]
    s = replace(s, items=(ListItem("pasta", FOUND),), index=0)
    d = Driver(state=s)
    assert keys(d.control("status")) == ["status_done"]


def test_shutdown_stops_streaming_silently():
    d = searching_driver()
    fx = d.control("shutdown")
    assert keys(fx) == [] and Stream(on=False) in fx
    assert d.s.mode == Mode.STANDBY


def test_tone_pans_toward_target_and_speeds_up_when_centered_and_close():
    far_left = g.tone_for(det(cx=0.1, h=0.05), Mode.GUIDING, CFG)
    centered_big = g.tone_for(det(cx=0.5, h=0.35), Mode.GUIDING, CFG)
    assert far_left[0] < -0.5
    assert centered_big[0] == 0
    assert centered_big[1] < far_left[1]
    assert centered_big[1] == CFG.tone_interval_min_ms
    assert g.tone_for(det(cx=0.5, h=0.1), Mode.WITHIN_REACH, CFG)[1] == CFG.tone_interval_min_ms


def test_tone_emitted_on_change_only():
    d = searching_driver(cfg=CFG)
    fx = d.frames(3, det(cx=0.2, h=0.1))
    assert len(tones(fx)) == 1
    assert tones(d.frames(1, det(cx=0.21, h=0.1))) == []
    assert len(tones(d.frames(1, det(cx=0.6, h=0.1)))) == 1


def test_tones_disabled():
    d = searching_driver(cfg=NO_TONES)
    d.frames(10, det(cx=0.2))
    assert tones(d.log) == []


def test_getting_closer_when_box_grows():
    cfg = GuidanceConfig(getting_closer_enabled=True, tones_enabled=False)
    d = searching_driver(cfg=cfg)
    d.frames(3, det(cx=0.2, h=0.1))
    d.log.clear()
    d.frames(1, det(cx=0.2, h=0.11))
    d.frames(1, det(cx=0.2, h=0.14))
    assert "getting_closer" in keys(d.log)


def test_with_items_clamps_index():
    s = replace(g.initial_state(items("a", "b", "c")), index=2)
    assert g.with_items(s, items("a")).index == 0
    assert g.with_items(s, ()).index == 0
    assert g.with_items(s, items("a", "b", "c", "d")).index == 2


def test_next_pending_index():
    its = (ListItem("a", FOUND), ListItem("b"), ListItem("c", FOUND))
    assert g.next_pending_index(its, 1) == 1
    assert g.next_pending_index(its, 2) == 1
    assert g.next_pending_index(tuple(ListItem(x, FOUND) for x in "ab"), 0) is None


def test_step_is_pure():
    s = searching_driver().s
    s1, fx1 = g.step(s, frame(det()), 5.0, CFG)
    s2, fx2 = g.step(s, frame(det()), 5.0, CFG)
    assert s1 == s2 and fx1 == fx2
    assert s.track.history == ()


def test_identify_never_picks_a_non_item_class():
    cfg = GuidanceConfig()
    assert "hand" in cfg.non_item_classes
    assert g.pick_identify_candidate((det("hand", 0.95), det("pasta", 0.8)), cfg) == ("pasta", 0.8)
    assert g.pick_identify_candidate((det("hand", 0.95),), cfg) is None


def test_wrong_item_ignores_the_hand():
    d = searching_driver()
    fx = d.frames(6, det("hand", 0.95, cx=0.5, cy=0.5))
    assert "wrong_item" not in keys(fx)
    d = searching_driver()
    fx = d.frames(6, det("rice", 0.95, cx=0.5, cy=0.5))
    assert "wrong_item" in keys(fx)


def test_hand_cues_steer_the_hand_toward_the_item_within_reach():
    d = within_reach_driver()
    item = det(cx=0.5, h=0.4)
    hand = det("hand", 0.9, cx=0.2, cy=0.8, w=0.15, h=0.15)
    fx = d.frames(1, item, hand, dt=0.1)
    assert Say("hand_dir", {"hd": "hand_up_right"}) in fx
    fx = d.frames(1, item, hand, dt=0.1)
    assert "hand_dir" not in keys(fx)
    fx = d.frames(1, item, det("hand", 0.9, cx=0.5, cy=0.8, w=0.15, h=0.15), dt=0.1)
    assert Say("hand_dir", {"hd": "hand_up"}) in fx
    fx = d.frames(1, item, det("hand", 0.9, cx=0.5, cy=0.8, w=0.15, h=0.15), dt=1.6)
    assert Say("hand_dir", {"hd": "hand_up"}) in fx
    assert d.s.mode == Mode.WITHIN_REACH


def test_hand_covering_the_item_says_thats_it_and_checks_it_off():
    d = within_reach_driver()
    item = det(cx=0.5, h=0.4)
    hand = det("hand", 0.9, cx=0.5, cy=0.55, w=0.2, h=0.2)
    fx = d.frames(5, item, hand, dt=0.1)
    assert "hand_on_item" not in keys(fx)
    fx = d.frames(1, item, hand, dt=0.1)
    assert "hand_on_item" in keys(fx)
    assert "checked_off_next" in keys(fx)
    assert d.s.mode == Mode.IDLE and d.s.items[0].status == FOUND and d.s.index == 1
    assert Stream(on=False) in fx


def test_hand_guidance_starts_as_soon_as_hand_and_item_are_visible():
    cfg = GuidanceConfig(tones_enabled=False, hand_guidance_always=True)
    d = guiding_driver(cfg=cfg)
    item = det(cx=0.5, h=0.15)
    hand = det("hand", 0.9, cx=0.2, cy=0.8, w=0.15, h=0.15)
    fx = d.frames(1, item, hand, dt=0.1)
    assert d.s.mode == Mode.GUIDING
    assert Say("hand_dir", {"hd": "hand_up_right"}) in fx
    assert "direction" not in keys(fx) and "direction_h" not in keys(fx)


def test_hand_covering_the_item_checks_off_even_before_within_reach():
    cfg = GuidanceConfig(tones_enabled=False, hand_guidance_always=True,
                         auto_find_on_mode_on=True)
    d = guiding_driver(cfg=cfg)
    item = det(cx=0.5, h=0.15)
    hand = det("hand", 0.9, cx=0.5, cy=0.52, w=0.2, h=0.2)
    fx = d.frames(7, item, hand, dt=0.1)
    assert d.s.items[0].status == FOUND
    assert "hand_on_item" in keys(fx) and "checked_off_next" in keys(fx)
    assert d.s.mode == Mode.SEARCHING and d.s.target == "coffee"


def test_hand_guidance_needs_a_hand_and_can_be_disabled():
    d = within_reach_driver()
    fx = d.frames(3, det(cx=0.5, h=0.4), dt=0.1)
    assert "hand_dir" not in keys(fx)
    fx = d.frames(3, det(cx=0.5, h=0.4), det("hand", 0.3, cx=0.2, cy=0.8), dt=0.1)
    assert "hand_dir" not in keys(fx)
    d = within_reach_driver(cfg=GuidanceConfig(tones_enabled=False, hand_guidance_enabled=False))
    fx = d.frames(3, det(cx=0.5, h=0.4), det("hand", 0.9, cx=0.2, cy=0.8), dt=0.1)
    assert "hand_dir" not in keys(fx)
    assert d.s.mode == Mode.WITHIN_REACH


def test_hand_direction_words():
    cfg = GuidanceConfig()
    item = det(cx=0.5, cy=0.5)
    assert g.hand_direction(det("hand", cx=0.5, cy=0.5), item, cfg) == "hand_forward"
    assert g.hand_direction(det("hand", cx=0.8, cy=0.5), item, cfg) == "hand_left"
    assert g.hand_direction(det("hand", cx=0.5, cy=0.2), item, cfg) == "hand_down"
    assert g.hand_direction(det("hand", cx=0.2, cy=0.9), item, cfg) == "hand_up_right"
    assert g.hand_direction(det("hand", cx=0.8, cy=0.5), item,
                            GuidanceConfig(flip_horizontal=True)) == "hand_right"


def occluded_driver(**kw):
    cfg = kw.pop("cfg", GuidanceConfig(tones_enabled=False, hand_guidance_always=True))
    d = guiding_driver(cfg=cfg, **kw)
    d.frames(1, det(cx=0.5, h=0.4),
             det("hand", 0.9, cx=0.5, cy=0.55, w=0.2, h=0.2), dt=0.1)
    assert d.s.track.hand_offset is not None
    return d


def test_hand_over_item_is_not_lost_while_the_hand_covers_it():
    d = occluded_driver()
    hand = det("hand", 0.9, cx=0.5, cy=0.55, w=0.2, h=0.2)
    fx = d.frames(8, hand, dt=0.1)
    assert "lost" not in keys(fx)
    assert "hand_on_item" in keys(fx)
    assert d.s.items[0].status == FOUND


def test_a_covered_item_never_says_lost_within_the_ghost_window():
    d = occluded_driver(cfg=GuidanceConfig(tones_enabled=False, hand_guidance_always=True,
                                           hand_auto_check_off=False, hand_ghost_max_s=3.0))
    hand = det("hand", 0.9, cx=0.5, cy=0.55, w=0.2, h=0.2)
    fx = d.frames(18, hand, dt=0.1)
    assert "hand_on_item" in keys(fx)
    assert "lost" not in keys(fx)


def test_a_big_hand_covering_a_small_item_counts_as_a_grab():
    cfg = GuidanceConfig()
    assert g.hand_on_item(det("hand", 0.9, cx=0.52, cy=0.5, w=0.25, h=0.25),
                          det(cx=0.5, cy=0.5, w=0.05, h=0.05), cfg)
    assert not g.hand_on_item(det("hand", 0.9, cx=0.8, cy=0.8, w=0.1, h=0.1),
                              det(cx=0.5, cy=0.5, w=0.05, h=0.05), cfg)


def test_a_hand_that_leaves_the_item_clears_the_anchor():
    d = occluded_driver()
    assert d.s.track.hand_offset is not None
    d.frames(1, det(cx=0.5, h=0.4), det("hand", 0.9, cx=0.1, cy=0.1, w=0.15, h=0.15), dt=0.1)
    assert d.s.track.hand_offset is None


def test_ghost_follows_the_hand_when_the_wearer_moves():
    d = occluded_driver()
    hand = det("hand", 0.9, cx=0.65, cy=0.55, w=0.2, h=0.2)
    d.frames(1, hand, dt=0.1)
    ghost = d.s.track.ghost_box
    assert ghost is not None
    assert ghost.cx == pytest.approx(0.65)
    assert ghost.cy == pytest.approx(0.5)
    assert ghost.h == pytest.approx(0.4)
    fx = d.frames(5, hand, dt=0.1)
    assert "lost" not in keys(fx)
    assert d.s.items[0].status == FOUND


def test_a_real_sighting_replaces_the_ghost():
    d = occluded_driver()
    d.frames(1, det("hand", 0.9, cx=0.5, cy=0.55, w=0.2, h=0.2), dt=0.1)
    assert d.s.track.ghost_box is not None
    fx = d.frames(1, det(cx=0.8, h=0.2), dt=0.1)
    assert d.s.track.ghost_box is None
    assert d.s.track.last_box.cx == pytest.approx(0.8)
    assert "lost" not in keys(fx)


def test_the_ghost_expires_when_the_hand_never_grabs():
    d = occluded_driver(cfg=GuidanceConfig(tones_enabled=False, hand_guidance_always=True,
                                           hand_auto_check_off=False))
    hand = det("hand", 0.9, cx=0.5, cy=0.55, w=0.2, h=0.2)
    fx = d.frames(30, hand, dt=0.1)
    assert "hand_on_item" in keys(fx)
    assert "lost" in keys(fx)


def test_a_flickering_hand_cannot_hide_a_missing_item_forever():
    d = occluded_driver(cfg=GuidanceConfig(tones_enabled=False, hand_guidance_always=True,
                                           hand_auto_check_off=False, hand_ghost_max_s=3.0))
    hand = det("hand", 0.9, cx=0.5, cy=0.55, w=0.2, h=0.2)
    fx = []
    for i in range(60):
        dets = (hand,) if i % 2 == 0 else ()
        fx += d.send(frame(*dets), dt=0.1)
    assert "lost" in keys(fx)


def test_a_hand_far_from_the_item_does_not_create_a_ghost():
    d = guiding_driver(cfg=GuidanceConfig(tones_enabled=False, hand_guidance_always=True))
    far = det("hand", 0.9, cx=0.15, cy=0.15, w=0.15, h=0.15)
    d.frames(3, det(cx=0.5, h=0.2), far, dt=0.1)
    assert d.s.track.hand_offset is None
    fx = d.frames(16, far, dt=0.1)
    assert "lost" in keys(fx)


def test_plain_loss_still_says_lost():
    d = guiding_driver()
    fx = d.frames(16, dt=0.1)
    assert "lost" in keys(fx)
    assert d.s.mode == Mode.SEARCHING


def test_a_moving_camera_does_not_count_as_lost():
    d = guiding_driver()
    fx = []
    for _ in range(20):
        fx += d.send(frame(motion=0.02), dt=0.1)
    assert "lost" not in keys(fx)
    assert d.s.mode == Mode.GUIDING
    fx = []
    for _ in range(20):
        fx += d.send(frame(), dt=0.1)
    assert "lost" in keys(fx)


def test_the_motion_freeze_cannot_hide_an_item_forever():
    d = guiding_driver()
    fx = []
    for _ in range(60):
        fx += d.send(frame(motion=0.08), dt=0.1)
    assert "lost" in keys(fx)


def test_camera_motion_does_not_block_a_grab():
    d = guiding_driver(cfg=GuidanceConfig(tones_enabled=False, hand_guidance_always=True))
    item = det(cx=0.5, h=0.4)
    hand = det("hand", 0.9, cx=0.5, cy=0.55, w=0.2, h=0.2)
    fx = []
    for _ in range(7):
        fx += d.send(frame(item, hand, motion=0.02), dt=0.1)
    assert "hand_on_item" in keys(fx)
    assert d.s.items[0].status == FOUND


def test_identify_with_an_empty_list_says_the_list_is_empty():
    d = Driver(state=replace(g.initial_state(()), mode=Mode.IDLE))
    fx = d.control("identify")
    assert keys(fx) == ["list_empty"]
    assert d.s.mode == Mode.IDLE
    assert d.s.identify is None
    assert not [e for e in fx if isinstance(e, Stream)]


def test_identify_with_an_empty_list_works_in_standby_too():
    d = Driver(state=replace(g.initial_state(()), mode=Mode.STANDBY))
    fx = d.control("identify")
    assert keys(fx) == ["list_empty"]
    assert d.s.mode == Mode.STANDBY
