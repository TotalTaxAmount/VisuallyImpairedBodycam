from __future__ import annotations

from collections import Counter

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Union

from slr.common.config import GuidanceConfig
from slr.common.types import FOUND, PENDING, Detection, ListItem


class Mode(str, Enum):
    STANDBY = "standby"
    IDLE = "idle"
    SEARCHING = "searching"
    GUIDING = "guiding"
    WITHIN_REACH = "within_reach"
    IDENTIFYING = "identifying"


FIND_MODES = (Mode.SEARCHING, Mode.GUIDING, Mode.WITHIN_REACH)
TRACKING_MODES = (Mode.GUIDING, Mode.WITHIN_REACH)

H_DIRS = {(0, -1): "straight", (0, 1): "straight", (1, -1): "slightly_left",
          (1, 1): "slightly_right", (2, -1): "left", (2, 1): "right"}
H_LEVEL = {"straight": 0, "slightly_left": 1, "slightly_right": 1, "left": 2, "right": 2}
V_ZONES = ("high", "eye", "low")
HAND_DIRS = ("hand_left", "hand_right", "hand_up", "hand_down", "hand_up_left", "hand_up_right",
             "hand_down_left", "hand_down_right", "hand_forward")


@dataclass(frozen=True)
class Control:
    event: str
    value: int | None = None


@dataclass(frozen=True)
class Frame:
    detections: tuple[Detection, ...] = ()
    purpose: str = "find"
    burst_id: int = 0
    motion: float = 0.0


@dataclass(frozen=True)
class Tick:
    pass


Event = Union[Control, Frame, Tick]


@dataclass(frozen=True)
class Say:
    key: str
    params: dict = field(default_factory=dict)
    interrupt: bool = False


@dataclass(frozen=True)
class Tone:
    pan: float = 0.0
    interval_ms: int | None = None
    freq_hz: int = 880
    duration_ms: int = 60


@dataclass(frozen=True)
class Stream:
    on: bool
    purpose: str = "find"
    burst: int | None = None
    burst_id: int = 0


Effect = Union[Say, Tone, Stream]


def say(key: str, interrupt: bool = False, **params) -> Say:
    return Say(key, params, interrupt)


@dataclass(frozen=True)
class Tracking:
    history: tuple[Detection | None, ...] = ()
    last_seen_at: float | None = None
    last_box: Detection | None = None
    h_dir: str | None = None
    v_zone: str | None = None
    said_h: str | None = None
    said_v: str | None = None
    said_at: float | None = None
    reach_since: float | None = None
    tone: tuple[float, int] | None = None
    closer_ref_h: float | None = None
    closer_said_at: float | None = None
    hand_said: str | None = None
    hand_said_at: float | None = None
    hand_touch_since: float | None = None
    hand_offset: tuple[float, float] | None = None
    hand_ratio: float | None = None
    ghost_box: Detection | None = None
    ghost_since: float | None = None
    motion_until: float | None = None


@dataclass(frozen=True)
class Identify:
    burst_id: int
    started_at: float
    resume: Mode
    picks: tuple[tuple[str, float] | None, ...] = ()
    seen: tuple[tuple[tuple[str, float], ...], ...] = ()


@dataclass(frozen=True)
class State:
    mode: Mode = Mode.STANDBY
    items: tuple[ListItem, ...] = ()
    index: int = 0
    target: str | None = None
    search_ref: float | None = None
    not_found_said_at: float | None = None
    track: Tracking = Tracking()
    other_history: tuple[str | None, ...] = ()
    wrong_item_said_at: float | None = None
    identify: Identify | None = None
    burst_counter: int = 0
    volume: int | None = None

    @property
    def current_item(self) -> ListItem | None:
        return self.items[self.index] if 0 <= self.index < len(self.items) else None

    @property
    def streaming(self) -> bool:
        return self.mode in FIND_MODES or self.mode == Mode.IDENTIFYING


def initial_state(items: tuple[ListItem, ...] | list[ListItem] = (), index: int = 0) -> State:
    items = tuple(items)
    return State(items=items, index=index if 0 <= index < len(items) else 0)


def with_items(state: State, items: tuple[ListItem, ...] | list[ListItem], index: int | None = None) -> State:
    items = tuple(items)
    idx = state.index if index is None else index
    if not items:
        idx = 0
    else:
        idx = min(max(idx, 0), len(items) - 1)
    return replace(state, items=items, index=idx)


def _zone_with_hysteresis(zone_fn, value: float, prev: int | None, hyst: float) -> int:
    raw = zone_fn(value)
    if prev is None or raw == prev:
        return raw
    if raw > prev:
        return max(prev, zone_fn(value - hyst))
    return min(prev, zone_fn(value + hyst))


def adjusted_center(box: Detection, cfg: GuidanceConfig) -> tuple[float, float]:
    cx = 1.0 - box.cx if cfg.flip_horizontal else box.cx
    return cx, box.cy + cfg.vertical_offset


def classify_horizontal(cx: float, prev: str | None, cfg: GuidanceConfig) -> str:
    def zone(a: float) -> int:
        return 0 if a < cfg.straight_tol else (1 if a < cfg.slight_tol else 2)

    offset = cx - 0.5
    level = _zone_with_hysteresis(zone, abs(offset), H_LEVEL.get(prev) if prev else None,
                                  cfg.direction_hysteresis)
    return H_DIRS[(level, -1 if offset < 0 else 1)]


def classify_vertical(cy: float, prev: str | None, cfg: GuidanceConfig) -> str:
    def zone(y: float) -> int:
        return 0 if y < cfg.high_shelf_max else (2 if y > cfg.low_shelf_min else 1)

    prev_idx = V_ZONES.index(prev) if prev else None
    return V_ZONES[_zone_with_hysteresis(zone, cy, prev_idx, cfg.direction_hysteresis)]


def pick_hand(dets: tuple[Detection, ...], cfg: GuidanceConfig) -> Detection | None:
    hands = [d for d in dets if d.cls == cfg.hand_class and d.conf >= cfg.hand_conf]
    return max(hands, key=lambda d: d.conf) if hands else None


def hand_on_item(hand: Detection, item: Detection, cfg: GuidanceConfig) -> bool:
    ix = max(0.0, min(hand.x2, item.x2) - max(hand.x1, item.x1))
    iy = max(0.0, min(hand.y2, item.y2) - max(hand.y1, item.y1))
    inter = ix * iy
    hand_area = hand.w * hand.h
    item_area = item.w * item.h
    inside = item.x1 <= hand.cx <= item.x2 and item.y1 <= hand.cy <= item.y2
    over_hand = hand_area > 0 and inter / hand_area >= cfg.hand_touch_overlap
    over_item = item_area > 0 and inter / item_area >= cfg.hand_touch_overlap
    return inside or over_hand or over_item


def hand_direction(hand: Detection, item: Detection, cfg: GuidanceConfig) -> str:
    hx, hy = adjusted_center(hand, cfg)
    ix, iy = adjusted_center(item, cfg)
    dx, dy = ix - hx, iy - hy
    h = "" if abs(dx) < cfg.hand_cue_tol else ("right" if dx > 0 else "left")
    v = "" if abs(dy) < cfg.hand_cue_tol else ("down" if dy > 0 else "up")
    if not h and not v:
        return "hand_forward"
    return "hand_" + "_".join(p for p in (v, h) if p)


def hand_anchor(item: Detection, hand: Detection,
                cfg: GuidanceConfig) -> tuple[tuple[float, float], float] | None:
    if not hand_on_item(hand, item, cfg):
        return None
    if hand.h <= 0 or item.h <= 0:
        return None
    ratio = item.h / hand.h
    if not cfg.hand_ghost_min_ratio <= ratio <= cfg.hand_ghost_max_ratio:
        return None
    dx, dy = item.cx - hand.cx, item.cy - hand.cy
    if (dx * dx + dy * dy) ** 0.5 > cfg.hand_ghost_max_offset:
        return None
    return (dx, dy), ratio


def ghost_from_hand(cls: str, hand: Detection, offset: tuple[float, float],
                    ratio: float) -> Detection:
    cx = min(1.0, max(0.0, hand.cx + offset[0]))
    cy = min(1.0, max(0.0, hand.cy + offset[1]))
    w = max(0.01, hand.w * ratio)
    h = max(0.01, hand.h * ratio)
    return Detection(cls=cls, conf=hand.conf, x1=cx - w / 2, y1=cy - h / 2,
                     x2=cx + w / 2, y2=cy + h / 2)


def select_target(dets: tuple[Detection, ...], target: str | None, last_box: Detection | None,
                  cfg: GuidanceConfig) -> Detection | None:
    cands = [d for d in dets if d.cls == target and d.conf >= cfg.conf_find]
    if not cands:
        return None
    if last_box is not None:
        best = max(cands, key=lambda d: d.iou(last_box))
        if best.iou(last_box) >= cfg.iou_track_min:
            return best
    return max(cands, key=lambda d: d.conf)


def is_stable(history: tuple[Detection | None, ...], cfg: GuidanceConfig) -> bool:
    return sum(1 for d in history if d is not None) >= cfg.stable_k


def identify_candidates(dets: tuple[Detection, ...], cfg: GuidanceConfig) -> tuple[tuple[str, float], ...]:
    best: dict[str, float] = {}
    for d in dets:
        if d.cls in cfg.non_item_classes or d.conf < cfg.conf_identify:
            continue
        best[d.cls] = max(best.get(d.cls, 0.0), d.conf)
    return tuple(best.items())


def pick_identify_candidate(dets: tuple[Detection, ...], cfg: GuidanceConfig) -> tuple[str, float] | None:
    dets = tuple(d for d in dets if d.cls not in cfg.non_item_classes)
    if not dets:
        return None

    def score(d: Detection) -> float:
        dist = ((d.cx - 0.5) ** 2 + (d.cy - 0.5) ** 2) ** 0.5
        return d.conf - cfg.identify_center_weight * dist

    best = max(dets, key=score)
    return best.cls, best.conf


def tone_for(box: Detection, mode: Mode, cfg: GuidanceConfig) -> tuple[float, int]:
    cx, _ = adjusted_center(box, cfg)
    pan = max(-1.0, min(1.0, (cx - 0.5) * 2))
    if mode == Mode.WITHIN_REACH:
        return round(pan, 2), cfg.tone_interval_min_ms
    centered = 1.0 - min(1.0, abs(cx - 0.5) / 0.5)
    size = min(1.0, box.h / cfg.reach_h) if cfg.reach_h > 0 else 1.0
    closeness = 0.5 * centered + 0.5 * size
    span = cfg.tone_interval_max_ms - cfg.tone_interval_min_ms
    return round(pan, 2), int(round(cfg.tone_interval_max_ms - span * closeness))


def vote_identify(picks: tuple[tuple[str, float] | None, ...], cfg: GuidanceConfig) -> str | None:
    votes = Counter(p[0] for p in picks if p is not None and p[1] >= cfg.conf_identify)
    if not votes:
        return None
    ranked = votes.most_common()
    winner, count = ranked[0]
    if count < cfg.identify_min_votes:
        return None
    if len(ranked) > 1 and ranked[1][1] == count:
        return None
    return winner


def vote_identify_many(seen: tuple[tuple[tuple[str, float], ...], ...],
                       cfg: GuidanceConfig) -> list[str]:
    counts: Counter[str] = Counter()
    best_conf: dict[str, float] = {}
    for frame_objs in seen:
        for cls, conf in frame_objs:
            if conf < cfg.conf_identify:
                continue
            counts[cls] += 1
            best_conf[cls] = max(best_conf.get(cls, 0.0), conf)
    if not counts:
        return []
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], -best_conf[kv[0]], kv[0]))
    if ranked[0][1] < cfg.identify_min_votes:
        return []
    if cfg.identify_max_objects == 1:
        if len(ranked) > 1 and ranked[1][1] == ranked[0][1]:
            return []
        return [ranked[0][0]]
    return [cls for cls, count in ranked
            if count >= cfg.identify_min_votes][:cfg.identify_max_objects]


def next_pending_index(items: tuple[ListItem, ...], start: int) -> int | None:
    n = len(items)
    for k in range(1, n + 1):
        i = (start + k) % n
        if items[i].status == PENDING:
            return i
    return None


def step(state: State, event: Event, now: float, cfg: GuidanceConfig) -> tuple[State, list[Effect]]:
    if isinstance(event, Control):
        state, fx = _on_control(state, event, now, cfg)
    elif isinstance(event, Frame):
        state, fx = _on_frame(state, event, now, cfg)
    else:
        fx = []
    state, tfx = _timers(state, now, cfg)
    return state, fx + tfx


def _stop_tone(s: State) -> tuple[State, list[Effect]]:
    if s.track.tone is None:
        return s, []
    return replace(s, track=replace(s.track, tone=None)), [Tone(interval_ms=None)]


def _streaming_now(s: State, cfg: GuidanceConfig) -> bool:
    return (s.streaming
            or (cfg.stream_in_idle and s.mode == Mode.IDLE)
            or (cfg.stream_in_off and s.mode == Mode.STANDBY))


def _leave_find(s: State, cfg: GuidanceConfig, *, keep_stream: bool = False) -> tuple[State, list[Effect]]:
    if not _streaming_now(s, cfg):
        return s, []
    s, fx = _stop_tone(s)
    s = replace(s, target=None, track=Tracking(), other_history=(), identify=None,
                search_ref=None, not_found_said_at=None)
    return s, fx + [Stream(on=True, purpose="find") if keep_stream else Stream(on=False)]


def _start_search(s: State, target: str, now: float, cfg: GuidanceConfig) -> State:
    return replace(s, mode=Mode.SEARCHING, target=target, track=Tracking(), other_history=(),
                   search_ref=now, not_found_said_at=None, identify=None)


def _announce_item(s: State) -> Say:
    item = s.items[s.index]
    key = "item_announce_found" if item.status == FOUND else "item_announce"
    return say(key, interrupt=True, n=s.index + 1, total=len(s.items), item=item.name)


def _on_control(s: State, ev: Control, now: float, cfg: GuidanceConfig) -> tuple[State, list[Effect]]:
    e = ev.event
    if e == "volume_set":
        return replace(s, volume=ev.value), []
    if e == "shutdown":
        s, fx = _leave_find(s, cfg)
        return replace(s, mode=Mode.STANDBY), fx
    if e == "toggle_found":
        if s.mode == Mode.IDENTIFYING:
            return s, []
        return _toggle_current_item(s, now, cfg)
    if e == "identify":
        if s.mode == Mode.IDENTIFYING:
            return s, []
        if not s.items:
            return s, [say("list_empty", interrupt=True)]
        return _start_identify(s, now, cfg)
    if e == "mode_off":
        s, fx = _leave_find(s, cfg, keep_stream=cfg.stream_in_off)
        if cfg.stream_in_off and not any(isinstance(effect, Stream) and effect.on for effect in fx):
            fx.append(Stream(on=True, purpose="find"))
        return replace(s, mode=Mode.STANDBY), fx
    if e == "mode_on":
        if s.mode == Mode.STANDBY:
            if cfg.auto_find_on_mode_on:
                if not s.items:
                    fx: list[Effect] = [say("list_empty", interrupt=True)]
                    if cfg.stream_in_idle:
                        fx.append(Stream(on=True, purpose="find"))
                    return replace(s, mode=Mode.IDLE), fx
                item = s.items[s.index]
                if item.status == FOUND:
                    fx = [_announce_item(s)]
                    if cfg.stream_in_idle:
                        fx.append(Stream(on=True, purpose="find"))
                    return replace(s, mode=Mode.IDLE), fx
                target = item.name
                s = _start_search(s, target, now, cfg)
                return s, [say("searching", interrupt=True, item=target),
                           Stream(on=True, purpose="find")]
            fx = [say("ready", interrupt=True)]
            if cfg.stream_in_idle:
                fx.append(Stream(on=True, purpose="find"))
            return replace(s, mode=Mode.IDLE), fx
        return s, []

    if s.mode == Mode.STANDBY:
        return s, []
    if s.mode == Mode.IDENTIFYING:
        return s, []

    if e == "identify":
        return _start_identify(s, now, cfg)
    if e in ("next_item", "prev_item"):
        if not s.items:
            return s, [say("list_empty", interrupt=True)]
        step_by = 1 if e == "next_item" else -1
        new_index = (s.index + step_by) % len(s.items)
        will_search = (cfg.auto_find_on_mode_on
                       and s.items[new_index].status == PENDING)
        s, fx = _leave_find(s, cfg, keep_stream=cfg.stream_in_idle or will_search)
        s = replace(s, mode=Mode.IDLE, index=new_index)
        fx.append(_announce_item(s))
        if will_search:
            target = s.items[s.index].name
            s = _start_search(s, target, now, cfg)
            if not any(isinstance(effect, Stream) and effect.on for effect in fx):
                fx.append(Stream(on=True, purpose="find"))
        return s, fx
    if e == "enter":
        return _on_enter(s, now, cfg)
    if e == "help":
        return s, [say("help", interrupt=True)]
    if e == "status":
        return s, [_status(s)]
    return s, []


def _status(s: State) -> Say:
    if not s.items:
        return say("list_empty", interrupt=True)
    found = sum(1 for it in s.items if it.status == FOUND)
    if found == len(s.items):
        return say("status_done", interrupt=True, total=len(s.items))
    return say("status", interrupt=True, found=found, total=len(s.items), item=s.items[s.index].name)


def _on_enter(s: State, now: float, cfg: GuidanceConfig) -> tuple[State, list[Effect]]:
    if s.mode == Mode.IDLE:
        if not s.items:
            return s, [say("list_empty", interrupt=True)]
        target = s.items[s.index].name
        s = _start_search(s, target, now, cfg)
        return s, [say("searching", interrupt=True, item=target),
                   Stream(on=True, purpose="find")]
    if s.mode in (Mode.SEARCHING, Mode.GUIDING):
        s, fx = _leave_find(s, cfg, keep_stream=cfg.stream_in_idle)
        return replace(s, mode=Mode.IDLE), fx + [say("search_stopped", interrupt=True)]
    if s.mode == Mode.WITHIN_REACH:
        return _check_off(s, cfg, now)
    return s, []


def _check_off(s: State, cfg: GuidanceConfig, now: float) -> tuple[State, list[Effect]]:
    target = s.target
    items = tuple(replace(it, status=FOUND) if i == s.index else it for i, it in enumerate(s.items))
    nxt = next_pending_index(items, s.index)
    keep_stream = cfg.stream_in_idle or (cfg.auto_find_on_mode_on and nxt is not None)
    s, fx = _leave_find(s, cfg, keep_stream=keep_stream)
    if nxt is None:
        s = replace(s, mode=Mode.IDLE, items=items)
        return s, fx + [say("checked_off_done", interrupt=True, item=target)]
    s = replace(s, items=items, index=nxt)
    if cfg.auto_find_on_mode_on:
        s = _start_search(s, items[nxt].name, now, cfg)
        if not any(isinstance(effect, Stream) and effect.on for effect in fx):
            fx.append(Stream(on=True, purpose="find"))
    else:
        s = replace(s, mode=Mode.IDLE)
    return s, fx + [say("checked_off_next", interrupt=True, item=target, next=items[nxt].name)]


def _toggle_current_item(s: State, now: float, cfg: GuidanceConfig) -> tuple[State, list[Effect]]:
    if not s.items:
        return s, [say("list_empty", interrupt=True)]

    item = s.items[s.index]
    marking_found = item.status == PENDING
    items = tuple(replace(it, status=FOUND if marking_found else PENDING)
                  if i == s.index else it for i, it in enumerate(s.items))
    nxt = next_pending_index(items, s.index) if marking_found else None
    on = s.mode != Mode.STANDBY
    will_search = (cfg.auto_find_on_mode_on and on
                   and (not marking_found or nxt is not None))

    fx: list[Effect] = []
    if s.mode in FIND_MODES:
        s, fx = _leave_find(s, cfg, keep_stream=cfg.stream_in_idle or will_search)
        s = replace(s, mode=Mode.IDLE)
    s = replace(s, items=items)

    if marking_found:
        if nxt is None:
            fx.append(say("item_marked_found_done", interrupt=True, item=item.name))
            return s, fx
        s = replace(s, index=nxt)
        fx.append(say("item_marked_found_next", interrupt=True,
                      item=item.name, next=items[nxt].name))
        if will_search:
            s = _start_search(s, items[nxt].name, now, cfg)
            if not any(isinstance(effect, Stream) and effect.on for effect in fx):
                fx.append(Stream(on=True, purpose="find"))
        return s, fx

    fx.append(say("item_marked_pending", interrupt=True, item=item.name))
    if will_search:
        s = _start_search(s, item.name, now, cfg)
        if not any(isinstance(effect, Stream) and effect.on for effect in fx):
            fx.append(Stream(on=True, purpose="find"))
    return s, fx


def _start_identify(s: State, now: float, cfg: GuidanceConfig) -> tuple[State, list[Effect]]:
    resume = s.mode
    s, fx = _stop_tone(s)
    burst_id = (s.burst_counter % 0xFFFF) + 1
    s = replace(s, mode=Mode.IDENTIFYING, burst_counter=burst_id,
                identify=Identify(burst_id=burst_id, started_at=now, resume=resume))
    return s, fx + [say("identifying"),
                    Stream(on=True, purpose="identify", burst=cfg.identify_burst, burst_id=burst_id)]


def _finish_identify(s: State, now: float, cfg: GuidanceConfig) -> tuple[State, list[Effect]]:
    ident = s.identify
    assert ident is not None
    if len(ident.picks) < cfg.identify_min_votes:
        cue = say("not_sure_loss", interrupt=True)
    else:
        if cfg.identify_max_objects == 1:
            winner = vote_identify(ident.picks, cfg)
            winners = [winner] if winner is not None else []
        else:
            winners = vote_identify_many(ident.seen, cfg)
        if not winners:
            cue = say("not_sure", interrupt=True)
        elif len(winners) > 1:
            cue = say("identified_many", interrupt=True, items=winners)
        else:
            winner = winners[0]
            if any(it.name == winner and it.status == PENDING for it in s.items):
                cue = say("identified_on_list", interrupt=True, item=winner)
            else:
                cue = say("identified", interrupt=True, item=winner)
    if ident.resume in FIND_MODES and s.target is not None:
        s = _start_search(s, s.target, now, cfg)
        return s, [cue, Stream(on=True, purpose="find")]
    s = replace(s, mode=Mode.IDLE if ident.resume != Mode.STANDBY else Mode.STANDBY,
                identify=None, target=None)
    keep_stream = ((s.mode == Mode.IDLE and cfg.stream_in_idle)
                   or (s.mode == Mode.STANDBY and cfg.stream_in_off))
    return s, [cue, Stream(on=True, purpose="find") if keep_stream else Stream(on=False)]


def _on_frame(s: State, f: Frame, now: float, cfg: GuidanceConfig) -> tuple[State, list[Effect]]:
    if s.mode == Mode.IDENTIFYING:
        ident = s.identify
        if ident is None or f.purpose != "identify" or f.burst_id != ident.burst_id:
            return s, []
        ident = replace(
            ident,
            picks=ident.picks + (pick_identify_candidate(f.detections, cfg),),
            seen=ident.seen + (identify_candidates(f.detections, cfg),),
        )
        s = replace(s, identify=ident)
        if len(ident.picks) >= cfg.identify_burst:
            return _finish_identify(s, now, cfg)
        return s, []

    if s.mode not in FIND_MODES or f.purpose != "find" or s.target is None:
        return s, []

    hint = s.track.ghost_box if s.track.ghost_box is not None else s.track.last_box
    det = select_target(f.detections, s.target, hint, cfg)
    track = replace(s.track, history=(s.track.history + (det,))[-cfg.stable_n:])
    hand = pick_hand(f.detections, cfg) if cfg.hand_guidance_enabled else None

    if cfg.camera_motion_freeze > 0 and f.motion >= cfg.camera_motion_freeze:
        track = replace(track, motion_until=now + cfg.camera_motion_settle_s)
        if track.ghost_box is not None:
            track = replace(track, ghost_since=now)

    if det is not None:
        track = replace(track, last_seen_at=now, last_box=det,
                        ghost_box=None, ghost_since=None)
        if hand is not None and cfg.hand_ghost_enabled:
            anchor = hand_anchor(det, hand, cfg)
            track = replace(track,
                            hand_offset=anchor[0] if anchor is not None else None,
                            hand_ratio=anchor[1] if anchor is not None else None)
    s = replace(s, track=track)

    speak_directions = not (hand is not None and cfg.hand_guidance_always)

    if s.mode == Mode.SEARCHING:
        if det is not None:
            s = replace(s, search_ref=now)
        if is_stable(track.history, cfg) and track.last_box is not None:
            s = replace(s, mode=Mode.GUIDING, other_history=())
            fx: list[Effect] = [say("found", interrupt=True, item=s.target)]
            s, gfx = _guide(s, track.last_box, now, cfg, acquired=True,
                            speak_directions=speak_directions)
            fx += gfx
            if hand is not None and (cfg.hand_guidance_always or s.mode == Mode.WITHIN_REACH):
                s, hfx = _guide_hand(s, f, track.last_box, now, cfg, hand=hand)
                fx += hfx
            return s, fx
        return _check_wrong_item(s, f, det, now, cfg)

    if det is None:
        track = _occlusion_track(track, hand, now, cfg)
        s = replace(s, track=track)
        ghost = track.ghost_box
        if ghost is None:
            return s, []
        fx = []
        s, tfx = _update_tone(s, ghost, cfg)
        fx += tfx
        if hand is not None and (cfg.hand_guidance_always or s.mode == Mode.WITHIN_REACH):
            s, hfx = _guide_hand(s, f, ghost, now, cfg, hand=hand)
            fx += hfx
        return s, fx

    s, fx = _guide(s, det, now, cfg, acquired=False, speak_directions=speak_directions)
    if hand is not None and (cfg.hand_guidance_always or s.mode == Mode.WITHIN_REACH):
        s, hfx = _guide_hand(s, f, det, now, cfg, hand=hand)
        fx += hfx
    return s, fx


def _occlusion_track(t: Tracking, hand: Detection | None, now: float,
                     cfg: GuidanceConfig) -> Tracking:
    if not cfg.hand_ghost_enabled or hand is None or t.last_box is None:
        return replace(t, ghost_box=None, ghost_since=None, hand_touch_since=None)
    if t.hand_offset is not None and t.hand_ratio is not None:
        box = ghost_from_hand(t.last_box.cls, hand, t.hand_offset, t.hand_ratio)
    else:
        box = t.last_box
    if not hand_on_item(hand, box, cfg):
        return replace(t, ghost_box=None, ghost_since=None, hand_touch_since=None)
    since = t.ghost_since if t.ghost_since is not None else now
    return replace(t, ghost_box=box, ghost_since=since)


def _guide_hand(s: State, f: Frame, item: Detection, now: float,
                cfg: GuidanceConfig, hand: Detection | None = None) -> tuple[State, list[Effect]]:
    if not cfg.hand_guidance_enabled:
        return s, []
    t = s.track
    if hand is None:
        hand = pick_hand(f.detections, cfg)
    if hand is None:
        return replace(s, track=replace(t, hand_touch_since=None)), []
    if hand_on_item(hand, item, cfg):
        since = t.hand_touch_since if t.hand_touch_since is not None else now
        t = replace(t, hand_touch_since=since)
        s = replace(s, track=t)
        if now - since < cfg.hand_touch_hold_s or t.hand_said == "hand_on_item":
            return s, []
        s = replace(s, track=replace(t, hand_said="hand_on_item", hand_said_at=now))
        fx: list[Effect] = [say("hand_on_item", interrupt=True)]
        if cfg.hand_auto_check_off:
            s, cfx = _check_off(s, cfg, now)
            fx += cfx
        return s, fx
    word = hand_direction(hand, item, cfg)
    t = replace(t, hand_touch_since=None)
    due = t.hand_said_at is None or now - t.hand_said_at >= cfg.hand_repeat_s
    if word != t.hand_said or due:
        t = replace(t, hand_said=word, hand_said_at=now)
        return replace(s, track=t), [say("hand_dir", hd=word)]
    return replace(s, track=t), []


def _check_wrong_item(s: State, f: Frame, det: Detection | None, now: float,
                      cfg: GuidanceConfig) -> tuple[State, list[Effect]]:
    if not cfg.wrong_item_enabled:
        return s, []
    other: str | None = None
    if det is None:
        cands = [d for d in f.detections
                 if d.cls != s.target and d.cls not in cfg.non_item_classes
                 and d.conf >= cfg.conf_wrong_item
                 and abs(adjusted_center(d, cfg)[0] - 0.5) < cfg.wrong_item_center_tol
                 and abs(d.cy - 0.5) < cfg.wrong_item_center_tol * 2]
        if cands:
            other = max(cands, key=lambda d: d.conf).cls
    hist = (s.other_history + (other,))[-cfg.stable_n:]
    s = replace(s, other_history=hist)
    if other is None or hist.count(other) < cfg.stable_k:
        return s, []
    if s.wrong_item_said_at is not None and now - s.wrong_item_said_at < cfg.wrong_item_repeat_s:
        return s, []
    return replace(s, wrong_item_said_at=now), [say("wrong_item", other=other, item=s.target)]


def _guide(s: State, box: Detection, now: float, cfg: GuidanceConfig,
           acquired: bool, speak_directions: bool = True) -> tuple[State, list[Effect]]:
    t = s.track
    cx, cy = adjusted_center(box, cfg)
    h_dir = classify_horizontal(cx, t.h_dir, cfg)
    v_zone = classify_vertical(cy, t.v_zone, cfg)
    t = replace(t, h_dir=h_dir, v_zone=v_zone)
    fx: list[Effect] = []

    if s.mode == Mode.WITHIN_REACH:
        if h_dir == "straight" and box.h >= cfg.reach_h * cfg.reach_exit_ratio:
            s = replace(s, track=t)
            return _update_tone(s, box, cfg)
        s = replace(s, mode=Mode.GUIDING)
        t = replace(t, reach_since=None, said_h=None, said_at=None,
                    hand_said=None, hand_said_at=None, hand_touch_since=None)
    else:
        reach = h_dir == "straight" and box.h >= cfg.reach_h
        reach_since = (t.reach_since if t.reach_since is not None else now) if reach else None
        t = replace(t, reach_since=reach_since)
        if reach_since is not None and now - reach_since >= cfg.reach_hold_s:
            s = replace(s, mode=Mode.WITHIN_REACH, track=t)
            s, tfx = _update_tone(s, box, cfg)
            reach_cue = [] if not speak_directions else [
                say("within_reach", interrupt=True, item=s.target)]
            return s, reach_cue + tfx

    speak_v = acquired or v_zone != t.said_v
    changed = h_dir != t.said_h
    due = t.said_at is None or now - t.said_at >= cfg.direction_repeat_s
    if speak_directions and (changed or due or speak_v):
        if speak_v:
            fx.append(say("direction", h=h_dir, v=v_zone))
        else:
            fx.append(say("direction_h", h=h_dir))
        t = replace(t, said_h=h_dir, said_v=v_zone, said_at=now)
    if cfg.getting_closer_enabled and speak_directions:
        ref = t.closer_ref_h
        if ref is None or box.h < ref:
            t = replace(t, closer_ref_h=box.h)
        elif box.h >= ref * cfg.getting_closer_ratio and not fx and (
                t.closer_said_at is None or now - t.closer_said_at >= cfg.getting_closer_repeat_s):
            fx.append(say("getting_closer"))
            t = replace(t, closer_ref_h=box.h, closer_said_at=now)

    s = replace(s, track=t)
    s, tfx = _update_tone(s, box, cfg)
    return s, fx + tfx


def _update_tone(s: State, box: Detection, cfg: GuidanceConfig) -> tuple[State, list[Effect]]:
    if not cfg.tones_enabled:
        return s, []
    pan, interval = tone_for(box, s.mode, cfg)
    prev = s.track.tone
    if prev is not None and abs(prev[0] - pan) < cfg.tone_min_change_pan \
            and abs(prev[1] - interval) < cfg.tone_min_change_ms:
        return s, []
    s = replace(s, track=replace(s.track, tone=(pan, interval)))
    return s, [Tone(pan=pan, interval_ms=interval, freq_hz=cfg.tone_freq_hz,
                    duration_ms=cfg.tone_duration_ms)]


def _timers(s: State, now: float, cfg: GuidanceConfig) -> tuple[State, list[Effect]]:
    fx: list[Effect] = []
    if s.mode in TRACKING_MODES and s.track.last_seen_at is not None:
        hidden = now - s.track.last_seen_at
        if hidden > cfg.lost_timeout_s:
            frozen = s.track.motion_until is not None and now < s.track.motion_until
            covered = (s.track.ghost_box is not None and s.track.ghost_since is not None
                       and now - s.track.ghost_since <= cfg.hand_ghost_max_s
                       and hidden <= cfg.lost_timeout_s + cfg.hand_ghost_max_s)
            motion_ok = frozen and hidden <= cfg.lost_timeout_s + cfg.camera_motion_max_freeze_s
            if not (covered or motion_ok):
                s, tfx = _stop_tone(s)
                s = replace(s, mode=Mode.SEARCHING, track=Tracking(), other_history=(),
                            search_ref=now, not_found_said_at=None)
                fx += tfx + [say("lost", interrupt=True)]

    if s.mode == Mode.SEARCHING and s.search_ref is not None \
            and now - s.search_ref >= cfg.not_found_prompt_s \
            and (s.not_found_said_at is None or now - s.not_found_said_at >= cfg.not_found_repeat_s):
        s = replace(s, not_found_said_at=now)
        fx.append(say("not_seeing", item=s.target))

    if s.mode == Mode.IDENTIFYING and s.identify is not None \
            and now - s.identify.started_at >= cfg.identify_timeout_s:
        s, ifx = _finish_identify(s, now, cfg)
        fx += ifx
    return s, fx
