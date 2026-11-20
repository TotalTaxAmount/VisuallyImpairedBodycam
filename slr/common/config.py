from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from slr.common.catalog import (
    Catalog,
    CatalogError,
)
from slr.common.catalog import (
    load_catalog as _load_catalog,
)


class ConfigError(Exception):
    pass


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Rooted(_Model):
    _root: Path = PrivateAttr(default_factory=Path.cwd)

    @property
    def root(self) -> Path:
        return self._root

    def path(self, p: str | Path) -> Path:
        p = Path(p)
        return p if p.is_absolute() else self._root / p


class NetworkConfig(_Model):
    host: str = "0.0.0.0"
    ws_port: int = 8765
    udp_port: int = 8766
    http_port: int = 8767
    mdns: bool = True


class ModelConfig(_Model):
    backend: Literal["fast_grocery", "scripted"] = "fast_grocery"
    catalog_file: str = "config/catalog.yaml"
    device: str = "auto"

    fast_detector_engine: str = "models/tensorrt/shelf_world_s.engine"
    fast_detector_imgsz: int = 640
    fast_detector_conf: float = 0.10
    fast_detector_iou: float = 0.5
    fast_max_det: int = 100
    fast_clip_max_crops: int = 24

    fast_clip_model: str = "openai/clip-vit-base-patch16"
    fast_clip_dir: str | None = "models/clip-vit-base-patch16"
    fast_clip_engine: str | None = "models/tensorrt/clip_vit_b16_fp16.engine"
    fast_item_min_score: float = 0.30
    fast_item_margin: float = 0.02
    fast_prompt_from_box: bool = True
    fast_clip_half: bool = True
    fast_clip_batch: int = 16

    fast_hand_engine: str | None = "models/tensorrt/hand_egohands_960.engine"
    fast_hand_imgsz: int = 960
    fast_hand_conf: float = 0.30
    fast_max_hands: int = 2

    fast_min_box: int = 40
    fast_nms_iou: float = 0.30

    scripted_file: str | None = None

    @model_validator(mode="after")
    def _check_fast(self) -> ModelConfig:
        if not self.fast_detector_engine:
            raise ValueError("fast_detector_engine cannot be empty")
        if not self.catalog_file:
            raise ValueError("catalog_file cannot be empty")
        if not self.fast_clip_model:
            raise ValueError("fast_clip_model cannot be empty")
        if self.fast_hand_engine is not None and not self.fast_hand_engine:
            raise ValueError("fast_hand_engine must be a path or null")
        if self.fast_clip_engine is not None and not self.fast_clip_engine:
            raise ValueError("fast_clip_engine must be a path or null")
        if self.fast_clip_dir is not None and not self.fast_clip_dir:
            raise ValueError("fast_clip_dir must be a path or null")
        if not 0 <= self.fast_detector_conf <= 1:
            raise ValueError("fast_detector_conf must be in [0, 1]")
        for name in ("fast_item_min_score", "fast_hand_conf", "fast_detector_iou", "fast_nms_iou"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if not 0 <= self.fast_item_margin <= 1:
            raise ValueError("fast_item_margin must be in [0, 1]")
        for name in ("fast_detector_imgsz", "fast_hand_imgsz", "fast_max_det",
                     "fast_max_hands", "fast_clip_batch", "fast_min_box",
                     "fast_clip_max_crops"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        return self

    @property
    def active_model(self) -> str:
        if self.backend == "fast_grocery":
            return self.fast_detector_engine
        return self.scripted_file or "scripted"


class GuidanceConfig(_Model):
    conf_find: float = 0.30
    conf_identify: float = 0.33
    conf_wrong_item: float = 0.33

    stable_k: int = 3
    stable_n: int = 5
    iou_track_min: float = 0.3

    not_found_prompt_s: float = 4.0
    not_found_repeat_s: float = 8.0
    lost_timeout_s: float = 1.5
    direction_repeat_s: float = 1.5

    straight_tol: float = 0.08
    slight_tol: float = 0.25
    high_shelf_max: float = 0.33
    low_shelf_min: float = 0.66
    vertical_offset: float = 0.0
    direction_hysteresis: float = 0.02
    flip_horizontal: bool = False

    reach_h: float = 0.35
    reach_hold_s: float = 1.0
    reach_exit_ratio: float = 0.8

    identify_burst: int = 5
    identify_min_votes: int = 3
    identify_timeout_s: float = 1.5
    identify_center_weight: float = 0.5
    identify_max_objects: int = 1

    wrong_item_enabled: bool = True
    wrong_item_center_tol: float = 0.15
    wrong_item_repeat_s: float = 5.0

    non_item_classes: list[str] = ["hand"]

    hand_guidance_enabled: bool = True
    hand_guidance_always: bool = False
    hand_class: str = "hand"
    hand_conf: float = 0.5
    hand_cue_tol: float = 0.08
    hand_touch_overlap: float = 0.3
    hand_touch_hold_s: float = 0.5
    hand_repeat_s: float = 1.5
    hand_auto_check_off: bool = True

    hand_ghost_enabled: bool = True
    hand_ghost_max_s: float = 1.2
    hand_ghost_max_offset: float = 0.15
    hand_ghost_min_ratio: float = 0.25
    hand_ghost_max_ratio: float = 4.0

    camera_motion_freeze: float = 0.008
    camera_motion_settle_s: float = 0.3
    camera_motion_max_freeze_s: float = 2.0

    tones_enabled: bool = True
    tone_freq_hz: int = 880
    tone_duration_ms: int = 60
    tone_interval_max_ms: int = 900
    tone_interval_min_ms: int = 120
    tone_min_change_ms: int = 60
    tone_min_change_pan: float = 0.1

    getting_closer_enabled: bool = False
    getting_closer_ratio: float = 1.3
    getting_closer_repeat_s: float = 3.0

    stream_max_fps: float = 10.0
    stream_in_idle: bool = False
    stream_in_off: bool = False
    auto_find_on_mode_on: bool = False

    @model_validator(mode="after")
    def _check(self) -> GuidanceConfig:
        if not 1 <= self.stable_k <= self.stable_n:
            raise ValueError("need 1 <= stable_k <= stable_n")
        if not 0 <= self.straight_tol < self.slight_tol <= 0.5:
            raise ValueError("need 0 <= straight_tol < slight_tol <= 0.5")
        if not 0 < self.high_shelf_max < self.low_shelf_min < 1:
            raise ValueError("need 0 < high_shelf_max < low_shelf_min < 1")
        if self.identify_min_votes > self.identify_burst:
            raise ValueError("identify_min_votes cannot exceed identify_burst")
        if not 1 <= self.identify_max_objects <= 10:
            raise ValueError("identify_max_objects must be in 1..10")
        if self.tone_interval_min_ms > self.tone_interval_max_ms:
            raise ValueError("tone_interval_min_ms must be <= tone_interval_max_ms")
        for name in ("conf_find", "conf_identify", "conf_wrong_item", "hand_conf", "hand_touch_overlap"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if not 0 <= self.hand_cue_tol < 0.5:
            raise ValueError("need 0 <= hand_cue_tol < 0.5")
        if not 0 < self.hand_ghost_max_s <= 10:
            raise ValueError("need 0 < hand_ghost_max_s <= 10")
        if not 0 <= self.hand_ghost_max_offset <= 0.5:
            raise ValueError("need 0 <= hand_ghost_max_offset <= 0.5")
        if not 0 < self.hand_ghost_min_ratio < self.hand_ghost_max_ratio <= 20:
            raise ValueError("need 0 < hand_ghost_min_ratio < hand_ghost_max_ratio <= 20")
        if not 0 <= self.camera_motion_freeze <= 0.5:
            raise ValueError("need 0 <= camera_motion_freeze <= 0.5")
        if not 0 <= self.camera_motion_settle_s <= 5:
            raise ValueError("need 0 <= camera_motion_settle_s <= 5")
        if not 0 <= self.camera_motion_max_freeze_s <= 20:
            raise ValueError("need 0 <= camera_motion_max_freeze_s <= 20")
        return self


class TTSConfig(_Model):
    engines: list[Literal["piper", "espeak", "pyttsx3", "beep"]] = ["piper", "espeak", "pyttsx3"]
    piper_voice: str = "models/voices/en_US-lessac-medium.onnx"
    piper_voice_url: str = ""
    length_scale: float = 1.0
    sample_rate: int = 22050


class VoiceConfig(_Model):
    enabled: bool = True
    model_dir: str = "models/vosk/vosk-model-small-en-us-0.15"
    model_url: str = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
    aliases_file: str = "config/voice_aliases.yaml"
    whisper_enabled: bool = True
    whisper_dir: str = "models/whisper"
    whisper_model_gpu: str = "small.en"
    whisper_model_cpu: str = "base.en"
    whisper_device: Literal["auto", "cuda", "cpu"] = "auto"


class ServerPaths(_Model):
    shopping_list: str = "data/shopping_list.yaml"
    user_catalog: str = "data/catalog_user.yaml"
    clips_dir: str = "data/clips"
    logs_dir: str = "data/logs"
    captured_dir: str = "data/captured"


class DebugViewConfig(_Model):
    enabled: bool = True
    window_name: str = "SLR SLR debug"


class ServerConfig(_Rooted):
    network: NetworkConfig = NetworkConfig()
    model: ModelConfig = ModelConfig()
    guidance: GuidanceConfig = GuidanceConfig()
    tts: TTSConfig = TTSConfig()
    voice: VoiceConfig = VoiceConfig()
    paths: ServerPaths = ServerPaths()
    debug_view: DebugViewConfig = DebugViewConfig()


class DeviceServerConfig(_Model):
    host: str = "127.0.0.1"
    ws_port: int = 8765
    udp_port: int = 8766
    http_port: int = 8767
    discovery_timeout_s: float = 5.0


class CameraConfig(_Model):
    backend: Literal["picamera2", "opencv", "file"] = "opencv"
    index: int = 0
    file: str | None = None
    width: int = 640
    height: int = 480


class StreamingConfig(_Model):
    max_fps: float = 10.0
    ack_timeout_ms: int = 300
    max_datagram_bytes: int = Field(60000, le=65000)
    jpeg_quality_start: int = 75
    jpeg_quality_step: int = 10
    jpeg_quality_min: int = 40
    jpeg_recover_ratio: float = 0.6
    jpeg_recover_frames: int = 10
    video_weak_s: float = 3.0


class AudioConfig(_Model):
    backend: Literal["sounddevice", "aplay", "null"] = "sounddevice"
    dac: Literal["tlv320dac3100", "none"] = "tlv320dac3100"
    device: str | int | None = None
    sample_rate: int = 22050
    blocksize: int = 512


class AdcConfig(_Model):
    spi_bus: int = 0
    spi_device: int = 0
    channel: int = Field(0, ge=0, le=1)
    max_speed_hz: int = 1_000_000


class VolumeCalibration(_Model):
    raw_min: float = 399
    raw_mid: float = 450
    raw_max: float = 501
    curve: Literal["piecewise", "log"] = "piecewise"

    @model_validator(mode="after")
    def _monotonic(self) -> VolumeCalibration:
        ascending = self.raw_min < self.raw_mid < self.raw_max
        descending = self.raw_min > self.raw_mid > self.raw_max
        if not (ascending or descending):
            raise ValueError("volume calibration points must be strictly monotonic (min, mid, max)")
        return self


class VolumeConfig(_Model):
    source: Literal["adc", "buttons", "keyboard"] = "adc"
    adc: AdcConfig = AdcConfig()
    calibration: VolumeCalibration = VolumeCalibration()
    sample_hz: float = 20.0
    median_n: int = 5
    hysteresis_steps: float = 0.5
    settle_ms: int = 300
    min_db: float = -30.0
    max_db: float = 0.0
    initial_level: int = Field(6, ge=0, le=10)


class ConnectionConfig(_Model):
    reconnect_initial_s: float = 0.5
    reconnect_max_s: float = 4.0
    heartbeat_s: float = 2.0
    http_timeout_s: float = 5.0


class DevicePaths(_Model):
    clip_cache: str = "data/device_clips"
    system_clips: str = "device_assets/system_clips"
    state_dir: str = "data/device_state"


class DeviceConfig(_Rooted):
    device_id: str = "slr-01"
    server: DeviceServerConfig = DeviceServerConfig()
    camera: CameraConfig = CameraConfig()
    streaming: StreamingConfig = StreamingConfig()
    audio: AudioConfig = AudioConfig()
    volume: VolumeConfig = VolumeConfig()
    connection: ConnectionConfig = ConnectionConfig()
    shutdown_command: list[str] = []
    paths: DevicePaths = DevicePaths()


EVENTS = (
    "next_item", "prev_item", "enter", "identify", "toggle_found", "mode_on", "mode_off",
    "volume_set", "help", "status", "shutdown",
)


class ButtonActions(_Model):
    short: str | None = None
    long: str | None = None
    hold: str | None = None


class ModeSwitchConfig(_Model):
    pin_a: int = 5
    pin_b: int = 6
    invert: bool = False
    debounce_ms: int = 80
    positions: dict[str, Literal["off", "on", "toggle"]] = {"00": "off", "11": "on", "01": "toggle"}
    toggle_latching: bool = False
    toggle_hold_s: float = 0.8


class IdentifyTriggers(_Model):
    mode_toggle: bool = True
    shutter_long_press: bool = True


class VolumeButtons(_Model):
    up: int = 23
    down: int = 24


class ControlsConfig(_Rooted):
    backend: Literal["auto", "gpio", "keyboard"] = "auto"
    buttons: dict[str, int] = {"shutter": 17, "advance": 27, "rewind": 22}
    button_pull_up: bool = True
    button_debounce_ms: int = 50
    long_press_s: float = 0.8
    hold_s: float = 2.0
    shutdown_hold_s: float = 5.0
    poll_hz: float = 100.0
    actions: dict[str, ButtonActions] = {}
    shutdown_combo: list[str] = ["shutter", "advance"]
    mode_switch: ModeSwitchConfig = ModeSwitchConfig()
    identify_triggers: IdentifyTriggers = IdentifyTriggers()
    volume_buttons: VolumeButtons = VolumeButtons()
    keyboard: dict[str, list[str]] = {}

    @model_validator(mode="after")
    def _check(self) -> ControlsConfig:
        allowed = set(EVENTS) | {"volume_up", "volume_down"}
        for button, acts in self.actions.items():
            if button not in self.buttons:
                raise ValueError(f"actions refers to unknown button {button!r}")
            for ev in (acts.short, acts.long, acts.hold):
                if ev is not None and ev not in allowed:
                    raise ValueError(f"unknown event {ev!r} for button {button!r}")
        for ev in self.keyboard:
            if ev not in allowed:
                raise ValueError(f"unknown keyboard event {ev!r}")
        for b in self.shutdown_combo:
            if b not in self.buttons:
                raise ValueError(f"shutdown_combo refers to unknown button {b!r}")
        for key in self.mode_switch.positions:
            if len(key) != 2 or set(key) - {"0", "1"}:
                raise ValueError(f"mode_switch position key {key!r} must look like '01'")
        if self.mode_switch.toggle_hold_s <= self.mode_switch.debounce_ms / 1000:
            raise ValueError("mode_switch.toggle_hold_s must be longer than debounce_ms")
        return self


def default_config_dir() -> Path:
    env = os.environ.get("SLR_CONFIG_DIR")
    return Path(env) if env else Path.cwd() / "config"


def read_yaml(path: Path) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except FileNotFoundError as e:
        raise ConfigError(f"config file not found: {path}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {path}: {e}") from e
    return data or {}


def deep_merge(base: dict, overlay: dict) -> dict:
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _build(model: type[_Rooted], data: dict, path: Path):
    try:
        cfg = model.model_validate(data)
    except Exception as e:
        raise ConfigError(f"invalid config in {path}:\n{e}") from e
    cfg._root = path.parent.parent.resolve()
    return cfg


def load_server_config(config_dir: Path | None = None) -> ServerConfig:
    path = (config_dir or default_config_dir()) / "server.yaml"
    return _build(ServerConfig, read_yaml(path), path)


def load_device_config(config_dir: Path | None = None, sim: bool = False) -> DeviceConfig:
    path = (config_dir or default_config_dir()) / "device.yaml"
    data = read_yaml(path)
    overlay = data.pop("sim", {}) or {}
    if sim:
        data = deep_merge(data, overlay)
    return _build(DeviceConfig, data, path)


def load_controls_config(config_dir: Path | None = None) -> ControlsConfig:
    path = (config_dir or default_config_dir()) / "controls.yaml"
    return _build(ControlsConfig, read_yaml(path), path)


def load_catalog(path: Path, user_path: Path | None = None) -> Catalog:
    try:
        return _load_catalog(Path(path), Path(user_path) if user_path is not None else None)
    except CatalogError as e:
        raise ConfigError(f"invalid catalog in {path}: {e}") from e


def load_classes(path: Path) -> dict[str, str]:
    return load_catalog(path).spoken_map()
