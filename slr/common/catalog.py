from __future__ import annotations

import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

ENTRY_KEYS = {"spoken", "prompts", "aliases", "non_item", "min_score"}

GENERIC_PROMPT = "a photo of {spoken}"

MAX_PROMPTS = 12
MAX_PROMPT_CHARS = 300


class CatalogError(ValueError):
    pass


@dataclass(frozen=True)
class CatalogItem:
    id: str
    spoken: str
    prompts: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    non_item: bool = False
    preset: bool = True
    min_score: float | None = None


def normalize_key(name: str) -> str:
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[-_]+", " ", text)
    return " ".join(text.split()).lower()


def slugify(name: str) -> str:
    text = normalize_key(name)
    slug = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if not slug:
        raise CatalogError(f"{name!r} is not a usable item name")
    return slug[:40].strip("_")


def default_prompts(spoken: str) -> tuple[str, ...]:
    return (GENERIC_PROMPT.format(spoken=spoken),)


_PHOTO_OPENINGS = ("a photo of", "a photograph of", "photo of", "a picture of", "an image of")


def as_photo_prompt(prompt: str) -> str:
    text = " ".join(str(prompt).split())
    if text.lower().startswith(_PHOTO_OPENINGS):
        return text
    return f"a photo of {text}"


def item_prompts(item: CatalogItem) -> tuple[str, ...]:
    if item.preset:
        return item.prompts or default_prompts(item.spoken)
    out: list[str] = [GENERIC_PROMPT.format(spoken=item.spoken)]
    for prompt in item.prompts:
        photo = as_photo_prompt(prompt)
        if photo not in out:
            out.append(photo)
    return tuple(out)


def box_prompt(item: CatalogItem, label: str) -> str:
    text = f"a {label} of {item.spoken}"
    return text if item.preset else as_photo_prompt(text)


@dataclass
class Catalog:
    preset: dict[str, CatalogItem] = field(default_factory=dict)
    user: dict[str, CatalogItem] = field(default_factory=dict)
    user_path: Path | None = None
    _by_key: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _mtime: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._reindex()
        self._remember_mtime()

    @property
    def items(self) -> tuple[CatalogItem, ...]:
        merged = dict(self.preset)
        merged.update(self.user)
        return tuple(merged.values())

    @property
    def item_ids(self) -> tuple[str, ...]:
        return tuple(it.id for it in self.items if not it.non_item)

    def item(self, item_id: str) -> CatalogItem | None:
        return self.user.get(item_id) or self.preset.get(item_id)

    def resolve(self, name: str) -> CatalogItem | None:
        item_id = self._by_key.get(normalize_key(name))
        return self.item(item_id) if item_id else None

    def spoken(self, item_id: str) -> str:
        item = self.item(item_id)
        return item.spoken if item is not None else item_id.replace("_", " ")

    def spoken_map(self) -> dict[str, str]:
        return {it.id: it.spoken for it in self.items}

    def item_map(self) -> dict[str, str]:
        return {it.id: it.spoken for it in self.items if not it.non_item}

    def prompts_for(self, item: CatalogItem | str) -> tuple[str, ...]:
        it = self.item(item) if isinstance(item, str) else item
        if it is None:
            raise CatalogError(f"unknown catalog item {item!r}")
        return item_prompts(it)

    def items_for(self, item_ids: list[str] | tuple[str, ...]) -> tuple[CatalogItem, ...]:
        out: list[CatalogItem] = []
        for item_id in item_ids:
            item = self.item(item_id)
            if item is None:
                item = CatalogItem(id=item_id, spoken=item_id.replace("_", " "), preset=False)
            out.append(item)
        return tuple(out)

    def is_preset(self, item_id: str) -> bool:
        it = self.item(item_id)
        return bool(it is not None and it.preset)

    def resolve_or_create(self, name: str) -> CatalogItem:
        found = self.resolve(name)
        if found is not None:
            return found
        item_id = slugify(name)
        existing = self.item(item_id)
        if existing is not None:
            return existing
        spoken = " ".join(str(name).split())
        item = CatalogItem(id=item_id, spoken=spoken, prompts=(), preset=False)
        self.user[item_id] = item
        self._reindex()
        self.save_user()
        return item

    def save_user(self) -> None:
        if self.user_path is None:
            return
        self.user_path.parent.mkdir(parents=True, exist_ok=True)
        data = {"items": {it.id: _entry_to_dict(it) for it in self.user.values()}}
        fd, tmp = tempfile.mkstemp(dir=self.user_path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("# Items added from the shopping-list page or `slr list add`.\n"
                    "# Prompts can be edited: better sentences give better detection.\n")
            yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
        os.replace(tmp, self.user_path)
        self._remember_mtime()

    def changed_on_disk(self) -> bool:
        if self.user_path is None:
            return False
        try:
            mtime = self.user_path.stat().st_mtime
        except FileNotFoundError:
            return self._mtime is not None
        return mtime != self._mtime

    def reload_user(self) -> None:
        if self.user_path is None:
            return
        self.user = (read_catalog_file(self.user_path, preset=False)
                     if self.user_path.exists() else {})
        self._reindex()
        self._remember_mtime()

    def _remember_mtime(self) -> None:
        try:
            self._mtime = self.user_path.stat().st_mtime if self.user_path else None
        except FileNotFoundError:
            self._mtime = None

    def set_prompts(self, item_id: str, prompts: list[str] | tuple[str, ...],
                    spoken: str | None = None) -> CatalogItem:
        cleaned = tuple(" ".join(str(p).split()) for p in prompts if str(p).strip())
        if not item_id or slugify(item_id) != item_id:
            raise CatalogError(f"{item_id!r} is not a valid item id")
        if not cleaned:
            raise CatalogError("an item needs at least one prompt")
        if len(cleaned) > MAX_PROMPTS:
            raise CatalogError(f"use at most {MAX_PROMPTS} prompts")
        for prompt in cleaned:
            if len(prompt) > MAX_PROMPT_CHARS:
                raise CatalogError(f"a prompt must be at most {MAX_PROMPT_CHARS} characters")

        current = self.item(item_id)
        if current is None:
            item = CatalogItem(id=item_id, spoken=spoken or item_id.replace("_", " "),
                               prompts=cleaned, preset=False)
        else:
            item = replace(current, prompts=cleaned, preset=False)
        self.user[item_id] = item
        self._reindex()
        self.save_user()
        return item

    def restore_prompts(self, item_id: str) -> None:
        if item_id in self.user:
            del self.user[item_id]
            self._reindex()
            self.save_user()

    def _reindex(self) -> None:
        by_key: dict[str, str] = {}
        for it in self.items:
            for key in (it.id, it.spoken, *it.aliases):
                by_key.setdefault(normalize_key(key), it.id)
            by_key.setdefault(normalize_key(it.id.replace("_", " ")), it.id)
        self._by_key = by_key


def _entry_to_dict(item: CatalogItem) -> dict:
    out: dict = {"spoken": item.spoken}
    if item.prompts:
        out["prompts"] = list(item.prompts)
    if item.aliases:
        out["aliases"] = list(item.aliases)
    if item.non_item:
        out["non_item"] = True
    if item.min_score is not None:
        out["min_score"] = item.min_score
    return out


def _parse_entry(item_id: str, value, path: Path, preset: bool) -> CatalogItem:
    if isinstance(value, str):
        return CatalogItem(id=item_id, spoken=value, preset=preset)
    if not isinstance(value, dict):
        raise CatalogError(f"{path}: item {item_id!r} must be a name or a mapping")
    unknown = set(value) - ENTRY_KEYS
    if unknown:
        raise CatalogError(f"{path}: item {item_id!r} has unknown keys {sorted(unknown)}")
    spoken = value.get("spoken", item_id.replace("_", " "))
    if not isinstance(spoken, str) or not spoken.strip():
        raise CatalogError(f"{path}: item {item_id!r} needs a non-empty 'spoken'")
    prompts = value.get("prompts") or []
    aliases = value.get("aliases") or []
    for label, seq in (("prompts", prompts), ("aliases", aliases)):
        if not isinstance(seq, list) or not all(isinstance(s, str) and s.strip() for s in seq):
            raise CatalogError(f"{path}: item {item_id!r} {label} must be a list of text")
    min_score = value.get("min_score")
    if min_score is not None:
        try:
            min_score = float(min_score)
        except (TypeError, ValueError):
            raise CatalogError(f"{path}: item {item_id!r} min_score must be a number") from None
        if not 0 < min_score <= 1:
            raise CatalogError(f"{path}: item {item_id!r} min_score must be in (0, 1]")
    return CatalogItem(
        id=item_id,
        spoken=spoken.strip(),
        prompts=tuple(s.strip() for s in prompts),
        aliases=tuple(s.strip() for s in aliases),
        non_item=bool(value.get("non_item", False)),
        preset=preset,
        min_score=min_score,
    )


def read_catalog_file(path: Path, preset: bool) -> dict[str, CatalogItem]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError as e:
        raise CatalogError(f"catalog file not found: {path}") from e
    except yaml.YAMLError as e:
        raise CatalogError(f"invalid YAML in {path}: {e}") from e
    if not isinstance(data, dict):
        raise CatalogError(f"{path}: expected a mapping at the top level")

    block = data.get("items")
    if block is None:
        block = data.get("classes")
    if not isinstance(block, dict) or not block:
        raise CatalogError(f"{path}: needs a non-empty 'items:' (or legacy 'classes:') mapping")

    out: dict[str, CatalogItem] = {}
    for raw_id, value in block.items():
        item_id = str(raw_id).strip()
        if not item_id:
            raise CatalogError(f"{path}: empty item id")
        out[item_id] = _parse_entry(item_id, value, path, preset)
    return out


def load_catalog(path: Path, user_path: Path | None = None) -> Catalog:
    preset = read_catalog_file(Path(path), preset=True)
    user: dict[str, CatalogItem] = {}
    if user_path is not None and Path(user_path).exists():
        user = read_catalog_file(Path(user_path), preset=False)
    return Catalog(preset=preset, user=user, user_path=Path(user_path) if user_path else None)
