from __future__ import annotations

import difflib
import json
import logging
import re
import secrets
import shutil
import tempfile
import threading
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import yaml

from slr.common.types import FOUND

log = logging.getLogger(__name__)

UNK = "[unk]"

ADD_WORDS = {"add", "put", "buy", "get", "need", "want", "grab", "pick", "include"}
REMOVE_WORDS = {"remove", "delete", "drop", "take", "erase", "cross", "rid", "minus"}
NEGATIONS = {"dont", "not", "without"}
CLEAR_WORDS = {"clear", "empty", "wipe"}
ALL_WORDS = {"everything", "all"}
READ_WORDS = {"what", "whats", "read", "repeat", "tell", "items"}
CATALOG_WORDS = {"can", "available", "options", "sell"}
UNDO_WORDS = {"undo", "oops", "back"}
YES_WORDS = {"yes", "yeah", "yep", "sure", "okay", "ok", "confirm", "correct"}
NO_WORDS = {"no", "nope", "cancel", "stop", "never", "keep"}
HELP_WORDS = {"help", "how", "commands"}
FILLER = {"please", "a", "an", "some", "the", "to", "my", "of", "you", "i", "me", "would",
          "like", "on", "onto", "off", "from", "for", "and", "also", "too", "with", "another",
          "more", "is", "are", "it", "that", "this",
          "in", "do", "does", "have", "there", "out", "now", "mind", "thanks", "thank", "up",
          "go", "again", "start", "over", "hey", "um", "uh", "be", "will", "just", "list"}

NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
           "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15,
           "twenty": 20}
MAX_QUANTITY = 20
UNIT_WORDS = {"bottle", "bottles", "bag", "bags", "box", "boxes", "can", "cans", "jar", "jars",
              "pack", "packs", "packet", "packets", "carton", "cartons", "of", "more", "extra"}
HOMOPHONES = {"to", "too", "for"}

COMMAND_WORDS = (ADD_WORDS | REMOVE_WORDS | NEGATIONS | CLEAR_WORDS | ALL_WORDS | READ_WORDS
                 | CATALOG_WORDS | UNDO_WORDS | YES_WORDS | NO_WORDS | HELP_WORDS)

HELP_TEXT = ("Say add, then an item, like: add chips, or add 3 water. Something new works "
             "too: I will ask before adding it. You can also say remove milk, what's on my "
             "list, what can I add, undo, or clear the list.")

PENDING_CLEAR_S = 20.0
HISTORY_LEN = 20
SESSION_IDLE_S = 60.0


def words_of(text: str) -> list[str]:
    text = text.lower().replace("'", "").replace("’", "").replace("-", " ")
    return re.findall(r"\[unk\]|[a-z0-9]+", text)


def build_phrases(known: dict[str, str], aliases: dict[str, list[str]]) -> dict[tuple[str, ...], str]:
    phrases: dict[tuple[str, ...], str] = {}
    for cls, spoken in known.items():
        for name in [cls.replace("_", " "), spoken, *aliases.get(cls, [])]:
            words = tuple(words_of(name))
            if not words:
                continue
            if words in phrases and phrases[words] != cls:
                log.warning("voice alias %r is used for both %s and %s; keeping %s",
                            name, phrases[words], cls, phrases[words])
                continue
            phrases[words] = cls
    return phrases


def load_aliases(path: Path, known: dict[str, str]) -> dict[str, list[str]]:
    if not path.exists():
        log.warning("voice aliases file %s not found; only the item names will work", path)
        return {}
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    out: dict[str, list[str]] = {}
    for cls, names in (data.get("aliases") or {}).items():
        if cls not in known:
            log.warning("voice alias for unknown item %r in %s is ignored", cls, path)
            continue
        out[str(cls)] = [str(n) for n in (names or [])]
    return out


@dataclass
class Command:
    action: str
    items: list[str] = field(default_factory=list)
    counts: list[int] = field(default_factory=list)
    leftover: list[str] = field(default_factory=list)
    unheard: bool = False
    settled: int = 0
    new_names: list[tuple[str, int]] = field(default_factory=list)


def number_of(word: str) -> int | None:
    if word.isdigit():
        return int(word)
    return NUMBERS.get(word)


def parse(text: str, phrases: dict[tuple[str, ...], str]) -> Command:
    tokens = words_of(text)
    longest = max((len(p) for p in phrases), default=1)
    items: list[str] = []
    counts: list[int] = []
    rest: list[str] = []
    settled = 0
    quantity: int | None = None
    new_names: list[tuple[str, int]] = []
    run: list[str] = []
    run_qty: int | None = None

    def clamp(q: int | None) -> int:
        return max(1, min(q or 1, MAX_QUANTITY))

    def close_run() -> None:
        nonlocal run, run_qty
        if run:
            new_names.append((" ".join(run), clamp(run_qty)))
        run, run_qty = [], None

    i = 0
    while i < len(tokens):
        for n in range(min(longest, len(tokens) - i), 0, -1):
            cls = phrases.get(tuple(tokens[i:i + n]))
            if cls:
                if run:
                    run.extend(tokens[i:i + n])
                    close_run()
                else:
                    items.append(cls)
                    counts.append(clamp(quantity))
                quantity = None
                i += n
                if i < len(tokens):
                    settled = len(items)
                break
        else:
            word = tokens[i]
            i += 1
            if number_of(word) is not None:
                close_run()
                quantity = number_of(word)
            elif quantity is not None and word in UNIT_WORDS:
                pass
            elif word not in COMMAND_WORDS and word not in FILLER and word != UNK:
                if not run:
                    run_qty, quantity = quantity, None
                run.append(word)
                rest.append(word)
            else:
                close_run()
                quantity = None
                rest.append(word)
    close_run()

    words = set(rest)
    leftover = [w for w in rest if w not in COMMAND_WORDS and w not in FILLER and w != UNK]
    cmd = Command("unknown", items, counts, leftover, UNK in words, settled, new_names)

    if words & UNDO_WORDS and not items:
        cmd.action = "undo"
    elif not items and words & YES_WORDS:
        cmd.action = "yes"
    elif not items and words & NO_WORDS:
        cmd.action = "no"
    elif not items and (words & CLEAR_WORDS or (words & REMOVE_WORDS and words & ALL_WORDS)):
        cmd.action = "clear"
    elif not items and words & READ_WORDS and words & CATALOG_WORDS:
        cmd.action = "catalog"
    elif not items and words & READ_WORDS:
        cmd.action = "read"
    elif not items and words & HELP_WORDS:
        cmd.action = "help"
    elif words & (REMOVE_WORDS | NEGATIONS) or (items and words & CLEAR_WORDS):
        cmd.action = "remove"
    elif words & ADD_WORDS or items:
        cmd.action = "add"
    return cmd


def join_words(names: list[str]) -> str:
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + ", and " + names[-1]


def amount(n: int, name: str) -> str:
    return name if n == 1 else f"{n} {name}"


def count_phrase(n: int) -> str:
    if n == 0:
        return "Your list is empty."
    return f"{n} item{'s' if n != 1 else ''} on your list."


class VoiceUnavailable(RuntimeError):
    pass


class VoiceAssistant:
    def __init__(self, items, aliases: dict[str, list[str]],
                 list_op: Callable[[str, str], str], page_data: Callable[[], tuple]):
        self.items = items
        self.extra_aliases = aliases
        self.known: dict[str, str] = {}
        self.phrases: dict[tuple[str, ...], str] = {}
        self._names_key = None
        self.list_op = list_op
        self.page_data = page_data
        self.recognizer: SpeechRecognizer | None = None
        self.checker: SentenceChecker | None = None
        self.status = "Voice commands are not set up. Run: slr voice download-model."
        self.history: list[tuple[str, list[str]]] = []
        self.pending: tuple[str, float, object] | None = None
        self.sessions: dict[str, VoiceSession] = {}
        self._lock = threading.Lock()

        self.refresh_names()

    def refresh_names(self) -> None:
        if isinstance(self.items, dict):
            known, aliases = dict(self.items), {}
        else:
            known = self.items.item_map()
            aliases = {it.id: list(it.aliases) for it in self.items.items if it.aliases}
        for cls, names in self.extra_aliases.items():
            aliases[cls] = aliases.get(cls, []) + list(names)
        key = (tuple(sorted(known.items())), tuple(sorted((k, tuple(v)) for k, v in aliases.items())))
        if key == self._names_key:
            return
        self._names_key = key
        self.known = known
        self.phrases = build_phrases(known, aliases)
        if self.recognizer is not None:
            self.recognizer.set_vocabulary(self.vocabulary())

    def vocabulary(self) -> set[str]:
        words = set(COMMAND_WORDS | FILLER | UNIT_WORDS) | set(NUMBERS)
        for phrase in self.phrases:
            words.update(phrase)
        return words - HOMOPHONES

    def load_recognizer(self, model_dir: Path) -> None:
        if not model_dir.exists():
            self.status = ("Voice commands are not set up: the speech model is missing. "
                           "Run: slr voice download-model.")
            log.warning("voice: no speech model at %s (run `slr voice download-model`)", model_dir)
            return
        self.status = "Speech recognition is still starting. Try again in a moment."
        try:
            self.recognizer = SpeechRecognizer(model_dir, self.vocabulary())
        except Exception as e:
            self.status = "Voice commands are not working on this laptop. Please type a command."
            log.warning("voice: could not load the speech model: %s", e)
            return
        log.info("voice commands ready (%d words)", len(self.recognizer.words))

    def load_checker(self, cfg) -> None:
        try:
            self.checker = SentenceChecker.load(cfg)
        except Exception as e:
            log.warning("voice: new items by voice are off (Whisper did not load: %s). "
                        "Run `slr voice download-model` to enable them.", e)
            return
        log.info("voice: Whisper %s on %s ready for new item names",
                 self.checker.model_name, self.checker.device)

    def transcribe(self, pcm: bytes, rate: int = 16000) -> str:
        if self.recognizer is None:
            raise VoiceUnavailable(self.status)
        return self.recognizer.transcribe(pcm, rate)

    def _name(self, cls: str) -> str:
        return self.known.get(cls, cls.replace("_", " "))

    def _count(self) -> int:
        return len(self.page_data()[0])

    def _remember(self, action: str, ids: list[str]) -> None:
        self.history.append((action, ids))
        del self.history[:-HISTORY_LEN]

    def _suggest(self, leftover: list[str]) -> str:
        if not leftover:
            return ""
        spoken = {" ".join(p): cls for p, cls in self.phrases.items()}
        guess = difflib.get_close_matches(" ".join(leftover), list(spoken), n=1, cutoff=0.6)
        return f" Did you mean {self._name(spoken[guess[0]])}?" if guess else ""

    def can_create(self) -> bool:
        return not isinstance(self.items, dict)

    def offer_new(self, names: list[tuple[str, int]]) -> str:
        spoken = {" ".join(p): cls for p, cls in self.phrases.items()}
        offer, notes = [], []
        for name, n in names:
            close = difflib.get_close_matches(name, list(spoken), n=1, cutoff=0.85)
            if close or not self.can_create():
                notes.append(f"I don't know {name}.{self._suggest(name.split())}")
            else:
                offer.append((name, n))
        if offer:
            self.pending = ("new", time.monotonic(), offer)
            listed = join_words([name for name, _ in offer]).replace(" and ", " or ")
            one = len(offer) == 1
            what = (("it" if offer[0][1] == 1 else str(offer[0][1])) if one else "them")
            notes.append(f"I don't have {listed} yet. Add {what} as a new "
                         f"item{'' if one else 's'}? Say yes or no.")
        return " ".join(notes)

    def _add_new(self, names: list[tuple[str, int]]) -> tuple[bool, str]:
        added, problems = [], []
        for name, n in names:
            ids: list[str] = []
            for _ in range(n):
                try:
                    self.list_op("add", name)
                except Exception as e:
                    problems.append(str(e))
                    break
                ids.append(self.page_data()[0][-1].name)
            if ids:
                self._remember("add", ids)
                added.append(amount(len(ids), name))
        self.refresh_names()
        parts = [f"Added {join_words(added)} as a new item{'s' if len(added) > 1 else ''}."] if added else []
        parts += problems
        parts.append(count_phrase(self._count()))
        return bool(added), " ".join(parts)

    def _not_understood(self, cmd: Command, verb: str) -> str:
        if cmd.leftover:
            return (f"I don't know {' '.join(cmd.leftover)}.{self._suggest(cmd.leftover)} "
                    "Say: what can I add, to hear every item.")
        if cmd.unheard:
            return ("I didn't recognise that item. Say: what can I add, to hear every item.")
        return f"{verb.capitalize()} what? Say {verb}, then the item, like: {verb} chips."

    def handle(self, text: str) -> tuple[bool, str]:
        with self._lock:
            self.refresh_names()
            return self._handle(text)

    def _handle(self, text: str) -> tuple[bool, str]:
        if not words_of(text) or set(words_of(text)) == {UNK}:
            return False, "I didn't catch that. Please try again, or say help."
        cmd = parse(text, self.phrases)
        pending = self.pending
        if pending and time.monotonic() - pending[1] >= PENDING_CLEAR_S:
            pending = None
        self.pending = None

        if cmd.action == "yes":
            if pending and pending[0] == "clear":
                return self._clear()
            if pending and pending[0] == "new":
                return self._add_new(pending[2])
            return False, "Yes to what? Say help to hear what you can say."
        if cmd.action == "no":
            if pending and pending[0] == "new":
                return True, "Okay, I didn't add it."
            return True, "Okay, I kept your list." if pending else "Okay."
        if cmd.action == "clear":
            if not self._count():
                return True, "Your list is already empty."
            self.pending = ("clear", time.monotonic(), None)
            return True, f"Remove all {self._count()} items from your list? Say yes or no."
        if cmd.action == "add":
            return self._add(cmd)
        if cmd.action == "remove":
            return self._remove(cmd)
        if cmd.action == "read":
            return True, self._read()
        if cmd.action == "catalog":
            names = sorted(self._name(c) for c in self.known)
            return True, f"You can add: {join_words(names)}."
        if cmd.action == "undo":
            return self._undo()
        if cmd.action == "help":
            return True, HELP_TEXT
        if cmd.leftover:
            return False, f"Sorry, I didn't understand {text!r}.{self._suggest(cmd.leftover)} Say help."
        return False, "Sorry, I didn't understand. Say help to hear what you can say."

    def _add_one(self, cls: str, n: int = 1) -> str | None:
        done: list[str] = []
        error = None
        for _ in range(n):
            try:
                self.list_op("add", cls)
            except Exception as e:
                error = str(e)
                break
            done.append(cls)
        if done:
            self._remember("add", done)
        return error

    def _remove_one(self, cls: str, n: int = 1) -> int:
        done: list[str] = []
        for _ in range(n):
            if cls not in [it.name for it in self.page_data()[0]]:
                break
            try:
                self.list_op("remove", cls)
            except Exception:
                break
            done.append(cls)
        if done:
            self._remember("remove", done)
        return len(done)

    def _take_back(self, cls: str, n: int) -> None:
        for _ in range(n):
            try:
                self.list_op("remove", cls)
            except Exception:
                break
        for i in range(len(self.history) - 1, -1, -1):
            if self.history[i] == ("add", [cls] * n):
                del self.history[i]
                break

    def _not_on_list(self, missing: list[str]) -> str:
        names = join_words([self._name(c) for c in missing])
        return (f"{names[:1].upper() + names[1:]} {'is' if len(missing) == 1 else 'are'} "
                "not on your list.")

    def _grouped(self, ids: list[str]) -> list[str]:
        counts: dict[str, int] = {}
        for cls in ids:
            counts[cls] = counts.get(cls, 0) + 1
        return [amount(n, self._name(cls)) for cls, n in counts.items()]

    def _add(self, cmd: Command) -> tuple[bool, str]:
        if not cmd.items and cmd.new_names:
            message = self.offer_new(cmd.new_names)
            return self.pending is not None, message
        if not cmd.items:
            return False, self._not_understood(cmd, "add")
        added, problems = [], []
        for cls, n in zip(cmd.items, cmd.counts):
            error = self._add_one(cls, n)
            if error:
                problems.append(error)
            else:
                added.append(amount(n, self._name(cls)))
        parts = []
        if added:
            parts.append(f"Added {join_words(added)}.")
        parts += problems
        parts.append(count_phrase(self._count()))
        if cmd.new_names:
            parts.append(self.offer_new(cmd.new_names))
        return bool(added), " ".join(parts)

    def _remove(self, cmd: Command) -> tuple[bool, str]:
        if not cmd.items:
            return False, self._not_understood(cmd, "remove")
        removed, missing = [], []
        for cls, n in zip(cmd.items, cmd.counts):
            got = self._remove_one(cls, n)
            if got:
                removed.append(amount(got, self._name(cls)))
            else:
                missing.append(cls)
        parts = []
        if removed:
            parts.append(f"Removed {join_words(removed)}.")
        if missing:
            parts.append(self._not_on_list(missing))
        parts.append(count_phrase(self._count()))
        return bool(removed), " ".join(parts)

    def _clear(self) -> tuple[bool, str]:
        names = [it.name for it in self.page_data()[0]]
        self.list_op("clear", "")
        self._remember("clear", names)
        return True, "Removed every item. Say undo to put them back."

    def _read(self) -> str:
        items = self.page_data()[0]
        if not items:
            return "Your list is empty. Say add, then an item."
        names = self._grouped([it.name for it in items])
        found = self._grouped([it.name for it in items if it.status == FOUND])
        text = f"You have {len(items)} item{'s' if len(items) != 1 else ''}: {join_words(names)}."
        if found:
            text += f" Found so far: {join_words(found)}."
        return text

    def _undo(self) -> tuple[bool, str]:
        if not self.history:
            return False, "There is nothing to undo."
        action, ids = self.history.pop()
        names = join_words(self._grouped(ids))
        if action == "add":
            for cls in ids:
                try:
                    self.list_op("remove", cls)
                except Exception:
                    pass
            return True, f"Took {names} off your list. {count_phrase(self._count())}"
        for cls in ids:
            self.list_op("add", cls)
        if action == "clear":
            return True, f"Put back all {len(ids)} items. {count_phrase(self._count())}"
        return True, f"Put {names} back on your list. {count_phrase(self._count())}"

    def open_session(self, rate: int = 16000) -> str:
        if self.recognizer is None:
            raise VoiceUnavailable(self.status)
        with self._lock:
            self.refresh_names()
            now = time.monotonic()
            for sid in [s for s, v in self.sessions.items() if now - v.last_used > SESSION_IDLE_S]:
                del self.sessions[sid]
            sid = secrets.token_hex(8)
            self.sessions[sid] = VoiceSession(self, rate)
            return sid

    def session(self, sid: str) -> VoiceSession:
        with self._lock:
            s = self.sessions.get(sid)
        if s is None:
            raise VoiceUnavailable("Listening has stopped. Press the button to start again.")
        return s

    def close_session(self, sid: str) -> tuple[list[dict], str]:
        s = self.session(sid)
        with self._lock:
            self.sessions.pop(sid, None)
        return s.finish()


class VoiceSession:
    MAX_SENTENCE_BYTES = 16000 * 2 * 30

    def __init__(self, assistant: VoiceAssistant, rate: int):
        self.a = assistant
        self.rate = rate
        self.rec = assistant.recognizer.stream(rate)
        self.grammar = getattr(assistant.recognizer, "grammar", None)
        self.audio = bytearray()
        self.done = 0
        self.commits: list[tuple[str, int]] = []
        self.heard_any = False
        self.added: list[str] = []
        self.removed: list[str] = []
        self.other: list[str] = []
        self.last_used = time.monotonic()
        self._lock = threading.Lock()

    def feed(self, pcm: bytes) -> list[dict]:
        with self._lock:
            self.last_used = time.monotonic()
            if len(self.audio) < self.MAX_SENTENCE_BYTES * self.rate // 16000:
                self.audio += pcm
            if self.rec.AcceptWaveform(pcm):
                return self._sentence(json.loads(self.rec.Result()).get("text", ""), final=True)
            return self._sentence(json.loads(self.rec.PartialResult()).get("partial", ""), final=False)

    def finish(self) -> tuple[list[dict], str]:
        with self._lock:
            events = self._sentence(json.loads(self.rec.FinalResult()).get("text", ""), final=True)
            if not self.heard_any:
                return events, "I didn't hear a command. Press the button and try again, or say help."
            with self.a._lock:
                return events, self.a._read()

    def _second_opinion(self, cmd: Command) -> Command | None:
        checker = self.a.checker
        if checker is None or not (cmd.action in ("add", "remove") or cmd.unheard):
            return None
        try:
            text = checker.transcribe(bytes(self.audio), self.rate)
        except Exception as e:
            log.warning("voice: Whisper failed on a sentence: %s", e)
            return None
        log.info("voice: Whisper heard %r (word list: %s)", text, cmd.action)
        return parse(fix_dictation(text), self.a.phrases) if text else None

    def _sentence(self, text: str, final: bool) -> list[dict]:
        a = self.a
        cmd = parse(text, a.phrases)
        check = self._second_opinion(cmd) if final else None
        with a._lock:
            cmd = parse(text, a.phrases)
            events: list[dict] = []
            if check is not None and check.action in ("add", "remove") and (
                    check.new_names or cmd.unheard):
                events += self._use_second_opinion(cmd, check)
            elif cmd.action in ("add", "remove"):
                ready = len(cmd.items) if final else cmd.settled
                if cmd.unheard and a.checker is not None and not final:
                    ready = self.done
                for cls, n in zip(cmd.items[self.done:ready], cmd.counts[self.done:ready]):
                    event = self._item(cmd.action, cls, n)
                    events.append(event)
                    if cmd.action == "add" and event["ok"]:
                        self.commits.append((cls, n))
                self.done = max(self.done, ready)
                if final:
                    a.pending = None
                    if not cmd.items:
                        self.heard_any = True
                        self.other.append(a._not_understood(cmd, cmd.action))
            elif final and cmd.action != "unknown":
                self.heard_any = True
                self.other.append(a._handle(text)[1])
            if final:
                self.done = 0
                self.commits = []
                self.audio = bytearray()
                self._update_grammar()
                said = self._confirmation()
                if said:
                    events.append({"kind": "say", "message": said})
            return events

    def _use_second_opinion(self, cmd: Command, check: Command) -> list[dict]:
        a = self.a
        events: list[dict] = []
        pending = list(self.commits)
        for cls, n in zip(check.items, check.counts):
            same = next((c for c in pending if c[0] == cls), None)
            if same is not None and check.action == "add":
                pending.remove(same)
                continue
            events.append(self._item(check.action, cls, n))
        for cls, n in pending:
            a._take_back(cls, n)
            label = amount(n, a._name(cls))
            if label in self.added:
                self.added.remove(label)
            events.append({"kind": "item", "action": "remove", "item": cls, "count": n,
                           "ok": True, "message": f"Took back {label}."})
        a.pending = None
        self.heard_any = True
        if check.new_names and check.action == "add":
            self.other.append(a.offer_new(check.new_names))
        elif check.new_names:
            names = join_words([name for name, _ in check.new_names])
            self.other.append(f"{names[:1].upper()}{names[1:]} "
                              f"{'is' if len(check.new_names) == 1 else 'are'} not on your list.")
        elif not events:
            self.other.append(a._not_understood(cmd, check.action))
        return events

    def _update_grammar(self) -> None:
        grammar = getattr(self.a.recognizer, "grammar", None)
        if grammar and grammar != self.grammar and hasattr(self.rec, "SetGrammar"):
            self.rec.SetGrammar(grammar)
            self.grammar = grammar

    def _item(self, action: str, cls: str, n: int) -> dict:
        name = self.a._name(cls)
        self.heard_any = True
        if action == "add":
            error = self.a._add_one(cls, n)
            ok = error is None
            msg = f"Added {amount(n, name)}." if ok else error
            (self.added if ok else self.other).append(amount(n, name) if ok else msg)
        else:
            got = self.a._remove_one(cls, n)
            ok = got > 0
            msg = f"Removed {amount(got, name)}." if ok else self.a._not_on_list([cls])
            (self.removed if ok else self.other).append(amount(got, name) if ok else msg)
        log.info("voice: %s", msg)
        return {"kind": "item", "action": action, "item": cls, "count": n, "ok": ok, "message": msg}

    def _confirmation(self) -> str:
        parts = []
        if self.added:
            parts.append(f"Added {join_words(self.added)}.")
        if self.removed:
            parts.append(f"Removed {join_words(self.removed)}.")
        parts += self.other
        self.added, self.removed, self.other = [], [], []
        return " ".join(parts)


class SpeechRecognizer:
    def __init__(self, model_dir: Path, vocabulary: Iterable[str]):
        import vosk

        vosk.SetLogLevel(-1)
        self._vosk = vosk
        self.model = vosk.Model(str(model_dir))
        self._warned: set[str] = set()
        self.set_vocabulary(vocabulary)

    def set_vocabulary(self, vocabulary: Iterable[str]) -> None:
        words = sorted(set(vocabulary))
        missing = [w for w in words if self.model.vosk_model_find_word(w) < 0]
        new = [w for w in missing if w not in self._warned]
        if new:
            log.warning("voice: the speech model does not know these words, so they cannot be "
                        "heard: %s (edit config/voice_aliases.yaml or the item's name)",
                        ", ".join(new))
            self._warned.update(new)
        self.words = [w for w in words if w not in missing]
        self.grammar = json.dumps(self.words + [UNK])

    def transcribe(self, pcm: bytes, rate: int = 16000) -> str:
        rec = self.stream(rate)
        rec.AcceptWaveform(pcm)
        return json.loads(rec.FinalResult()).get("text", "")

    def stream(self, rate: int = 16000):
        return self._vosk.KaldiRecognizer(self.model, rate, self.grammar)


def fix_dictation(text: str) -> str:
    words = text.strip().split(maxsplit=1)
    if words and words[0].lower().strip(".,!?") in ("at", "ad", "adde"):
        return "add " + (words[1] if len(words) > 1 else "")
    return text


class SentenceChecker:
    def __init__(self, model, model_name: str, device: str):
        self.model = model
        self.model_name = model_name
        self.device = device
        self._lock = threading.Lock()

    @classmethod
    def load(cls, cfg) -> SentenceChecker:
        v = cfg.voice
        if v.whisper_device in ("auto", "cuda"):
            try:
                return cls._load(cfg, "cuda")
            except Exception as e:
                if v.whisper_device == "cuda":
                    raise
                log.info("voice: Whisper on the GPU failed (%s); using the CPU", e)
        return cls._load(cfg, "cpu")

    @classmethod
    def _load(cls, cfg, device: str) -> SentenceChecker:
        if device == "cuda":
            import ctranslate2
            if ctranslate2.get_cuda_device_count() == 0:
                raise RuntimeError("no CUDA device")
            import torch  # noqa: F401
        from faster_whisper import WhisperModel

        v = cfg.voice
        name = v.whisper_model_gpu if device == "cuda" else v.whisper_model_cpu
        model = WhisperModel(name, device=device,
                             compute_type="float16" if device == "cuda" else "int8",
                             download_root=str(cfg.path(v.whisper_dir)), local_files_only=True)
        checker = cls(model, name, device)
        checker.transcribe(b"\0\0" * 16000, 16000)
        return checker

    def transcribe(self, pcm: bytes, rate: int = 16000) -> str:
        import numpy as np

        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if rate != 16000 and len(audio):
            t_new = np.arange(0, len(audio) / rate, 1 / 16000)
            audio = np.interp(t_new, np.arange(len(audio)) / rate, audio).astype(np.float32)
        if len(audio) < 3200:
            return ""
        with self._lock:
            segments, _ = self.model.transcribe(audio, language="en", beam_size=1,
                                                condition_on_previous_text=False)
            return " ".join(s.text.strip() for s in segments).strip()


def build_voice(cfg, items, list_op: Callable[[str, str], str],
                page_data: Callable[[], tuple], background: bool = True) -> VoiceAssistant:
    known = items if isinstance(items, dict) else items.item_map()
    aliases = load_aliases(cfg.path(cfg.voice.aliases_file), known)
    assistant = VoiceAssistant(items, aliases, list_op, page_data)
    if not cfg.voice.enabled:
        assistant.status = "Voice commands are turned off in config/server.yaml."
        return assistant
    model_dir = cfg.path(cfg.voice.model_dir)

    def load() -> None:
        assistant.load_recognizer(model_dir)
        if cfg.voice.whisper_enabled and assistant.recognizer is not None:
            assistant.load_checker(cfg)

    if background:
        threading.Thread(target=load, name="voice-model", daemon=True).start()
    else:
        load()
    return assistant


def download_whisper(cfg) -> Path:
    from faster_whisper import WhisperModel

    root = cfg.path(cfg.voice.whisper_dir)
    for name in dict.fromkeys((cfg.voice.whisper_model_gpu, cfg.voice.whisper_model_cpu)):
        print(f"downloading Whisper {name} (once)")
        WhisperModel(name, device="cpu", compute_type="int8", download_root=str(root))
    return root


def download_model(cfg) -> Path:
    dest = cfg.path(cfg.voice.model_dir)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        archive = Path(tmp) / "model.zip"
        print(f"downloading {cfg.voice.model_url}")
        urllib.request.urlretrieve(cfg.voice.model_url, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        folders = [p for p in Path(tmp).iterdir() if p.is_dir()]
        if len(folders) != 1:
            raise RuntimeError(f"unexpected layout in {cfg.voice.model_url}")
        shutil.move(str(folders[0]), dest)
    return dest
