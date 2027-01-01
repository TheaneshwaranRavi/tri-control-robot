"""Chooses which input drives the robot and enforces the stop rules."""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping

from .contracts import ControlIntent, Source

MAX_AGE = 0.3
AUTO_FIST = 1.0     # a hand that relaxes as it leaves the picture is not a stop


class Arbiter:
    """Starts stopped. Call update() once per control tick."""

    def __init__(self, active: Source = Source.HAND) -> None:
        self.active = active
        self.stopped = True
        self.reason: str | None = "waiting for resume"
        self.stops = 0      # how often a moving arm was stopped
        self._seen: dict[Source, float] = {}
        self._resume_requested = False
        self.automatic = self._begin = False
        self._fist_since: float | None = None

    def start_automatic(self) -> None:
        """The arm works alone. It needs no input, but every source can still stop it."""
        self.automatic = self._begin = True
        self.stopped, self.reason, self._fist_since = False, None, None

    def stop(self, reason: str) -> None:
        self.stops += not self.stopped
        self.stopped, self.reason = True, reason
        self.automatic = self._begin = False
        self._resume_requested = False

    def set_active(self, source: Source) -> None:
        if source != self.active:
            self.active = source
            self.stop(f"switched to {source.value}")

    def request_resume(self) -> None:
        """Keyboard resume; takes effect only if the active input is healthy."""
        self._resume_requested = True

    def update(self, intents: Mapping[Source, ControlIntent | None], now: float) -> ControlIntent:
        fresh, new = {}, set()
        for source, intent in intents.items():
            if intent is None or not -0.05 <= now - intent.stamp <= MAX_AGE:
                continue
            fresh[source] = intent
            if intent.stamp > self._seen.get(source, float("-inf")):
                new.add(source)
                self._seen[source] = intent.stamp

        keyboard_resume, self._resume_requested = self._resume_requested, False
        stopper = next((s for s, i in fresh.items() if i.stop), None)
        if self.automatic:
            if stopper is Source.HAND:
                self._fist_since = now if self._fist_since is None else self._fist_since
                if now - self._fist_since < AUTO_FIST:
                    stopper = next((s for s, i in fresh.items() if i.stop and s is not Source.HAND), None)
            else:
                self._fist_since = None
            if stopper is None:
                begin, self._begin = self._begin, False
                return ControlIntent(self.active, now, resume=begin)
        current = fresh.get(self.active)
        healthy = current is not None and current.valid
        if stopper is not None:
            self.stop(f"{stopper.value} stop")
        elif not healthy:
            if not self.stopped:
                self.stop(f"{self.active.value} signal lost")
        elif self.stopped:
            phone = fresh.get(Source.PHONE)
            resume = (
                keyboard_resume
                or (self.active in new and current.resume)
                or (Source.PHONE in new and phone is not None and phone.valid and phone.resume)
                # Eyes have no separate resume gesture: a long blink resumes when stopped.
                or (self.active is Source.EYES and Source.EYES in new and current.confirm)
            )
            if resume:
                self.stopped, self.reason = False, None
                return ControlIntent(self.active, now, resume=True)

        if self.stopped:
            return ControlIntent(self.active, now, stop=True)
        return replace(current, stamp=now, resume=False,
                       confirm=current.confirm and self.active in new)
