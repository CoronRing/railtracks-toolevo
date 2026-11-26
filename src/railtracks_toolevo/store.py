"""Versioned tool texts on disk: what the agent reads for each evolvable tool, and every earlier version.

Only text is stored. A tool's name, parameter names, types and required set come from code and never change here.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict


class ToolText(TypedDict):
    """The parts of a tool the agent reads and the healer may rewrite."""

    description: str
    params: dict[str, str]


class Version(ToolText):
    """One stored version of a tool's text."""

    version: int
    lesson: str
    created: str


class SpecStore:
    """Tool texts in a JSON file, one list of versions per tool; the last version is the live one.

    Version 0 is the text written in code. When that text changes, the tool's history starts over, since the
    evolved versions were built on the old one.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._tools: dict[str, list[Version]] = (
            json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        )

    def seed(self, tool: str, text: ToolText) -> bool:
        """Record the code's text as version 0 unless it is already there; True when the history started over."""
        with self._lock:
            versions = self._tools.get(tool)
            if versions and _text(versions[0]) == text:
                return False
            self._tools[tool] = [_version(0, text, "written in code")]
            self._save()
            return versions is not None

    def current(self, tool: str) -> ToolText | None:
        """The live text of a tool, or None for a tool never seen."""
        with self._lock:
            versions = self._tools.get(tool)
            return _text(versions[-1]) if versions else None

    def versions(self, tool: str) -> list[Version]:
        """Every version of a tool, oldest first."""
        with self._lock:
            return list(self._tools.get(tool, []))

    def commit(self, tool: str, text: ToolText, lesson: str) -> Version:
        """Make `text` the live version of a seeded tool."""
        with self._lock:
            versions = self._tools[tool]
            version = _version(versions[-1]["version"] + 1, text, lesson)
            versions.append(version)
            self._save()
            return version

    def revert(self, tool: str, version: int) -> Version:
        """Make an earlier version live again, as a new version, so the history keeps the change."""
        old = next(v for v in self.versions(tool) if v["version"] == version)
        return self.commit(tool, _text(old), f"reverted to v{version}")

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._tools, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)


def _text(version: Version) -> ToolText:
    return {"description": version["description"], "params": dict(version["params"])}


def _version(number: int, text: ToolText, lesson: str) -> Version:
    return {
        "version": number,
        "description": text["description"],
        "params": dict(text["params"]),
        "lesson": lesson,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
