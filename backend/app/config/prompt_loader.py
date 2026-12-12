"""Hot-reloading system prompt file loader & preset manager.

Reads the user's dedicated prompt file (default: ./prompts/system_prompt.txt) on every turn
using file mtime caching, so editing the prompt file on disk or via the Settings UI takes
effect immediately without restarting the server.
"""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config.settings import GEMMA_TAMIL_SYSTEM_PROMPT, Settings, get_settings

logger = logging.getLogger(__name__)

_SAFE_PRESET_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class PromptManager:
    """Manages reading, hot-reloading, saving, and switching dedicated LLM prompt files."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self._cached_mtime: float = -1.0
        self._cached_text: str = ""

    @property
    def prompt_path(self) -> Path:
        return self.settings.resolved_system_prompt_file

    @property
    def examples_dir(self) -> Path:
        return self.prompt_path.parent / "examples"

    def ensure_prompt_file_exists(self) -> Path:
        path = self.prompt_path
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(GEMMA_TAMIL_SYSTEM_PROMPT + "\n", encoding="utf-8")
            logger.info("Created default system prompt file at %s", path)
        return path

    def get_system_prompt(self) -> str:
        """Return the active system prompt, hot-reloading automatically whenever the file changes."""
        with self._lock:
            path = self.ensure_prompt_file_exists()
            try:
                stat = path.stat()
                if stat.st_mtime != self._cached_mtime or not self._cached_text:
                    raw = path.read_text(encoding="utf-8").strip()
                    self._cached_text = raw if raw else GEMMA_TAMIL_SYSTEM_PROMPT
                    self._cached_mtime = stat.st_mtime
                    logger.info(
                        "Loaded system prompt from %s (%d chars)",
                        path,
                        len(self._cached_text),
                    )
            except Exception as exc:
                logger.warning("Failed reading system prompt file %s: %s", path, exc)
                if not self._cached_text:
                    self._cached_text = GEMMA_TAMIL_SYSTEM_PROMPT
            return self._cached_text

    def save_system_prompt(self, content: str) -> Dict[str, Any]:
        cleaned = (content or "").strip()
        if not cleaned:
            raise ValueError("System prompt cannot be empty.")
        if len(cleaned) > 32000:
            raise ValueError("System prompt exceeds maximum length of 32,000 characters.")

        with self._lock:
            path = self.prompt_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(cleaned + "\n", encoding="utf-8")
            self._cached_text = cleaned
            self._cached_mtime = path.stat().st_mtime
            logger.info("Saved updated system prompt to %s (%d chars)", path, len(cleaned))
        return self.get_prompt_info()

    def list_presets(self) -> List[Dict[str, str]]:
        ex_dir = self.examples_dir
        if not ex_dir.is_dir():
            return []
        presets: List[Dict[str, str]] = []
        for f in sorted(ex_dir.glob("*.txt")):
            name = f.stem
            label = name.replace("_", " ").replace("-", " ").title()
            presets.append(
                {
                    "id": name,
                    "label": label,
                    "filename": f.name,
                }
            )
        return presets

    def apply_preset(self, preset_id: str) -> Dict[str, Any]:
        if not _SAFE_PRESET_RE.match(preset_id):
            raise ValueError(f"Invalid preset name: {preset_id!r}")
        preset_file = (self.examples_dir / f"{preset_id}.txt").resolve()
        if not preset_file.is_file() or preset_file.parent != self.examples_dir.resolve():
            raise FileNotFoundError(f"Prompt preset '{preset_id}' not found.")
        content = preset_file.read_text(encoding="utf-8")
        return self.save_system_prompt(content)

    def get_prompt_info(self) -> Dict[str, Any]:
        content = self.get_system_prompt()
        path = self.prompt_path
        mtime = path.stat().st_mtime if path.is_file() else 0.0
        return {
            "content": content,
            "file_path": str(path),
            "updated_at": mtime,
            "char_count": len(content),
            "presets": self.list_presets(),
        }


_prompt_manager_instance: Optional[PromptManager] = None


def get_prompt_manager() -> PromptManager:
    global _prompt_manager_instance
    if _prompt_manager_instance is None:
        _prompt_manager_instance = PromptManager()
    return _prompt_manager_instance
