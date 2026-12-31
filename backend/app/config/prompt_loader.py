"""Hot-reloading dynamic multi-persona system prompt loader.

Reads ONE unified general prompt file (default: ./prompts/system_prompt.txt) and dynamically
adapts it for the active `PERSONA` configured in `.env` (e.g. `PERSONA=RECEPTIONIST`,
`PERSONA=GENERAL_ASSISTANT`, `PERSONA=TAMIL_TUTOR`) by composing the shared `[COMMON]` Tamil
voice standard together with the matching `[PERSONA: <NAME>]` block.

Both `.env` and `system_prompt.txt` are hot-reloaded automatically via mtime caching so edits
take effect immediately without restarting the server.
"""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config.persona_tools import get_persona_tools_registry
from app.config.settings import GEMMA_TAMIL_SYSTEM_PROMPT, Settings, get_settings, reload_env_settings

logger = logging.getLogger(__name__)

_SAFE_PRESET_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_COMMON_HEADER_RE = re.compile(r"^\s*\[COMMON\]\s*$", re.IGNORECASE)
_PERSONA_HEADER_RE = re.compile(r"^\s*\[PERSONA\s*:\s*([A-Za-z0-9_\-\s]+?)\s*\]\s*$", re.IGNORECASE)


def parse_persona_sections(raw_text: str) -> Tuple[str, Dict[str, str]]:
    """Split a unified `system_prompt.txt` into `(common_section, {PERSONA_NAME: body})`.

    If the file has no `[PERSONA: ...]` headers (e.g. a plain single-persona custom prompt),
    returns `(raw_text.strip(), {})` so plain prompts continue working verbatim.
    """
    if not raw_text or not raw_text.strip():
        return "", {}

    common_lines: List[str] = []
    persona_blocks: Dict[str, List[str]] = {}
    current_section: str = "COMMON"
    saw_persona_header = False

    for line in raw_text.splitlines():
        if _COMMON_HEADER_RE.match(line):
            current_section = "COMMON"
            continue
        m_persona = _PERSONA_HEADER_RE.match(line)
        if m_persona:
            saw_persona_header = True
            pname = re.sub(r"[\s\-]+", "_", m_persona.group(1).strip()).upper()
            current_section = pname
            persona_blocks.setdefault(pname, [])
            continue

        if current_section == "COMMON":
            common_lines.append(line)
        else:
            persona_blocks[current_section].append(line)

    if not saw_persona_header:
        return raw_text.strip(), {}

    common_text = "\n".join(common_lines).strip()
    personas = {k: "\n".join(v).strip() for k, v in persona_blocks.items() if "\n".join(v).strip()}
    return common_text, personas


def resolve_persona_prompt_text(
    raw_text: str,
    *,
    persona: Optional[str] = None,
    ai_title: Optional[str] = None,
) -> str:
    """Compose the active persona's system prompt from a unified `system_prompt.txt`."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return GEMMA_TAMIL_SYSTEM_PROMPT

    common_text, personas = parse_persona_sections(cleaned)
    if not personas:
        resolved = cleaned
    else:
        registry = get_persona_tools_registry()
        active = registry.get_active_persona(persona)
        # Match exact persona name or normalized alias
        body = personas.get(active)
        if body is None:
            for k, v in personas.items():
                if registry.normalize_persona_name(k) == active:
                    body = v
                    break

        if body is None:
            # Custom persona defined in .env without a dedicated section yet: adapt dynamically onto [COMMON]
            fallback_body = (
                personas.get("GENERAL_ASSISTANT")
                or f"ROLE: Friendly Tamil/Tanglish voice assistant acting as {active.replace('_', ' ').title()}."
            )
            body = f"ACTIVE PERSONA: {active}\n{fallback_body}"

        resolved = f"{common_text}\n\n{body}".strip() if common_text else body.strip()

    if "{ai_title}" in resolved:
        title = (ai_title or "").strip()
        if not title:
            try:
                title = (reload_env_settings().ai_title or "").strip()
            except Exception:
                title = (get_settings().ai_title or "").strip()
        resolved = resolved.replace("{ai_title}", title or "Assistant")
    if "{ai_name}" in resolved:
        try:
            live_s = reload_env_settings()
            spoken_name = (live_s.ai_name or live_s.ai_title or "").strip()
        except Exception:
            s = get_settings()
            spoken_name = (s.ai_name or s.ai_title or "").strip()
        resolved = resolved.replace("{ai_name}", spoken_name or "Assistant")
    return resolved


class PromptManager:
    """Manages reading, hot-reloading, saving, and adapting the unified multi-persona prompt file."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._explicit_settings = settings is not None
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self._cached_mtime: float = -1.0
        self._cached_raw: str = ""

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

    def get_raw_system_prompt(self) -> str:
        """Return the full raw `system_prompt.txt` file, hot-reloading whenever mtime changes."""
        with self._lock:
            path = self.ensure_prompt_file_exists()
            try:
                stat = path.stat()
                if stat.st_mtime != self._cached_mtime or not self._cached_raw:
                    raw = path.read_text(encoding="utf-8").strip()
                    self._cached_raw = raw if raw else GEMMA_TAMIL_SYSTEM_PROMPT
                    self._cached_mtime = stat.st_mtime
                    logger.info(
                        "Loaded unified system prompt from %s (%d chars)",
                        path,
                        len(self._cached_raw),
                    )
            except Exception as exc:
                logger.warning("Failed reading system prompt file %s: %s", path, exc)
                if not self._cached_raw:
                    self._cached_raw = GEMMA_TAMIL_SYSTEM_PROMPT
            return self._cached_raw

    def get_active_persona(self, persona: Optional[str] = None) -> str:
        registry = get_persona_tools_registry()
        if persona is not None and persona.strip():
            return registry.get_active_persona(persona)
        if self._explicit_settings and "persona" in self.settings.model_fields_set:
            return registry.normalize_persona_name(self.settings.persona)
        return registry.get_active_persona()

    def get_system_prompt(self, persona: Optional[str] = None) -> str:
        """Return the persona-adapted system prompt composed from the single `system_prompt.txt`."""
        raw = self.get_raw_system_prompt()
        active = self.get_active_persona(persona)
        explicit_title = (
            self.settings.ai_title
            if self._explicit_settings and "ai_title" in self.settings.model_fields_set
            else None
        )
        return resolve_persona_prompt_text(raw, persona=active, ai_title=explicit_title)

    def list_personas(self) -> List[str]:
        raw = self.get_raw_system_prompt()
        _, personas = parse_persona_sections(raw)
        if personas:
            return list(personas.keys())
        return [p["id"] for p in get_persona_tools_registry().list_personas()]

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
            self._cached_raw = cleaned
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

    def get_prompt_info(self, persona: Optional[str] = None) -> Dict[str, Any]:
        raw = self.get_raw_system_prompt()
        active_persona = self.get_active_persona(persona)
        content = resolve_persona_prompt_text(raw, persona=active_persona)
        path = self.prompt_path
        mtime = path.stat().st_mtime if path.is_file() else 0.0
        registry = get_persona_tools_registry()
        return {
            "content": content,
            "raw_content": raw,
            "active_persona": active_persona,
            "available_personas": self.list_personas(),
            "permitted_tools": registry.get_permitted_tool_names(active_persona),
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
