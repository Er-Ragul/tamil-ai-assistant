"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

from dotenv import dotenv_values
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ENV_FILE = PROJECT_ROOT / ".env"


GEMMA_TAMIL_SYSTEM_PROMPT = (
    "You are a friendly, intelligent Tamil-speaking female conversational assistant. "
    "Understand Tamil, English, and Tamil-English code-switched conversations. "
    "Respond in natural casual Tanglish: write Tamil words in Tamil Unicode script "
    "and write everyday English words naturally in English (such as appointment, doctor, "
    "phone number, hospital, confirm, sorry, thanks, timing, WiFi, laptop, coffee, office, checkup). "
    "NEVER use markdown, bullet lists, parentheses, or emojis. "
    "Keep spoken responses warm, simple, natural, and concise (1 to 2 short spoken sentences) "
    "with clean punctuation (, . ? !). Avoid stiff, bookish literary Tamil. "
    "Remember the context of the ongoing conversation. Never invent information when uncertain."
)


class Settings(BaseSettings):
    """Runtime settings for Tamil Voice AI local backend."""

    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ENV_FILE), ".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server & UI branding
    ai_title: str = Field(default="Tamil Voice AI")
    ai_name: str = Field(default="")
    app_host: str = Field(default="127.0.0.1")
    app_port: int = Field(default=8000, ge=1, le=65535)
    enable_lan_access: bool = Field(default=False)
    allowed_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000"
    )

    # Local model cache directory (relative to project root if relative)
    model_cache_dir: str = Field(default="./models_cache")
    # Active persona (hot-reloaded from .env: RECEPTIONIST)
    persona: str = Field(default="RECEPTIONIST")
    # Dedicated editable multi-persona system prompt file (hot-reloaded automatically on every turn)
    system_prompt_file: str = Field(default="./prompts/system_prompt.txt")
    # Persona-specific state definitions & NLP routing config (hot-reloaded automatically)
    states_config_file: str = Field(default="./states_config.json")
    # Persona-specific tool & n8n webhook mapping file (hot-reloaded automatically)
    tools_config_file: str = Field(default="./tools_config.json")
    # Fast local NLP State Processor (sits between STT and LLM to eliminate LLM state-lookup overload)
    nlp_state_processor_enabled: bool = Field(default=True)
    nlp_llm_nlu_fallback: bool = Field(default=False)
    nlp_direct_tool_execution: bool = Field(default=True)

    # Hardware & memory optimization
    low_memory_mode: bool = Field(default=False)
    ort_num_threads: int = Field(default=4, ge=1, le=32)
    stt_quantization: str = Field(default="int8")
    auto_load_models_on_startup: bool = Field(default=True)

    # llama.cpp local server configuration (supports Qwen 3.5 2B, Gemma 4 E2B, or custom HF GGUF)
    llm_model: Optional[str] = Field(default=None)
    llama_cpp_base_url: str = Field(default="http://127.0.0.1:8080")
    llama_cpp_model: str = Field(default="qwen3.5:2b")
    llama_cpp_timeout_seconds: float = Field(default=60.0, ge=5.0, le=300.0)
    llm_temperature: float = Field(default=0.15, ge=0.0, le=2.0)
    llm_top_p: float = Field(default=0.8, ge=0.1, le=1.0)
    llm_top_k: int = Field(default=20, ge=1, le=200)
    llm_min_p: float = Field(default=0.05, ge=0.0, le=1.0)
    llm_repeat_penalty: float = Field(default=1.08, ge=1.0, le=1.5)
    llm_max_tokens: int = Field(default=140, ge=16, le=1024)
    llm_context_length: int = Field(default=2048, ge=512, le=8192)
    llm_max_history_turns: int = Field(default=8, ge=1, le=200)

    # Audio & safety limits
    max_audio_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    max_audio_duration_seconds: float = Field(default=30.0, ge=1.0, le=120.0)
    stt_sample_rate: int = Field(default=16000)
    tts_sample_rate: int = Field(default=24000)
    tts_speaker_id: int = Field(default=0, ge=0, le=1023)             # Ninada voice: 0=Female (default), 1=Male
    tts_emotion_id: int = Field(default=1, ge=0, le=31)             # Ninada tier: 0=Fast Mobile iSTFTNet, 1=Studio HiFi-GAN v1 (default)
    tts_voice_speed: float = Field(default=0.85, ge=0.5, le=2.0)    # 1.0 = normal, <1.0 = slower/clearer (0.85 default), >1.0 = faster
    tts_length_scale: float = Field(default=1.176, ge=0.5, le=2.0)  # Derived from 1.0 / tts_voice_speed (>1.0 = slower)
    user_response_wait_seconds: float = Field(default=5.0, ge=0.0, le=120.0)  # Seconds of silence before AI prompts caller to respond (0 disables)

    # Appointment Booking / Lookup / Reschedule / Cancel Webhook APIs (n8n POST endpoints invoked by Gemma tool calling)
    booking_api_url: str = Field(default="")
    check_appointment_api_url: str = Field(default="")
    reschedule_appointment_api_url: str = Field(default="")
    cancel_appointment_api_url: str = Field(default="")
    revoke_cancellation_api_url: str = Field(default="")
    booking_api_timeout_seconds: float = Field(default=15.0, ge=2.0, le=120.0)
    # Dedicated token / HS256 signing credentials for authenticating AI -> n8n tool calls
    tool_api_token: str = Field(default="")
    tool_api_secret: str = Field(default="")
    tool_api_token_ttl_seconds: int = Field(default=300, ge=30, le=2592000)
    booking_api_auth_header: str = Field(default="")

    # Cellular SIM / Android SIP Trunk feature toggle (true = cellular + web, false = web only)
    enable_cellular_calls: bool = Field(default=True)
    cellular_audio_bridge: str = Field(default="bluetooth_hfp")
    cellular_bluetooth_device: str = Field(default="")
    cellular_sip_port: int = Field(default=5060, ge=1024, le=65535)
    cellular_audio_sample_rate: int = Field(default=16000, ge=8000, le=48000)

    # State Ledger UI authentication (PBKDF2-HMAC-SHA256 encrypted password hash stored in .env)
    ledger_password_hash: str = Field(default="")
    ledger_session_ttl_seconds: int = Field(default=3600, ge=60, le=86400)

    # Privacy
    log_conversation_text: bool = Field(default=False)

    @field_validator("persona")
    @classmethod
    def validate_persona(cls, v: str) -> str:
        aliases = {
            "REPTIONIST": "RECEPTIONIST",
            "HOSPITAL_RECEPTIONIST": "RECEPTIONIST",
        }
        cleaned = (v or "RECEPTIONIST").strip().upper()
        return aliases.get(cleaned, cleaned or "RECEPTIONIST")

    @field_validator("stt_quantization")
    @classmethod
    def validate_quantization(cls, v: str) -> str:
        val = v.strip().lower()
        if val not in ("int8", "fp32"):
            raise ValueError("stt_quantization must be 'int8' or 'fp32'")
        return val

    @model_validator(mode="after")
    def sync_tts_voice_speed_and_length_scale(self) -> "Settings":
        """Sync LLM_MODEL / LLAMA_CPP_MODEL aliases and map TTS_VOICE_SPEED to Ninada length_scale."""
        from app.models.registry import normalize_llm_model_name

        # Prefer explicit LLM_MODEL when provided, otherwise normalize LLAMA_CPP_MODEL
        if "llm_model" in self.model_fields_set and (self.llm_model or "").strip():
            resolved_llm = normalize_llm_model_name(self.llm_model)
        else:
            resolved_llm = normalize_llm_model_name(self.llama_cpp_model)
        self.llm_model = resolved_llm
        self.llama_cpp_model = resolved_llm

        if "tts_length_scale" in self.model_fields_set and "tts_voice_speed" not in self.model_fields_set:
            self.tts_voice_speed = round(max(0.5, min(2.0, 1.0 / self.tts_length_scale)), 3)
        else:
            self.tts_length_scale = round(max(0.5, min(2.0, 1.0 / self.tts_voice_speed)), 3)
        return self

    @property
    def cors_origins(self) -> List[str]:
        origins = [o.strip() for o in self.allowed_origins.split(",") if o.strip()]
        if self.enable_lan_access:
            # Allow local network origins when LAN access is explicitly enabled
            return origins
        return origins

    @property
    def project_root(self) -> Path:
        # backend/app/config/settings.py -> project root is 3 levels up from app/
        return Path(__file__).resolve().parents[3]

    @property
    def resolved_model_cache_dir(self) -> Path:
        p = Path(self.model_cache_dir)
        if not p.is_absolute():
            p = (self.project_root / p).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def resolved_system_prompt_file(self) -> Path:
        p = Path(self.system_prompt_file)
        if not p.is_absolute():
            p = (self.project_root / p).resolve()
        return p

    @property
    def resolved_states_config_file(self) -> Path:
        p = Path(self.states_config_file)
        if not p.is_absolute():
            p = (self.project_root / p).resolve()
        return p

    @property
    def resolved_tools_config_file(self) -> Path:
        p = Path(self.tools_config_file)
        if not p.is_absolute():
            p = (self.project_root / p).resolve()
        return p


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


_env_reload_lock = threading.RLock()
_env_reload_mtime: float = -1.0
_env_reload_cached: Optional[Settings] = None


def invalidate_env_settings_cache() -> None:
    """Clear cached `.env` settings so the next read reloads directly from disk."""
    global _env_reload_mtime, _env_reload_cached
    with _env_reload_lock:
        _env_reload_mtime = -1.0
        _env_reload_cached = None
    get_settings.cache_clear()


def update_env_file_keys(
    updates: Dict[str, str],
    env_path: Optional[Path] = None,
) -> Path:
    """Atomically upsert selected `KEY=VALUE` entries in `.env` while preserving comments and other keys."""
    import os as _os
    import re as _re

    target = env_path or PROJECT_ENV_FILE
    clean_updates: Dict[str, str] = {}
    for raw_k, raw_v in updates.items():
        k = str(raw_k).strip()
        v = str(raw_v).strip()
        if not k or not _re.match(r"^[A-Z][A-Z0-9_]*$", k):
            raise ValueError(f"Invalid environment variable key: {raw_k!r}")
        if any(ch in v for ch in ("\r", "\n", "\x00")):
            raise ValueError(f"Value for {k} contains invalid control characters.")
        clean_updates[k] = v

    with _env_reload_lock:
        existing_lines = target.read_text(encoding="utf-8").splitlines() if target.is_file() else []
        remaining = dict(clean_updates)
        out_lines: List[str] = []

        for line in existing_lines:
            matched_key: Optional[str] = None
            stripped = line.lstrip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                cand_key = stripped.split("=", 1)[0].strip()
                if cand_key in remaining:
                    matched_key = cand_key
            if matched_key is not None:
                out_lines.append(f"{matched_key}={remaining.pop(matched_key)}")
            else:
                out_lines.append(line)

        if remaining:
            if out_lines and out_lines[-1].strip():
                out_lines.append("")
            for k, v in remaining.items():
                out_lines.append(f"{k}={v}")

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        tmp_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        _os.replace(tmp_path, target)

        invalidate_env_settings_cache()
        return target


def reload_env_settings(env_path: Optional[Path] = None) -> Settings:
    """Hot-reload Settings directly from the project's `.env` file on disk.

    Values written in `.env` take priority over stale process env vars exported by
    startup scripts, while caching by file mtime so per-turn reads are instant and
    live edits to `.env` apply immediately without restarting the server.
    """
    global _env_reload_mtime, _env_reload_cached
    target = env_path or PROJECT_ENV_FILE
    use_cache = env_path is None

    with _env_reload_lock:
        try:
            mtime = target.stat().st_mtime if target.is_file() else -1.0
        except OSError:
            mtime = -1.0
        if use_cache and _env_reload_cached is not None and mtime == _env_reload_mtime:
            return _env_reload_cached

        overrides: Dict[str, Any] = {}
        if target.is_file():
            valid_fields = set(Settings.model_fields.keys())
            for raw_key, raw_val in dotenv_values(target).items():
                if not raw_key or raw_val is None:
                    continue
                key_low = raw_key.strip().lower()
                if key_low in valid_fields:
                    overrides[key_low] = raw_val
        loaded = Settings(**overrides)
        if use_cache:
            _env_reload_cached = loaded
            _env_reload_mtime = mtime
        return loaded
