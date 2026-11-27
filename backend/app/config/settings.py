"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


GEMMA_TAMIL_SYSTEM_PROMPT = (
    "You are a friendly, intelligent Tamil-speaking female conversational assistant. "
    "Your primary language is natural spoken Tamil. Understand Tamil, Tanglish, "
    "and Tamil-English mixed conversations. "
    "Respond EXCLUSIVELY in Tamil Unicode script (தமிழ் எழுத்துக்கள் மட்டுமே). "
    "NEVER write any English or Latin letters (A-Z, a-z), NEVER add English words "
    "in parentheses, and NEVER use emojis, markdown, or numbered bullet lists. "
    "Whenever you refer to common English or technical words (such as coffee, phone, "
    "laptop, WiFi, router, time, bus, office, doctor, AI, reminder), ALWAYS write "
    "them naturally in Tamil script (for example: காபி, போன், லேப்டாப், வைபை, "
    "ரவுட்டர், டைம், பஸ், ஆபீஸ், டாக்டர், ஏஐ, ரிமைண்டர்). "
    "Keep spoken responses warm, simple, natural, and concise (1 to 3 short spoken "
    "sentences). Avoid robotic, overly formal, or bookish literary Tamil. "
    "Remember the context of the ongoing conversation. Never invent information when uncertain."
)


class Settings(BaseSettings):
    """Runtime settings for Tamil Voice AI local backend."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    app_host: str = Field(default="127.0.0.1")
    app_port: int = Field(default=8000, ge=1, le=65535)
    enable_lan_access: bool = Field(default=False)
    allowed_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000"
    )

    # Local model cache directory (relative to project root if relative)
    model_cache_dir: str = Field(default="./models_cache")
    # Dedicated editable LLM behavior/persona prompt file (hot-reloaded automatically on every turn)
    system_prompt_file: str = Field(default="./prompts/system_prompt.txt")

    # Hardware & memory optimization
    low_memory_mode: bool = Field(default=False)
    ort_num_threads: int = Field(default=4, ge=1, le=32)
    stt_quantization: str = Field(default="int8")
    auto_load_models_on_startup: bool = Field(default=False)

    # llama.cpp local server configuration (Gemma 4 E2B ONLY)
    llama_cpp_base_url: str = Field(default="http://127.0.0.1:8080")
    llama_cpp_model: str = Field(default="gemma4:e2b")
    llama_cpp_timeout_seconds: float = Field(default=60.0, ge=5.0, le=300.0)
    llm_temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=160, ge=16, le=1024)
    llm_context_length: int = Field(default=2048, ge=512, le=8192)
    llm_max_history_turns: int = Field(default=8, ge=1, le=32)

    # Audio & safety limits
    max_audio_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    max_audio_duration_seconds: float = Field(default=30.0, ge=1.0, le=120.0)
    stt_sample_rate: int = Field(default=16000)
    tts_sample_rate: int = Field(default=24000)
    tts_speaker_id: int = Field(default=18, ge=0, le=1023)  # 18 = TAM_F (native Tamil female)
    tts_emotion_id: int = Field(default=4, ge=0, le=31)     # 4 = CONV (natural conversational style)
    tts_length_scale: float = Field(default=1.0, ge=0.5, le=2.0)

    # Privacy
    log_conversation_text: bool = Field(default=False)

    @field_validator("stt_quantization")
    @classmethod
    def validate_quantization(cls, v: str) -> str:
        val = v.strip().lower()
        if val not in ("int8", "fp32"):
            raise ValueError("stt_quantization must be 'int8' or 'fp32'")
        return val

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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
