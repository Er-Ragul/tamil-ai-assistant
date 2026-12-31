"""Exact pinned specifications for the Tamil Voice AI local models.

Supports switching the active local LLM via `.env` (`LLM_MODEL` / `LLAMA_CPP_MODEL`),
including built-in presets (`qwen3.5:2b` default, `gemma4:e2b`) and custom
Hugging Face GGUF specs (`org/repo`, `org/repo:QUANT`, or `org/repo:file.gguf`).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple


class ModelStatus(str, Enum):
    NOT_DOWNLOADED = "not_downloaded"
    DOWNLOADING = "downloading"
    LOADING = "loading"
    READY = "ready"
    ERROR = "error"


@dataclass(frozen=True)
class ModelFileSpec:
    filename: str
    expected_size_bytes: int
    required: bool = True


@dataclass(frozen=True)
class ModelSpec:
    id: str
    display_name: str
    role: str
    repo_id: str
    revision: str
    license: str
    runtime: str
    local_subdir: str
    files: List[ModelFileSpec]
    notes: str = ""

    @property
    def total_required_size_bytes(self) -> int:
        return sum(f.expected_size_bytes for f in self.files if f.required)

    @property
    def total_required_size_mb(self) -> float:
        return round(self.total_required_size_bytes / (1024 * 1024), 2)


DEFAULT_LLM_MODEL = "qwen3.5:2b"

LLM_MODEL_ALIASES: Dict[str, str] = {
    "qwen": "qwen3.5:2b",
    "qwen3.5": "qwen3.5:2b",
    "qwen35": "qwen3.5:2b",
    "qwen3.5-2b": "qwen3.5:2b",
    "qwen3.5:2b": "qwen3.5:2b",
    "qwen_3.5_2b": "qwen3.5:2b",
    "qwen-3.5-2b": "qwen3.5:2b",
    "gemma": "gemma4:e2b",
    "gemma4": "gemma4:e2b",
    "gemma-4": "gemma4:e2b",
    "gemma-4-e2b": "gemma4:e2b",
    "gemma4:e2b": "gemma4:e2b",
    "gemma_4_e2b": "gemma4:e2b",
}

LLM_MODEL_PRESETS: Dict[str, ModelSpec] = {
    "qwen3.5:2b": ModelSpec(
        id="llm",
        display_name="Qwen 3.5 2B (qwen3.5:2b via llama.cpp)",
        role="llm",
        repo_id="unsloth/Qwen3.5-2B-GGUF",
        revision="f6d5376be1edb4d416d56da11e5397a961aca8ae",
        license="Apache-2.0",
        runtime="llama.cpp local HTTP server (127.0.0.1:8080)",
        local_subdir="Qwen3.5-2B-GGUF",
        files=[
            ModelFileSpec("Qwen3.5-2B-Q4_K_M.gguf", 1_280_835_840, required=True),
        ],
        notes="Runs locally via llama-server. Default lightweight Q4_K_M (~1.22 GB) quantization.",
    ),
    "gemma4:e2b": ModelSpec(
        id="llm",
        display_name="Gemma 4 E2B (gemma4:e2b via llama.cpp)",
        role="llm",
        repo_id="ggml-org/gemma-4-E2B-it-GGUF",
        revision="2a8538c2e2d4687953a86c422c7c623cfd022880",
        license="Apache-2.0",
        runtime="llama.cpp local HTTP server (127.0.0.1:8080)",
        local_subdir="gemma-4-E2B-it-GGUF",
        files=[
            ModelFileSpec("gemma-4-E2B-it-Q4_0.gguf", 2_841_481_184, required=True),
        ],
        notes="Runs locally via llama-server. Use Q4_0 for 8GB RAM or Q3_K_S for 4GB RAM systems.",
    ),
}


def normalize_llm_model_name(raw_name: Optional[str]) -> str:
    """Normalize a user-provided LLM model name or alias into its canonical identifier."""
    cleaned = (raw_name or "").strip()
    if not cleaned:
        return DEFAULT_LLM_MODEL
    lowered = cleaned.lower()
    if lowered in LLM_MODEL_ALIASES:
        return LLM_MODEL_ALIASES[lowered]
    return cleaned


def resolve_llm_model_spec(model_name: Optional[str] = None) -> Tuple[str, ModelSpec]:
    """Resolve a built-in LLM preset or custom Hugging Face GGUF spec (`org/repo[:file_or_quant]`).

    Returns `(canonical_alias, ModelSpec)`.
    """
    canonical = normalize_llm_model_name(model_name)
    if canonical in LLM_MODEL_PRESETS:
        return canonical, LLM_MODEL_PRESETS[canonical]

    # Custom Hugging Face GGUF specification:
    #   org/repo:exact-file.gguf
    #   org/repo:Q4_K_M
    #   org/repo
    if "/" in canonical:
        if ":" in canonical:
            repo_id, selector = canonical.split(":", 1)
            repo_id = repo_id.strip()
            selector = selector.strip()
        else:
            repo_id = canonical
            selector = ""

        repo_name = repo_id.split("/")[-1].strip() or "custom-llm"
        files: List[ModelFileSpec] = []
        notes = f"Custom Hugging Face GGUF model ({repo_id})."
        if selector.lower().endswith(".gguf"):
            files = [ModelFileSpec(selector, 0, required=True)]
        elif selector:
            notes = f"quant={selector}"

        return canonical, ModelSpec(
            id="llm",
            display_name=f"{repo_name} ({canonical} via llama.cpp)",
            role="llm",
            repo_id=repo_id,
            revision="main",
            license="Custom",
            runtime="llama.cpp local HTTP server (127.0.0.1:8080)",
            local_subdir=repo_name,
            files=files,
            notes=notes,
        )

    # Unknown short alias: fall back safely to default preset while preserving requested alias
    default_spec = LLM_MODEL_PRESETS[DEFAULT_LLM_MODEL]
    return canonical, ModelSpec(
        id="llm",
        display_name=f"{canonical} (via llama.cpp)",
        role="llm",
        repo_id=default_spec.repo_id,
        revision=default_spec.revision,
        license=default_spec.license,
        runtime=default_spec.runtime,
        local_subdir=default_spec.local_subdir,
        files=list(default_spec.files),
        notes=f"Custom llama-server alias '{canonical}'.",
    )


MODEL_SPECS: Dict[str, ModelSpec] = {
    "silero_vad": ModelSpec(
        id="silero_vad",
        display_name="Silero VAD (v5 ONNX)",
        role="vad",
        repo_id="onnx-community/silero-vad",
        revision="e71cae966052b992a7eca6b17738916ce0eca4ec",
        license="MIT",
        runtime="ONNX Runtime Web (WASM / optional WebGPU)",
        local_subdir="silero-vad",
        files=[
            ModelFileSpec("onnx/model.onnx", 2_243_022, required=True),
            ModelFileSpec("LICENSE", 1_075, required=False),
        ],
        notes="Voice activity detection only (not noise cancellation). 16kHz 512-sample frames with persistent LSTM state.",
    ),
    "parakeet_tamil_stt": ModelSpec(
        id="parakeet_tamil_stt",
        display_name="Parakeet Tamil Kili (INT8 FastConformer-TDT ONNX)",
        role="stt",
        repo_id="shrirajh/parakeet-tamil-kili",
        revision="9601f5f6d330745ba308f77eb7021d65ae4a9ca9",
        license="CC-BY-SA-4.0",
        runtime="ONNX Runtime CPU (INT8 FastConformer Encoder + NumPy TDT Decoder)",
        local_subdir="parakeet-tamil-kili",
        files=[
            ModelFileSpec("onnx/encoder_int8.onnx", 3_495_327, required=True),
            ModelFileSpec("onnx/encoder_int8.onnx.data", 879_004_160, required=True),
            ModelFileSpec("onnx/dec.npz", 80_345_974, required=True),
            ModelFileSpec("onnx/frontend.npz", 133_686, required=True),
            ModelFileSpec("onnx/meta.json", 117_776, required=True),
            ModelFileSpec("README.md", 25_463, required=False),
        ],
        notes="0.6B FastConformer-TDT fine-tuned for verbatim conversational Tamil & Tamil-English code-switching (Tanglish) with word timestamps. Expects 16 kHz mono PCM audio.",
    ),
    "llm": LLM_MODEL_PRESETS[DEFAULT_LLM_MODEL],
    "ninada_tts": ModelSpec(
        id="ninada_tts",
        display_name="Ninada v5.1.2 (24 kHz Studio Tamil & Indian English ONNX)",
        role="tts",
        repo_id="gnumanth/ninada",
        revision="25143ee2842dd7bd9e2955b94797d43590ca676e",
        license="CC-BY-4.0",
        runtime="ONNX Runtime CPU (24 kHz Studio HiFi-GAN v1 / Mobile iSTFTNet)",
        local_subdir="ninada",
        files=[
            ModelFileSpec("vocabs.json", 28_748, required=True),
            ModelFileSpec("models_manifest.json", 14_327, required=True),
            ModelFileSpec("onnx/ta_female.onnx", 29_272_114, required=True),
            ModelFileSpec("onnx/en_female.onnx", 29_280_152, required=True),
            ModelFileSpec("onnx/ta.onnx", 29_272_114, required=False),
            ModelFileSpec("onnx/en.onnx", 29_280_152, required=False),
            ModelFileSpec("onnx_mobile/ta_female.onnx", 22_727_492, required=False),
            ModelFileSpec("onnx_mobile/en_female.onnx", 22_735_530, required=False),
            ModelFileSpec("README.md", 8_073, required=False),
        ],
        notes="Ninada v5.1.2 dual-tier 24 kHz neural TTS specialists for Tamil (ta) and Indian English (en), supporting Female/Male voices and Studio HiFi-GAN / Mobile iSTFTNet ONNX tiers.",
    ),
}
