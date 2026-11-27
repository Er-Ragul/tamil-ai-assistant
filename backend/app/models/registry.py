"""Exact pinned specifications for the four mandatory Tamil Voice AI models.

No substitute or fallback models are permitted.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List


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
    "indicconformer_stt": ModelSpec(
        id="indicconformer_stt",
        display_name="AI4Bharat IndicConformer Tamil (INT8 ONNX)",
        role="stt",
        repo_id="OpenVoiceOS/ai4bharat-indicconformer-ta-onnx",
        revision="10e43940d12106763c3aebe1922b70d37fc0c6fd",
        license="MIT",
        runtime="ONNX Runtime CPU (Python onnx-asr)",
        local_subdir="ai4bharat-indicconformer-ta-onnx",
        files=[
            ModelFileSpec("model.int8.onnx", 137_677_313, required=True),
            ModelFileSpec("config.json", 119, required=True),
            ModelFileSpec("vocab.txt", 3_042, required=True),
            ModelFileSpec("README.md", 816, required=False),
        ],
        notes="INT8 quantized default for low-end CPU execution. Expects 16kHz mono PCM audio.",
    ),
    "gemma_llm": ModelSpec(
        id="gemma_llm",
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
    "rasa_tts": ModelSpec(
        id="rasa_tts",
        display_name="AI4Bharat Rasa-13 Tamil Female (Sherpa-ONNX VITS)",
        role="tts",
        repo_id="MatiasLin/sherpa-onnx-vits-rasa-13",
        revision="b5afd4e991e3bdd6195528de650e2ed219d47506",
        license="CC-BY-4.0",
        runtime="ONNX Runtime CPU / Web Worker (24 kHz native Tamil female, sid=18)",
        local_subdir="sherpa-onnx-vits-rasa-13",
        files=[
            ModelFileSpec("model.onnx", 123_338_635, required=True),
            ModelFileSpec("tokens.txt", 9_556, required=True),
            ModelFileSpec("README.md", 3_389, required=False),
        ],
        notes="VITS Rasa-13 multilingual Indic TTS using native Tamil female speaker TAM_F (sid=18) at 24 kHz with expressive conversational styles.",
    ),
}
