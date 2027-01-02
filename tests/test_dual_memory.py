"""Automated tests for the Dual Memory Architecture (Active Working Memory + FAISS Episodic Memory)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.services.dual_memory import (
    DualMemoryManager,
    FaissEpisodicStore,
    MultilingualSubwordEmbedder,
    WorkingMemoryManager,
)
from app.services.llm_service import LlamaCppLLMService


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: Dict[str, Any] = {
        "dual_memory_enabled": True,
        "working_memory_max_turns": 10,
        "memory_store_dir": str(tmp_path / "memory"),
        "episodic_embedding_dim": 384,
        "episodic_top_k": 3,
        "episodic_min_similarity": 0.24,
        "episodic_explicit_recall_min_similarity": 0.14,
        "episodic_max_injection_tokens": 220,
        "episodic_max_episodes": 500,
        "low_memory_mode": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_working_memory_bounded_window_and_lru_session_cap() -> None:
    wm = WorkingMemoryManager(max_turns=10, max_active_sessions=4)

    evicted_list = []
    for i in range(1, 15):
        _, evicted = wm.record_turn(
            "sess-1",
            f"User message number {i} about topic {i}",
            f"Assistant reply number {i}",
        )
        if evicted is not None:
            evicted_list.append(evicted.turn_index)

    turns = wm.get_turns("sess-1")
    assert len(turns) == 10
    assert [t.turn_index for t in turns] == list(range(5, 15))
    assert evicted_list == [1, 2, 3, 4]

    msgs = wm.get_messages("sess-1")
    assert len(msgs) == 20
    assert msgs[0]["role"] == "user"
    assert msgs[-1]["role"] == "assistant"

    # LRU cap: creating 5 more sessions keeps at most 4 in RAM
    for s in range(2, 7):
        wm.record_turn(f"sess-{s}", f"Hello from session {s}", f"Reply {s}")
    stats = wm.get_stats()
    assert stats["active_sessions"] == 4
    assert wm.get_turns("sess-1") == []


def test_faiss_episodic_persistence_rebuild_dedup_pruning_and_unload(tmp_path: Path) -> None:
    store = FaissEpisodicStore(tmp_path / "mem", dim=384, max_episodes=15)
    assert store.backend_name == "faiss"

    ep1 = store.add_episode(
        session_id="s1",
        user_text="My Kubernetes cluster runs on Debian 12 with Docker Compose for n8n",
        assistant_text="Got it, your Kubernetes and Docker n8n stack is on Debian 12.",
    )
    assert ep1 is not None
    assert store.faiss_path.is_file()
    assert store.sqlite_path.is_file()

    # Duplicate content should update timestamp without increasing vector count
    ep1_dup = store.add_episode(
        session_id="s1",
        user_text="My Kubernetes cluster runs on Debian 12 with Docker Compose for n8n",
        assistant_text="Got it, your Kubernetes and Docker n8n stack is on Debian 12.",
    )
    assert ep1_dup == ep1
    assert store.count_episodes() == 1

    # Add unrelated episodes to verify pruning & RAM cap (max_episodes=15)
    for i in range(20):
        store.add_episode(
            session_id="s2",
            user_text=f"Random note {i} about gardening tomatoes and orchids in balcony {i}",
            assistant_text=f"Noted gardening update {i}.",
            created_at=time.time() - (1000 - i),
        )
    assert store.count_episodes() == 15

    # Unload releases FAISS index from RAM without losing data on disk
    store.unload()
    stats_unloaded = store.get_stats()
    assert stats_unloaded["index_loaded_in_ram"] is False
    assert stats_unloaded["estimated_vector_ram_mb"] == 0.0
    assert stats_unloaded["episodes_count"] == 15

    # Fresh instance loads persisted FAISS index seamlessly
    reloaded = FaissEpisodicStore(tmp_path / "mem", dim=384, max_episodes=15)
    hits = reloaded.search("Docker Compose n8n on Debian Kubernetes", top_k=3, min_similarity=0.15)
    assert len(hits) >= 1
    assert "Kubernetes" in hits[0].user_text

    # Corrupt/delete FAISS file -> automatic streaming rebuild from SQLite
    reloaded.unload()
    reloaded.faiss_path.unlink()
    rebuilt = FaissEpisodicStore(tmp_path / "mem", dim=384, max_episodes=15)
    hits2 = rebuilt.search("Kubernetes Debian Docker", top_k=2, min_similarity=0.15)
    assert len(hits2) >= 1
    assert rebuilt.faiss_path.is_file()


def test_multilingual_tamil_tanglish_cross_script_retrieval(tmp_path: Path) -> None:
    embedder = MultilingualSubwordEmbedder(dim=384)
    v_ta = embedder.embed("என் பேர் ராகுல், எனக்கு காபி ரொம்ப பிடிக்கும்")
    v_tanglish = embedder.embed("en peru ragul, enaku coffee pidikkum")
    v_unrelated = embedder.embed("quarterly financial tax audit spreadsheet formula")
    sim_cross = float(v_ta @ v_tanglish)
    sim_unrel = float(v_ta @ v_unrelated)
    assert sim_cross > sim_unrel + 0.15

    settings = _make_settings(tmp_path)
    dm = DualMemoryManager(settings=settings)

    # Record a Tamil personal preference in an earlier session
    dm.record_turn(
        "old-session",
        "என் பேர் ராகுல், எனக்கு மயிலாப்பூர் filter காபி ரொம்ப பிடிக்கும்.",
        "சூப்பர் ராகுல்! உங்களுக்கு மயிலாப்பூர் filter coffee ரொம்ப பிடிக்கும்னு ஞாபகம் வச்சுக்கிறேன்.",
    )
    dm.record_turn(
        "old-session",
        "நான் சென்னையில் Cloud Operations Engineer-ஆ வேலை செய்றேன்.",
        "நல்லதுங்க, நீங்க சென்னையில் Cloud Operations Engineer-ஆ வேலை செய்றீங்கன்னு note பண்ணிக்கிட்டேன்.",
    )

    # Later session asks in Tanglish with explicit recall cue
    bundle = dm.prepare_context(
        "new-session",
        "En peru enna, enaku coffee pidikkuma? nyabagam irukka?",
    )
    assert bundle.decision.should_query is True
    assert bundle.decision.mode == "explicit_recall"
    assert len(bundle.recalled_episodes) >= 1
    assert any("ராகுல்" in ep.user_text for ep in bundle.recalled_episodes)
    assert "[PAST_CONTEXT" in bundle.context_block


def test_context_gated_retrieval_skips_phatic_and_active_topics_and_recalls_evicted_turns(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, working_memory_max_turns=3)
    dm = DualMemoryManager(settings=settings)

    # Turn 1 (will be evicted once 3 newer turns happen)
    dm.record_turn(
        "s-long",
        "Remember that my server backup script runs every Sunday at 3 AM on port 9090.",
        "Got it, Sunday 3 AM backup script on port 9090 noted.",
    )
    # Turn 2-4 push Turn 1 out of the 3-turn Active Working Memory window
    dm.record_turn("s-long", "Today Chennai weather is sunny and warm.", "Yes, Chennai looks sunny today.")
    dm.record_turn("s-long", "Can you suggest a quick Tamil song playlist?", "Sure, Ilaiyaraaja and ARR classics are great.")
    dm.record_turn("s-long", "I am making masala dosa for dinner tonight.", "Masala dosa sounds delicious for dinner.")

    # Verify Turn 1 is evicted from Active Working Memory (size strictly 3)
    active_turns = dm.working.get_turns("s-long")
    assert len(active_turns) == 3
    assert all("9090" not in t.user_text for t in active_turns)

    # 1. Phatic/trivial utterance MUST skip FAISS retrieval
    b_phatic = dm.prepare_context("s-long", "வணக்கம்")
    assert b_phatic.decision.should_query is False
    assert b_phatic.decision.reason == "trivial_or_phatic_turn"
    assert b_phatic.context_block == ""

    # 2. Topic ALREADY inside Active Working Memory MUST skip FAISS retrieval
    b_active = dm.prepare_context("s-long", "masala dosa dinner")
    assert b_active.decision.should_query is False
    assert b_active.decision.reason == "covered_by_active_working_memory"
    assert b_active.context_block == ""

    # 3. Query about evicted Turn 1 (novel topic outside active window) MUST trigger FAISS & inject it
    b_evicted = dm.prepare_context("s-long", "What port does my Sunday server backup script use?")
    assert b_evicted.decision.should_query is True
    assert len(b_evicted.recalled_episodes) >= 1
    assert any("9090" in ep.user_text for ep in b_evicted.recalled_episodes)
    assert "9090" in b_evicted.context_block
    assert b_evicted.injected_tokens <= settings.episodic_max_injection_tokens

    # 4. Active turns are NEVER duplicated in episodic injection even on explicit recall
    b_no_dup = dm.prepare_context("s-long", "Remember masala dosa dinner earlier?")
    assert all("masala dosa" not in ep.user_text.lower() for ep in b_no_dup.recalled_episodes)


def test_low_memory_mode_unloads_faiss_after_operations(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, low_memory_mode=True)
    dm = DualMemoryManager(settings=settings)

    dm.record_turn(
        "lowmem-1",
        "My project codename is Hiranyakashipu running on local ONNX CPU.",
        "Stored project codename Hiranyakashipu.",
    )
    assert dm.episodic.is_index_loaded is False
    assert dm.episodic.get_stats()["estimated_vector_ram_mb"] == 0.0

    bundle = dm.prepare_context("lowmem-2", "Remember my ONNX project codename?")
    assert len(bundle.recalled_episodes) == 1
    assert "Hiranyakashipu" in bundle.context_block
    # Immediately unloaded after query in low_memory_mode
    assert dm.episodic.is_index_loaded is False


def test_llm_build_messages_preserves_kv_cache_and_role_alternation(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, working_memory_max_turns=10)
    dm = DualMemoryManager(settings=settings)
    llm = LlamaCppLLMService(settings=settings, dual_memory=dm)

    # Seed an old turn and 10 newer turns so old turn is evicted from working memory
    dm.record_turn("s-llm", "My favorite programming language is Python for AI pipelines.", "Noted, Python is your favorite.")
    for i in range(10):
        dm.record_turn("s-llm", f"Casual weather chat turn {i}", f"Weather reply {i}")

    bundle = dm.prepare_context("s-llm", "Remember what my favorite programming language is?")
    assert bundle.context_block != ""

    msgs_without = llm.build_messages("Hello there", history=bundle.working_messages)
    msgs_with = llm.build_messages(
        "Remember what my favorite programming language is?",
        history=bundle.working_messages,
        recalled_memory_block=bundle.context_block,
    )

    # System message must remain byte-for-byte identical so llama-server KV-cache stays hot!
    assert msgs_with[0] == msgs_without[0]
    assert msgs_with[0]["role"] == "system"

    # Strict user -> assistant alternation after system prompt
    roles = [m["role"] for m in msgs_with[1:]]
    assert roles[0] == "user"
    assert roles[-1] == "user"
    for a, b in zip(roles, roles[1:]):
        assert a != b

    # Recalled memory block injected cleanly in the final user turn
    assert "[PAST_CONTEXT" in msgs_with[-1]["content"]
    assert "Python" in msgs_with[-1]["content"]


def test_dual_memory_rest_api_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.api import routes as routes_mod
    from app.main import create_app

    settings = _make_settings(tmp_path)
    dm = DualMemoryManager(settings=settings)
    monkeypatch.setattr(routes_mod, "get_dual_memory_manager", lambda: dm)

    dm.record_turn(
        "api-sess",
        "My n8n webhook server runs in Docker on port 5678.",
        "Noted, Docker n8n runs on port 5678.",
    )

    client = TestClient(create_app())

    r_status = client.get("/api/memory/status")
    assert r_status.status_code == 200
    status_data = r_status.json()
    assert status_data["ok"] is True
    assert status_data["enabled"] is True
    assert status_data["episodic_memory"]["backend"] == "faiss"
    assert status_data["episodic_memory"]["episodes_count"] == 1

    r_working = client.get("/api/memory/working/api-sess")
    assert r_working.status_code == 200
    assert r_working.json()["turn_count"] == 1

    r_search = client.post("/api/memory/search", json={"query": "Docker n8n port 5678", "top_k": 3})
    assert r_search.status_code == 200
    s_data = r_search.json()
    assert s_data["count"] >= 1
    assert "5678" in s_data["episodes"][0]["user_text"]

    r_clear_w = client.delete("/api/memory/working/api-sess")
    assert r_clear_w.status_code == 200
    assert r_clear_w.json()["cleared_turns"] == 1

    r_clear_e = client.delete("/api/memory/episodic")
    assert r_clear_e.status_code == 200
    assert r_clear_e.json()["deleted_episodes"] == 1
