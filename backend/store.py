"""In-memory song cache and demo loader for AI Music to Piano."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from backend.config import ROOT_DIR
from backend.schemas import AgentStepTrace, ArrangedScore, CanonicalScore

logger = logging.getLogger("aimusic2piano.store")


class SongStore:
    """Caches CanonicalScore, ArrangedScore by (song_id, difficulty), and prior traces for instant switching."""

    def __init__(self) -> None:
        self.canonical_by_id: Dict[str, CanonicalScore] = {}
        self.arranged_by_key: Dict[Tuple[str, int], ArrangedScore] = {}
        self.active_difficulty: Dict[str, int] = {}
        self.active_target_key: Dict[str, str] = {}
        self.base_traces: Dict[str, List[AgentStepTrace]] = {}
        self.full_traces: Dict[Tuple[str, int], List[AgentStepTrace]] = {}
        self.cypher_logs: Dict[Tuple[str, int], List[str]] = {}
        self.audio_files: Dict[str, Dict[str, str]] = {}  # song_id -> {path, filename, engine, use_demucs}
        self.demos_meta: List[Dict[str, str]] = []
        self._load_demos()

    def _load_demos(self) -> None:
        demos_dir = ROOT_DIR / "demos"
        if not demos_dir.exists():
            return
        for jf in sorted(demos_dir.glob("*.json")):
            try:
                raw = json.loads(jf.read_text(encoding="utf-8"))
                canon = CanonicalScore(**raw["canonical"])
                self.canonical_by_id[canon.song_id] = canon
                self.active_difficulty[canon.song_id] = int(raw.get("default_difficulty", 2))
                self.active_target_key[canon.song_id] = canon.original_key

                # Pre-cache any bundled arrangements for instant zero-wait fallback if desired
                for diff_str, arr_data in raw.get("precomputed_arrangements", {}).items():
                    d = int(diff_str)
                    self.arranged_by_key[(canon.song_id, d)] = ArrangedScore(**arr_data)

                self.demos_meta.append(
                    {
                        "song_id": canon.song_id,
                        "title": canon.title,
                        "original_key": canon.original_key,
                        "bpm": str(canon.bpm),
                        "subtitle": raw.get("subtitle", "AI 预置示范曲目"),
                        "badge": raw.get("badge", f"{canon.original_key} 大调"),
                    }
                )
                logger.info("Loaded demo song: %s (%s)", canon.song_id, canon.title)
            except Exception as exc:
                logger.warning("Failed to load demo %s: %s", jf.name, exc)

    def save_canonical(self, canonical: CanonicalScore, base_traces: List[AgentStepTrace]) -> None:
        self.canonical_by_id[canonical.song_id] = canonical
        self.base_traces[canonical.song_id] = base_traces

    def save_arranged(
        self,
        song_id: str,
        arranged: ArrangedScore,
        traces: List[AgentStepTrace],
        cypher_log: List[str],
    ) -> None:
        self.arranged_by_key[(song_id, arranged.difficulty)] = arranged
        self.active_difficulty[song_id] = arranged.difficulty
        self.active_target_key[song_id] = arranged.target_key
        self.full_traces[(song_id, arranged.difficulty)] = traces
        self.cypher_logs[(song_id, arranged.difficulty)] = cypher_log

    def save_audio_source(self, song_id: str, path: Path, filename: str, engine: str, use_demucs: bool) -> None:
        self.audio_files[song_id] = {
            "path": str(path),
            "filename": filename,
            "engine": engine,
            "use_demucs": "1" if use_demucs else "0",
        }

    def get_audio_source(self, song_id: str) -> Optional[Dict[str, str]]:
        info = self.audio_files.get(song_id)
        if info and Path(info["path"]).exists():
            return info
        return None

    def get_canonical(self, song_id: str) -> Optional[CanonicalScore]:
        return self.canonical_by_id.get(song_id)

    def get_active_arranged(self, song_id: str) -> Optional[ArrangedScore]:
        diff = self.active_difficulty.get(song_id, 2)
        return self.arranged_by_key.get((song_id, diff))


_store_instance: Optional[SongStore] = None


def get_song_store() -> SongStore:
    global _store_instance
    if _store_instance is None:
        _store_instance = SongStore()
    return _store_instance
