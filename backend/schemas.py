"""Strict Pydantic data contracts for Suno2Piano API, Agents, and GraphRAG."""
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class NoteEvent(BaseModel):
    pitch: str          # e.g. "C4", "F#4", "C4+E4", or "REST"
    beats: float        # e.g. 0.5, 1.0, 2.0, 4.0


class RawMeasure(BaseModel):
    idx: int            # 1-based measure index
    melody_candidates: List[NoteEvent]
    poly_rh_candidates: List[NoteEvent] = Field(default_factory=list)
    lh_candidates: List[NoteEvent] = Field(default_factory=list)       # True transcribed left-hand notes!
    chord_pitches: List[str] = Field(default_factory=list)
    detected_chord: str = "C"
    detected_bass_root: str = "C3"
    energy: float = 0.5


class CleanMeasure(BaseModel):
    idx: int
    section: str = "Verse"
    chord: str
    melody: List[NoteEvent]
    poly_rh: List[NoteEvent] = Field(default_factory=list)
    lh_notes: List[NoteEvent] = Field(default_factory=list)            # Preserved authentic left hand
    bass_root: str = ""


class CanonicalScore(BaseModel):
    song_id: str
    title: str
    original_key: str
    bpm: int = Field(default=96, ge=40, le=200)
    time_signature: str = "4/4"
    measures: List[CleanMeasure]
    waveform_peaks: List[float] = Field(default_factory=list)
    chroma_energy: List[float] = Field(default_factory=list)
    duration_sec: float = 0.0
    total_audio_duration_sec: float = 0.0
    is_preview: bool = False
    source_mode: str = "demo"           # "bytedance_piano", "direct", "demucs", "demo"


class ArrangedMeasure(BaseModel):
    idx: int
    section: str
    chord: str
    rh_notes: List[NoteEvent]
    lh_pattern_id: str
    lh_root: str
    lh_notes: List[NoteEvent] = Field(default_factory=list)            # Optional authentic LH notes when original_lh enabled


class ArrangedScore(BaseModel):
    song_id: str
    difficulty: Literal[1, 2, 3]
    target_key: str
    bpm: int
    measures: List[ArrangedMeasure]
    critic_passed: bool
    critic_notes: List[str] = Field(default_factory=list)
    accompaniment_mode: Literal["neo4j_pattern", "original_lh"] = "neo4j_pattern"


class PlaybackEvent(BaseModel):
    time_sec: float
    pitch: str
    midi: int
    duration_sec: float
    hand: Literal["rh", "lh"]
    measure_idx: int
    velocity: float = 0.8


class KeyRecommendation(BaseModel):
    key: str
    accidentals: int
    beginner_score: int
    saved_accidentals: int
    desc: str
    reason: str
    scale_pcs: List[int] = Field(default_factory=list)


class AgentStepTrace(BaseModel):
    step_id: str
    agent_name: str
    role: str
    status: Literal["done", "patched", "fallback", "running", "error"]
    duration_ms: int
    summary: str
    metrics: Dict[str, Any] = Field(default_factory=dict)
    details: List[str] = Field(default_factory=list)
    cypher_queries: List[str] = Field(default_factory=list)


class GraphNodeViz(BaseModel):
    id: str
    label: str
    node_type: Literal["AudioVisual", "Song", "Key", "EasyKey", "Section", "Chord", "Pattern", "Technique", "Agent"]
    subtitle: str = ""
    props: Dict[str, Any] = Field(default_factory=dict)
    visual_payload: Dict[str, Any] = Field(default_factory=dict)
    active: bool = True


class GraphEdgeViz(BaseModel):
    id: str
    source: str
    target: str
    rel_type: str
    label: str = ""
    stage: int = 1
    props: Dict[str, Any] = Field(default_factory=dict)


class GraphVizPayload(BaseModel):
    nodes: List[GraphNodeViz]
    edges: List[GraphEdgeViz]
    cypher_log: List[str] = Field(default_factory=list)
    neo4j_live: bool = False
    stats: Dict[str, Any] = Field(default_factory=dict)
    measure_sync: List[Dict[str, Any]] = Field(default_factory=list)  # Per-measure live playback sync targets!


class TransposeRequest(BaseModel):
    target_key: str


class RearrangeRequest(BaseModel):
    difficulty: Literal[1, 2, 3]
    target_key: Optional[str] = None
    accompaniment_mode: Optional[Literal["neo4j_pattern", "original_lh"]] = None


class AccompanimentModeRequest(BaseModel):
    accompaniment_mode: Literal["neo4j_pattern", "original_lh"]


class FullSongRequest(BaseModel):
    difficulty: Optional[Literal[1, 2, 3]] = None
    target_key: Optional[str] = None
    engine: Optional[str] = None
    accompaniment_mode: Optional[Literal["neo4j_pattern", "original_lh"]] = None


class AnalyzeResponse(BaseModel):
    song_id: str
    title: str
    original_key: str
    target_key: str
    bpm: int
    difficulty: Literal[1, 2, 3]
    musicxml: str
    playback_events: List[PlaybackEvent]
    key_recommendations: List[KeyRecommendation]
    graph_viz: GraphVizPayload
    agent_trace: List[AgentStepTrace]
    patterns_used: List[Dict[str, Any]] = Field(default_factory=list)
    measures_summary: List[Dict[str, Any]] = Field(default_factory=list)
    waveform_peaks: List[float] = Field(default_factory=list)
    chroma_energy: List[float] = Field(default_factory=list)
    critic_passed: bool = True
    critic_notes: List[str] = Field(default_factory=list)
    professor_summary: str = ""
    professor_fixes: List[str] = Field(default_factory=list)
    melody_fidelity_pct: float = 100.0
    transcription_engine: str = "demo"
    accompaniment_mode: Literal["neo4j_pattern", "original_lh"] = "neo4j_pattern"
    has_original_lh: bool = False
    is_preview: bool = False
    can_generate_full: bool = False
    analyzed_duration_sec: float = 0.0
    total_audio_duration_sec: float = 0.0
