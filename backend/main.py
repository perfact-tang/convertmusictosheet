"""FastAPI backend for AI Music to Piano — Clean Melody Extraction × Multi-Agent Piano Re-Composition × Neo4j."""
from __future__ import annotations

import asyncio
import json
import logging
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse

from backend.agents import run_arrangement_pipeline, run_harmony_composer_agent
from backend.audio_engine import (
    audio_notes_to_raw_measures,
    compile_to_musicxml,
    compute_melody_fidelity,
    export_to_midi_bytes,
    is_bytedance_available,
    preprocess_audio,
    transcribe_audio_to_notes,
    transpose_chord_symbol,
)
from backend.config import ROOT_DIR, get_settings
from backend.neo4j_graph import format_key_cn, get_music_graph, normalize_key_name
from backend.schemas import (
    AccompanimentModeRequest,
    AgentStepTrace,
    AnalyzeResponse,
    ArrangedScore,
    CanonicalScore,
    FullSongRequest,
    RearrangeRequest,
    TransposeRequest,
)
from backend.store import get_song_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("aimusic2piano.api")

AUDIO_CACHE_DIR = ROOT_DIR / "tmp_audio"
AUDIO_CACHE_DIR.mkdir(exist_ok=True)

TIER_LABELS_CN = {1: "入门演奏", 2: "简单演奏", 3: "高阶演奏"}

app = FastAPI(
    title="AI Music to Piano — Melody Extraction × AI Piano Re-Composition × Neo4j",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    graph = get_music_graph()
    store = get_song_store()
    logger.info(
        "AI Music to Piano v3 ready | LLM=%s (%s) | ByteDancePiano=%s | Neo4j=%s | Demos=%d",
        get_settings().llm_provider_label,
        get_settings().llm_model,
        "READY" if is_bytedance_available() else "ON_DEMAND",
        "CONNECTED" if graph.connected else "FALLBACK",
        len(store.demos_meta),
    )


@app.on_event("shutdown")
def on_shutdown() -> None:
    get_music_graph().close()


def _build_measures_summary(
    canonical: CanonicalScore,
    arranged: ArrangedScore,
    patterns_map: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    is_orig_lh = arranged.accompaniment_mode == "original_lh"
    return [
        {
            "idx": m.idx,
            "section": m.section,
            "chord": transpose_chord_symbol(m.chord, canonical.original_key, arranged.target_key),
            "lh_pattern_id": "ORIGINAL_LH" if (is_orig_lh and m.lh_notes) else m.lh_pattern_id,
            "lh_pattern_name": (
                "原曲真实左手"
                if (is_orig_lh and m.lh_notes)
                else patterns_map.get(m.lh_pattern_id, {}).get("name", m.lh_pattern_id)
            ),
            "lh_root": m.lh_root,
            "rh_notes_count": len([n for n in m.rh_notes if n.pitch != "REST"]),
            "has_dyad": any("+" in n.pitch for n in m.rh_notes),
        }
        for m in arranged.measures
    ]


def _build_analyze_response(
    canonical: CanonicalScore,
    arranged: ArrangedScore,
    traces: List[AgentStepTrace],
    cypher_log: List[str],
    recommendations: List[Any],
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> AnalyzeResponse:
    graph = get_music_graph()
    store = get_song_store()
    patterns_map = graph.get_all_patterns_map()

    if on_progress:
        on_progress({
            "stage": "staff_compiler",
            "status": "running",
            "title": "Grand Staff Compiler · 五线谱与音源编译",
            "detail": f"正在生成 {format_key_cn(arranged.target_key)}【{TIER_LABELS_CN[arranged.difficulty]}】共 {len(arranged.measures)} 小节双行钢琴大谱表...",
        })

    t_comp = time.perf_counter()
    musicxml, playback_events = compile_to_musicxml(
        arranged=arranged,
        original_key=canonical.original_key,
        target_key=arranged.target_key,
        patterns_map=patterns_map,
        title=canonical.title,
    )
    comp_ms = int((time.perf_counter() - t_comp) * 1000)

    final_traces = [t for t in traces if t.step_id != "staff_compiler"]
    final_traces.append(
        AgentStepTrace(
            step_id="staff_compiler",
            agent_name="Grand Staff Compiler (music21)",
            role="双行钢琴大谱表排版 · 确定性移调 · 音乐会音源事件生成",
            status="done",
            duration_ms=max(1, comp_ms),
            summary=f"编译完成 {format_key_cn(arranged.target_key)}【{TIER_LABELS_CN[arranged.difficulty]}】{len(arranged.measures)} 小节钢琴谱（{len(playback_events)} 演奏音符）",
            metrics={
                "target_key": arranged.target_key,
                "measures": len(arranged.measures),
                "events_count": len(playback_events),
                "accompaniment_mode": arranged.accompaniment_mode,
                "musicxml_kb": round(len(musicxml.encode("utf-8")) / 1024.0, 1),
            },
            details=[
                f"原调 {format_key_cn(canonical.original_key)} → 当前演奏调 {format_key_cn(arranged.target_key)}",
                f"生成音乐会级双声部力度层次与踏板延音 · 共 {len(playback_events)} 音符事件",
            ],
        )
    )

    graph_viz = graph.get_song_graph_viz(
        canonical=canonical,
        arranged=arranged,
        recommendations=recommendations,
        playback_events=playback_events,
        cypher_log=cypher_log,
    )

    used_ids = []
    for m in arranged.measures:
        if m.lh_pattern_id not in used_ids:
            used_ids.append(m.lh_pattern_id)
    patterns_used = [patterns_map[pid] for pid in used_ids if pid in patterns_map]

    measures_summary = _build_measures_summary(canonical, arranged, patterns_map)
    fidelity_pct = compute_melody_fidelity(canonical, arranged)
    has_orig_lh = any(bool(m.lh_notes) for m in arranged.measures)
    can_gen_full = (
        canonical.is_preview
        and store.get_audio_source(canonical.song_id) is not None
        and canonical.total_audio_duration_sec > canonical.duration_sec + 3.0
    )

    prof_trace = next((t for t in final_traces if t.step_id == "piano_professor"), None)
    return AnalyzeResponse(
        song_id=canonical.song_id,
        title=canonical.title,
        original_key=canonical.original_key,
        target_key=arranged.target_key,
        bpm=arranged.bpm,
        difficulty=arranged.difficulty,
        musicxml=musicxml,
        playback_events=playback_events,
        key_recommendations=recommendations,
        graph_viz=graph_viz,
        agent_trace=final_traces,
        patterns_used=patterns_used,
        measures_summary=measures_summary,
        waveform_peaks=canonical.waveform_peaks,
        chroma_energy=canonical.chroma_energy,
        critic_passed=arranged.critic_passed,
        critic_notes=arranged.critic_notes,
        professor_summary=prof_trace.summary if prof_trace else "",
        professor_fixes=prof_trace.details if prof_trace else arranged.critic_notes,
        melody_fidelity_pct=fidelity_pct,
        transcription_engine=canonical.source_mode,
        accompaniment_mode=arranged.accompaniment_mode,
        has_original_lh=has_orig_lh,
        is_preview=canonical.is_preview,
        can_generate_full=can_gen_full,
        analyzed_duration_sec=canonical.duration_sec,
        total_audio_duration_sec=canonical.total_audio_duration_sec or canonical.duration_sec,
    )


def _execute_audio_analysis_sync(
    persisted_audio_path: Path,
    song_id: str,
    orig_filename: str,
    difficulty: int,
    target_key: Optional[str],
    engine: str,
    use_demucs: bool,
    accompaniment_mode: str,
    full_song: bool,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> AnalyzeResponse:
    settings = get_settings()
    graph = get_music_graph()
    store = get_song_store()

    engine_label = (
        "ByteDance High-Res Piano" if engine == "bytedance_piano" else "Basic Pitch ONNX"
    )
    scope_label = "全曲完整分析" if full_song else f"快速预览（前 {settings.max_audio_seconds}s）"

    if on_progress:
        on_progress({
            "stage": "melody_extractor",
            "status": "running",
            "title": f"Melody Extractor · {engine_label}",
            "detail": f"正在聆听原曲并提取清晰歌唱主旋律：{orig_filename}（{scope_label} · 24大小调定调与节拍对齐）...",
        })

    work_dir = Path(tempfile.mkdtemp(prefix="aimusic2piano_work_"))
    try:
        t_audio = time.perf_counter()
        work_src = work_dir / persisted_audio_path.name
        shutil.copy2(str(persisted_audio_path), str(work_src))

        max_secs = None if full_song else settings.max_audio_seconds
        wav_path, waveform_peaks, chroma_energy, analyzed_sec, total_sec = preprocess_audio(
            work_src, max_seconds=max_secs
        )
        mel_notes, acc_notes, actual_engine, audio_notes = transcribe_audio_to_notes(
            wav_path, engine=engine, use_demucs=use_demucs
        )
        max_bars = None if full_song else 20
        raw_measures, detected_key, bpm, raw_note_count = audio_notes_to_raw_measures(
            wav_path, mel_notes, acc_notes, max_measures=max_bars
        )
        audio_ms = int((time.perf_counter() - t_audio) * 1000)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    is_preview = (not full_song) and (total_sec > analyzed_sec + 3.0)

    melody_trace = AgentStepTrace(
        step_id="melody_extractor",
        agent_name=f"Melody Extractor ({'ByteDance High-Res' if 'bytedance' in actual_engine else 'Basic Pitch ONNX'})",
        role="聆听原曲 · 歌唱主旋律提取 · 大小调与节拍识别",
        status="done",
        duration_ms=audio_ms,
        summary=f"{'全曲' if not is_preview else '预览'} {analyzed_sec:.0f}s/{total_sec:.0f}s · 识别调性 {format_key_cn(detected_key)} · {bpm} BPM · {len(raw_measures)} 小节主旋律",
        metrics={
            "engine": actual_engine,
            "analyzed_sec": analyzed_sec,
            "total_sec": total_sec,
            "raw_notes": raw_note_count,
            "detected_key": detected_key,
            "bpm": bpm,
            "measures": len(raw_measures),
        },
        details=audio_notes + [
            f"声学和声参考：{' → '.join(m.detected_chord for m in raw_measures[:8])}"
        ],
    )

    title = Path(orig_filename).stem.replace("_", " ").replace("-", " ").strip()[:48] or "AI Music Track"

    canonical, trace_harm = run_harmony_composer_agent(
        song_id=song_id,
        title=title,
        raw_measures=raw_measures,
        original_key=detected_key,
        bpm=bpm,
        waveform_peaks=waveform_peaks,
        chroma_energy=chroma_energy,
        duration_sec=analyzed_sec,
        total_audio_duration_sec=total_sec,
        is_preview=is_preview,
        source_mode=actual_engine,
        on_progress=on_progress,
    )
    base_traces = [melody_trace, trace_harm]
    store.save_canonical(canonical, base_traces)

    arranged, full_traces, cypher_log, recommendations = run_arrangement_pipeline(
        canonical=canonical,
        difficulty=difficulty,
        target_key=target_key,
        graph=graph,
        accompaniment_mode=accompaniment_mode,
        prior_traces=base_traces,
        on_progress=on_progress,
    )
    store.save_arranged(song_id, arranged, full_traces, cypher_log)

    return _build_analyze_response(
        canonical=canonical,
        arranged=arranged,
        traces=full_traces,
        cypher_log=cypher_log,
        recommendations=recommendations,
        on_progress=on_progress,
    )


def _execute_demo_load_sync(
    song_id: str,
    difficulty: int,
    target_key: Optional[str],
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> AnalyzeResponse:
    store = get_song_store()
    graph = get_music_graph()
    canonical = store.get_canonical(song_id)
    if canonical is None:
        raise HTTPException(status_code=404, detail=f"Demo song '{song_id}' not found")

    if on_progress:
        on_progress({
            "stage": "melody_extractor",
            "status": "running",
            "title": "Melody Extractor · 读取预置曲目主旋律",
            "detail": f"已加载《{canonical.title}》主旋律（{format_key_cn(canonical.original_key)} · {canonical.bpm} BPM · {len(canonical.measures)} 小节）...",
        })
        time.sleep(0.35)
        on_progress({
            "stage": "harmony_composer",
            "status": "running",
            "title": "Harmony Composer · 构思钢琴和声进行",
            "detail": f"正在围绕主旋律构建 {format_key_cn(canonical.original_key)} 钢琴和声走向与段落结构...",
        })
        time.sleep(0.35)

    base_traces = [
        AgentStepTrace(
            step_id="melody_extractor",
            agent_name="Melody Extractor (Demo Cache)",
            role="主旋律读取 · 调性识别 · 节拍锁定",
            status="done",
            duration_ms=22,
            summary=f"加载示范曲《{canonical.title}》主旋律（{format_key_cn(canonical.original_key)} · {canonical.bpm} BPM）",
            metrics={"mode": canonical.source_mode, "detected_key": canonical.original_key, "bpm": canonical.bpm},
            details=[f"调性与速度：{format_key_cn(canonical.original_key)} · {canonical.bpm} BPM · {len(canonical.measures)} 小节"],
        ),
        AgentStepTrace(
            step_id="harmony_composer",
            agent_name="Harmony Composer Agent",
            role="和声进行构思 · 段落标注 · 旋律精洗",
            status="done",
            duration_ms=28,
            summary=f"已围绕主旋律定型 {len(canonical.measures)} 小节钢琴和声（{' → '.join(m.chord for m in canonical.measures[:6])}）",
            metrics={"original_key": canonical.original_key, "measures": len(canonical.measures)},
            details=[f"和声骨架：{' → '.join(m.chord for m in canonical.measures)}"],
        ),
    ]
    store.save_canonical(canonical, base_traces)

    arranged, full_traces, cypher_log, recommendations = run_arrangement_pipeline(
        canonical=canonical,
        difficulty=difficulty,
        target_key=target_key,
        graph=graph,
        accompaniment_mode="neo4j_pattern",
        prior_traces=base_traces,
        on_progress=on_progress,
    )
    store.save_arranged(song_id, arranged, full_traces, cypher_log)

    return _build_analyze_response(
        canonical=canonical,
        arranged=arranged,
        traces=full_traces,
        cypher_log=cypher_log,
        recommendations=recommendations,
        on_progress=on_progress,
    )


async def _run_in_thread_with_sse(worker_fn: Callable[[Callable[[Dict[str, Any]], None]], AnalyzeResponse]) -> AsyncGenerator[str, None]:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()

    def push(evt: Dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, {"event": "progress", "data": evt})

    def runner() -> None:
        try:
            result = worker_fn(push)
            loop.call_soon_threadsafe(queue.put_nowait, {"event": "complete", "data": result.model_dump()})
        except Exception as exc:
            logger.exception("SSE pipeline error")
            loop.call_soon_threadsafe(queue.put_nowait, {"event": "error", "data": {"message": str(exc)}})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, {"event": "__done__", "data": None})

    fut = loop.run_in_executor(None, runner)
    while True:
        item = await queue.get()
        if item["event"] == "__done__":
            break
        payload = json.dumps(item["data"], ensure_ascii=False)
        yield f"event: {item['event']}\ndata: {payload}\n\n"
    await fut


# ==================== ROUTES ====================


@app.get("/", response_class=HTMLResponse)
def serve_frontend() -> FileResponse:
    index_path = ROOT_DIR / "frontend" / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return FileResponse(str(index_path), media_type="text/html")


@app.get("/slides", response_class=HTMLResponse)
def serve_slides() -> FileResponse:
    slides_path = ROOT_DIR / "frontend" / "slides.html"
    if not slides_path.exists():
        raise HTTPException(status_code=404, detail="frontend/slides.html not found")
    return FileResponse(str(slides_path), media_type="text/html")


@app.get("/assets/{filename}")
def serve_asset(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    asset_path = ROOT_DIR / "frontend" / "assets" / safe_name
    if not asset_path.exists() or not asset_path.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(str(asset_path))


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    settings = get_settings()
    graph = get_music_graph()
    if not graph.connected:
        graph.reconnect()
    return {
        "status": "ok",
        "service": "AI Music to Piano",
        "llm_provider": settings.llm_provider_label,
        "llm_model": settings.llm_model,
        "bytedance_piano_ready": is_bytedance_available(),
        "neo4j_connected": graph.connected,
        "neo4j_stats": graph.get_db_stats(),
        "enable_demucs": settings.enable_demucs,
    }


@app.get("/api/demos")
def list_demos() -> List[Dict[str, str]]:
    return get_song_store().demos_meta


@app.post("/api/demos/{song_id}/load", response_model=AnalyzeResponse)
def load_demo(song_id: str, difficulty: int = 2, target_key: Optional[str] = None) -> AnalyzeResponse:
    if difficulty not in (1, 2, 3):
        raise HTTPException(status_code=400, detail="difficulty must be 1, 2, or 3")
    return _execute_demo_load_sync(song_id, difficulty, target_key)


@app.post("/api/demos/{song_id}/stream")
async def load_demo_stream(song_id: str, difficulty: int = 2, target_key: Optional[str] = None) -> StreamingResponse:
    if difficulty not in (1, 2, 3):
        raise HTTPException(status_code=400, detail="difficulty must be 1, 2, or 3")

    def worker(cb: Callable[[Dict[str, Any]], None]) -> AnalyzeResponse:
        return _execute_demo_load_sync(song_id, difficulty, target_key, on_progress=cb)

    return StreamingResponse(_run_in_thread_with_sse(worker), media_type="text/event-stream")


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_audio(
    file: UploadFile = File(...),
    difficulty: int = Form(2),
    target_key: Optional[str] = Form(None),
    engine: str = Form("bytedance_piano"),
    use_demucs: bool = Form(False),
    accompaniment_mode: str = Form("neo4j_pattern"),
    full_song: bool = Form(False),
) -> AnalyzeResponse:
    if difficulty not in (1, 2, 3):
        raise HTTPException(status_code=400, detail="difficulty must be 1, 2, or 3")

    song_id = f"song_{uuid.uuid4().hex[:8]}"
    suffix = Path(file.filename or "upload.mp3").suffix or ".mp3"
    persisted_path = AUDIO_CACHE_DIR / f"{song_id}_src{suffix}"
    with persisted_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    orig_name = file.filename or "AI Music Track"
    get_song_store().save_audio_source(song_id, persisted_path, orig_name, engine, use_demucs)

    return await asyncio.to_thread(
        _execute_audio_analysis_sync,
        persisted_path,
        song_id,
        orig_name,
        difficulty,
        target_key or None,
        engine,
        use_demucs,
        accompaniment_mode,
        full_song,
        None,
    )


@app.post("/api/analyze/stream")
async def analyze_audio_stream(
    file: UploadFile = File(...),
    difficulty: int = Form(2),
    target_key: Optional[str] = Form(None),
    engine: str = Form("bytedance_piano"),
    use_demucs: bool = Form(False),
    accompaniment_mode: str = Form("neo4j_pattern"),
    full_song: bool = Form(False),
) -> StreamingResponse:
    if difficulty not in (1, 2, 3):
        raise HTTPException(status_code=400, detail="difficulty must be 1, 2, or 3")

    song_id = f"song_{uuid.uuid4().hex[:8]}"
    suffix = Path(file.filename or "upload.mp3").suffix or ".mp3"
    persisted_path = AUDIO_CACHE_DIR / f"{song_id}_src{suffix}"
    with persisted_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    orig_name = file.filename or "AI Music Track"
    get_song_store().save_audio_source(song_id, persisted_path, orig_name, engine, use_demucs)

    def worker(cb: Callable[[Dict[str, Any]], None]) -> AnalyzeResponse:
        return _execute_audio_analysis_sync(
            persisted_path,
            song_id,
            orig_name,
            difficulty,
            target_key or None,
            engine,
            use_demucs,
            accompaniment_mode,
            full_song,
            on_progress=cb,
        )

    return StreamingResponse(_run_in_thread_with_sse(worker), media_type="text/event-stream")


@app.post("/api/songs/{song_id}/full/stream")
async def generate_full_song_stream(song_id: str, req: FullSongRequest) -> StreamingResponse:
    """One-Click upgrade from 45s Preview to Full-Song Re-Composed Piano Sheet Music."""
    store = get_song_store()
    src_info = store.get_audio_source(song_id)
    if src_info is None:
        raise HTTPException(status_code=404, detail="Original audio file not cached for this song")

    active_arr = store.get_active_arranged(song_id)
    eff_diff = req.difficulty or (active_arr.difficulty if active_arr else 2)
    eff_key = req.target_key or (active_arr.target_key if active_arr else None)
    eff_engine = req.engine or src_info["engine"]
    eff_acc = req.accompaniment_mode or (active_arr.accompaniment_mode if active_arr else "neo4j_pattern")
    use_demucs = src_info["use_demucs"] == "1"

    def worker(cb: Callable[[Dict[str, Any]], None]) -> AnalyzeResponse:
        return _execute_audio_analysis_sync(
            Path(src_info["path"]),
            song_id,
            src_info["filename"],
            eff_diff,
            eff_key,
            eff_engine,
            use_demucs,
            eff_acc,
            True,
            on_progress=cb,
        )

    return StreamingResponse(_run_in_thread_with_sse(worker), media_type="text/event-stream")


@app.post("/api/songs/{song_id}/accompaniment")
def switch_accompaniment_mode(song_id: str, req: AccompanimentModeRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    store = get_song_store()
    graph = get_music_graph()
    canonical = store.get_canonical(song_id)
    arranged = store.get_active_arranged(song_id)
    if canonical is None or arranged is None:
        raise HTTPException(status_code=404, detail="Song not found in session cache")

    has_orig = any(bool(m.lh_notes) for m in arranged.measures)
    if req.accompaniment_mode == "original_lh" and not has_orig:
        raise HTTPException(status_code=400, detail="This song has no recorded original left-hand track")

    updated = arranged.model_copy(update={"accompaniment_mode": req.accompaniment_mode})
    store.arranged_by_key[(song_id, updated.difficulty)] = updated

    patterns_map = graph.get_all_patterns_map()
    musicxml, playback_events = compile_to_musicxml(
        arranged=updated,
        original_key=canonical.original_key,
        target_key=updated.target_key,
        patterns_map=patterns_map,
        title=canonical.title,
    )
    recs, _ = graph.recommend_easier_keys(canonical.original_key)
    cypher_log = store.cypher_logs.get((song_id, updated.difficulty), [])
    graph_viz = graph.get_song_graph_viz(
        canonical=canonical,
        arranged=updated,
        recommendations=recs,
        playback_events=playback_events,
        cypher_log=cypher_log[-6:],
    )
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "song_id": song_id,
        "accompaniment_mode": updated.accompaniment_mode,
        "switch_ms": elapsed_ms,
        "musicxml": musicxml,
        "playback_events": [e.model_dump() for e in playback_events],
        "measures_summary": _build_measures_summary(canonical, updated, patterns_map),
        "graph_viz": graph_viz.model_dump(),
    }


@app.post("/api/songs/{song_id}/transpose")
def transpose_song(song_id: str, req: TransposeRequest, background_tasks: BackgroundTasks) -> Dict[str, Any]:
    t0 = time.perf_counter()
    store = get_song_store()
    graph = get_music_graph()
    canonical = store.get_canonical(song_id)
    arranged = store.get_active_arranged(song_id)
    if canonical is None or arranged is None:
        raise HTTPException(status_code=404, detail="Song not found in session cache")

    new_key = normalize_key_name(req.target_key)
    updated_arranged = arranged.model_copy(update={"target_key": new_key})
    store.arranged_by_key[(song_id, updated_arranged.difficulty)] = updated_arranged
    store.active_target_key[song_id] = new_key

    patterns_map = graph.get_all_patterns_map()
    musicxml, playback_events = compile_to_musicxml(
        arranged=updated_arranged,
        original_key=canonical.original_key,
        target_key=new_key,
        patterns_map=patterns_map,
        title=canonical.title,
    )
    recs, _ = graph.recommend_easier_keys(canonical.original_key)
    background_tasks.add_task(graph.persist_song_arrangement, canonical, updated_arranged)
    cypher_log = store.cypher_logs.get((song_id, updated_arranged.difficulty), []) + [
        f"MATCH (s:Song {{id: '{song_id}'}}), (k:Key {{name: '{new_key}'}}) MERGE (s)-[:ARRANGED_IN_KEY {{role: 'target'}}]->(k)"
    ]

    graph_viz = graph.get_song_graph_viz(
        canonical=canonical,
        arranged=updated_arranged,
        recommendations=recs,
        playback_events=playback_events,
        cypher_log=cypher_log[-6:],
    )
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "song_id": song_id,
        "original_key": canonical.original_key,
        "target_key": new_key,
        "transpose_ms": elapsed_ms,
        "musicxml": musicxml,
        "playback_events": [e.model_dump() for e in playback_events],
        "measures_summary": _build_measures_summary(canonical, updated_arranged, patterns_map),
        "graph_viz": graph_viz.model_dump(),
    }


@app.post("/api/songs/{song_id}/rearrange", response_model=AnalyzeResponse)
def rearrange_song(song_id: str, req: RearrangeRequest) -> AnalyzeResponse:
    store = get_song_store()
    graph = get_music_graph()
    canonical = store.get_canonical(song_id)
    if canonical is None:
        raise HTTPException(status_code=404, detail="Song not found in session cache")

    tgt = req.target_key or store.active_target_key.get(song_id) or canonical.original_key
    prior_traces = store.base_traces.get(song_id, [])
    acc_mode = req.accompaniment_mode or "neo4j_pattern"

    arranged, full_traces, cypher_log, recommendations = run_arrangement_pipeline(
        canonical=canonical,
        difficulty=req.difficulty,
        target_key=tgt,
        graph=graph,
        accompaniment_mode=acc_mode,
        prior_traces=prior_traces,
    )
    store.save_arranged(song_id, arranged, full_traces, cypher_log)
    return _build_analyze_response(canonical, arranged, full_traces, cypher_log, recommendations)


@app.post("/api/songs/{song_id}/rearrange/stream")
async def rearrange_song_stream(song_id: str, req: RearrangeRequest) -> StreamingResponse:
    store = get_song_store()
    graph = get_music_graph()
    canonical = store.get_canonical(song_id)
    if canonical is None:
        raise HTTPException(status_code=404, detail="Song not found in session cache")

    tgt = req.target_key or store.active_target_key.get(song_id) or canonical.original_key
    prior_traces = store.base_traces.get(song_id, [])
    acc_mode = req.accompaniment_mode or "neo4j_pattern"

    def worker(cb: Callable[[Dict[str, Any]], None]) -> AnalyzeResponse:
        # Briefly replay Melody + Harmony confirmation so the 5-Agent theater looks continuous on re-compose!
        cb({
            "stage": "melody_extractor",
            "status": "running",
            "title": "Melody Extractor · 复用已提取主旋律",
            "detail": f"锁定《{canonical.title}》主旋律线（{len(canonical.measures)} 小节）...",
        })
        time.sleep(0.28)
        cb({
            "stage": "harmony_composer",
            "status": "running",
            "title": "Harmony Composer · 同步目标调和声骨架",
            "detail": f"正在准备 {format_key_cn(tgt)} 和声与【{TIER_LABELS_CN[req.difficulty]}】编曲结构...",
        })
        time.sleep(0.28)

        arranged, full_traces, cypher_log, recommendations = run_arrangement_pipeline(
            canonical=canonical,
            difficulty=req.difficulty,
            target_key=tgt,
            graph=graph,
            accompaniment_mode=acc_mode,
            prior_traces=prior_traces,
            on_progress=cb,
        )
        store.save_arranged(song_id, arranged, full_traces, cypher_log)
        return _build_analyze_response(
            canonical, arranged, full_traces, cypher_log, recommendations, on_progress=cb
        )

    return StreamingResponse(_run_in_thread_with_sse(worker), media_type="text/event-stream")


@app.get("/api/songs/{song_id}/export/{fmt}")
def export_score(song_id: str, fmt: str) -> Response:
    store = get_song_store()
    graph = get_music_graph()
    canonical = store.get_canonical(song_id)
    arranged = store.get_active_arranged(song_id)
    if canonical is None or arranged is None:
        raise HTTPException(status_code=404, detail="Song not found in session cache")

    patterns_map = graph.get_all_patterns_map()
    safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in canonical.title).strip("_") or song_id
    fname_base = f"AIMusicToPiano_{safe_name}_Tier{arranged.difficulty}_{arranged.target_key}"

    if fmt.lower() in ("musicxml", "xml"):
        xml_str, _ = compile_to_musicxml(
            arranged=arranged,
            original_key=canonical.original_key,
            target_key=arranged.target_key,
            patterns_map=patterns_map,
            title=canonical.title,
        )
        return Response(
            content=xml_str.encode("utf-8"),
            media_type="application/vnd.recordare.musicxml+xml",
            headers={"Content-Disposition": f'attachment; filename="{fname_base}.musicxml"'},
        )
    elif fmt.lower() in ("midi", "mid"):
        mid_bytes = export_to_midi_bytes(
            arranged=arranged,
            original_key=canonical.original_key,
            target_key=arranged.target_key,
            patterns_map=patterns_map,
            title=canonical.title,
        )
        return Response(
            content=mid_bytes,
            media_type="audio/midi",
            headers={"Content-Disposition": f'attachment; filename="{fname_base}.mid"'},
        )
    raise HTTPException(status_code=400, detail="Format must be 'musicxml' or 'midi'")


@app.get("/api/graph/overview")
def graph_overview() -> Dict[str, Any]:
    graph = get_music_graph()
    return {
        "stats": graph.get_db_stats(),
        "patterns": list(graph.get_all_patterns_map().values()),
    }
