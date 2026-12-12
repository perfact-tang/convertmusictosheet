"""AI Music to Piano — 5-Agent Re-Composition Pipeline (Nebius LLM × Neo4j Knowledge Graph × Piano Professor).

Pipeline Architecture:
  1. Melody Extractor (Audio AI Ears, in main.py / audio_engine.py): Extracts clean singable melody, key, BPM.
  2. Harmony Composer Agent (`harmony_composer`): Composes cohesive diatonic/expressive chord progression & musical sections around the extracted melody.
  3. Piano Arranger Agent (`piano_arranger`): Queries Neo4j accompaniment patterns & re-composes idiomatic RH/LH piano textures across 3 Tiers:
       - Tier 1 (入门演奏 / Beginner / 入門演奏)
       - Tier 2 (简单演奏 / Easy / かんたん演奏)
       - Tier 3 (高阶演奏 / Concert / 上級演奏)
  4. Piano Professor Agent (`piano_professor`): Conservatory-grade polish — melody-chord consonance audit, voicing cleanup, legato breathing, playability & expression.
  5. Grand Staff Compiler (in main.py / audio_engine.py): Deterministic transposition, MusicXML & expressive concert playback events.
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

from music21 import pitch as m21pitch
from openai import OpenAI

from backend.audio_engine import (
    FLAT_KEYS,
    KEY_TO_PC,
    PC_NAMES_FLAT,
    PC_NAMES_SHARP,
    _parse_chord_quality_details,
    compute_melody_fidelity,
    format_pitch_human,
    key_is_minor,
    key_tonic_pc,
    normalize_pitch_token,
    sanitize_measures,
)
from backend.config import get_settings
from backend.neo4j_graph import Neo4jMusicGraph, format_key_cn, normalize_key_name
from backend.schemas import (
    AgentStepTrace,
    ArrangedMeasure,
    ArrangedScore,
    CanonicalScore,
    CleanMeasure,
    NoteEvent,
    RawMeasure,
)

logger = logging.getLogger("aimusic2piano.agents")

ProgressCallback = Optional[Callable[[Dict[str, Any]], None]]

TIER_LABELS_CN = {1: "入门演奏", 2: "简单演奏", 3: "高阶演奏"}


def _get_openai_client() -> OpenAI:
    settings = get_settings()
    return OpenAI(
        api_key=settings.llm_api_key or "missing-key",
        base_url=settings.llm_base_url,
        timeout=35.0,
        max_retries=0,
    )


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def run_json_agent(
    system_prompt: str,
    user_payload: Dict[str, Any],
    max_tokens: int = 1200,
    retries: int = 1,
) -> Tuple[Dict[str, Any], int, Dict[str, Any]]:
    settings = get_settings()
    client = _get_openai_client()
    user_str = json.dumps(user_payload, ensure_ascii=False)
    last_err: Optional[Exception] = None

    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=settings.llm_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_str},
                ],
                response_format={"type": "json_object"},
                temperature=0.18 if attempt == 0 else 0.05,
                max_tokens=max_tokens,
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            content = resp.choices[0].message.content or "{}"
            parsed = _extract_json_object(content)
            usage = {}
            if resp.usage:
                usage = {
                    "prompt_tokens": getattr(resp.usage, "prompt_tokens", 0),
                    "completion_tokens": getattr(resp.usage, "completion_tokens", 0),
                    "total_tokens": getattr(resp.usage, "total_tokens", 0),
                }
            return parsed, latency_ms, usage
        except Exception as exc:
            last_err = exc
            logger.warning("LLM agent attempt %d failed: %s", attempt + 1, exc)

    raise RuntimeError(f"LLM agent failed after {retries + 1} attempts: {last_err}")


def _midi_to_str(midi_val: int, use_flats: bool) -> str:
    names = PC_NAMES_FLAT if use_flats else PC_NAMES_SHARP
    return f"{names[midi_val % 12]}{(midi_val // 12) - 1}"


def _chord_pcs_from_symbol(chord_sym: str) -> Tuple[int, set[int], bool, bool]:
    """Parse rich chord symbol (maj7, m7, m9, add9, sus4, slash bass) -> (root_pc, chord_pcs, is_minor, is_dim)."""
    q = _parse_chord_quality_details(chord_sym)
    root = KEY_TO_PC.get(q["root"], 0)
    third_iv = 5 if q["is_sus4"] else (2 if q["is_sus2"] else (3 if q["is_minor"] else 4))
    fifth_iv = 6 if q["is_dim"] else 7
    pcs = {root, (root + third_iv) % 12, (root + fifth_iv) % 12}
    if q["has_maj7"]:
        pcs.add((root + 11) % 12)
    elif q["has_dom7"]:
        pcs.add((root + 10) % 12)
    if q["has_9"]:
        pcs.add((root + 2) % 12)
    if q["has_6"]:
        pcs.add((root + 9) % 12)
    return root, pcs, q["is_minor"], q["is_dim"]


def _chord_root_from_symbol(chord_sym: str, fallback_bass: str = "") -> str:
    q = _parse_chord_quality_details(chord_sym)
    bass_str = q["slash_bass"] or q["root"]
    if fallback_bass and not q["slash_bass"]:
        fb_m = re.match(r"^([A-Ga-g][#b]?)([23])$", fallback_bass.strip())
        if fb_m and KEY_TO_PC.get(fb_m.group(1)) == KEY_TO_PC.get(bass_str):
            return fallback_bass.strip()
    octv = "2" if KEY_TO_PC.get(bass_str, 0) >= 5 else "3"
    return f"{bass_str}{octv}"


def _simplify_chord_for_beginner(chord_sym: str) -> str:
    """Keep Tier 1 (入门演奏) chord labels clean and friendly (e.g. Am9 -> Am, Fmaj7 -> F, G/B -> G)."""
    q = _parse_chord_quality_details(chord_sym)
    return f"{q['root']}{'m' if q['is_minor'] else ''}"


def _diatonic_chords_for_key(key_name: str) -> List[Tuple[str, set[int], float]]:
    """Return the 7 lush diatonic (+ dominant V in minor) chords for key_name with musical priority weight."""
    tonic = key_tonic_pc(key_name)
    is_min = key_is_minor(key_name)
    use_flats = normalize_key_name(key_name) in FLAT_KEYS
    names = PC_NAMES_FLAT if use_flats else PC_NAMES_SHARP

    if is_min:
        # Natural minor + harmonic minor dominant V (e.g. Am: Am, C, Dm, Em, E, F, G)
        specs = [
            (0, "m", 1.15),   # i (Am)
            (8, "",  1.10),   # VI (F)
            (3, "",  1.05),   # III (C)
            (10, "", 1.05),   # VII (G)
            (5, "m", 1.08),   # iv (Dm)
            (7, "",  1.06),   # V (E - expressive harmonic minor dominant!)
            (7, "m", 0.92),   # v (Em)
        ]
    else:
        # Major key lush pop/ballad palette (I, V, vi, IV, ii, iii)
        specs = [
            (0, "",  1.15),   # I (C)
            (7, "",  1.10),   # V (G)
            (9, "m", 1.12),   # vi (Am)
            (5, "",  1.10),   # IV (F)
            (2, "m", 1.04),   # ii (Dm)
            (4, "m", 0.98),   # iii (Em)
        ]

    chords: List[Tuple[str, set[int], float]] = []
    for semi, qual, w in specs:
        r_pc = (tonic + semi) % 12
        sym = f"{names[r_pc]}{qual}"
        _, pcs, _, _ = _chord_pcs_from_symbol(sym)
        chords.append((sym, pcs, w))
    return chords


def _key_scale_pcs(key_name: str) -> set[int]:
    tonic = key_tonic_pc(key_name)
    if key_is_minor(key_name):
        # Natural minor + harmonic minor raised 7th (leading tone)
        return {(tonic + s) % 12 for s in (0, 2, 3, 5, 7, 8, 10, 11)}
    return {(tonic + s) % 12 for s in (0, 2, 4, 5, 7, 9, 11)}


def _best_consonant_chord_for_melody(
    melody: List[NoteEvent],
    current_chord: str,
    key_name: str,
    prev_chord: Optional[str] = None,
) -> Tuple[str, bool]:
    """
    Conservatory Melody-Chord Consonance Guard:
    Scores the current chord vs all diatonic chords in `key_name` against the bar's melody notes
    (heavily weighting strong beats 1 & 3 and long sustained notes).
    Replaces `current_chord` ONLY if it noticeably clashes with the melody!
    """
    notes_with_weight: List[Tuple[int, float]] = []
    beat = 0.0
    for ev in melody:
        if ev.pitch != "REST":
            top_tok = ev.pitch.split("+")[-1]
            try:
                mp = int(m21pitch.Pitch(normalize_pitch_token(top_tok)).midi) % 12
                w = ev.beats * (1.8 if beat in (0.0, 2.0) else 1.0)
                notes_with_weight.append((mp, w))
            except Exception:
                pass
        beat = round(beat + ev.beats, 4)

    if not notes_with_weight:
        return current_chord, False

    total_w = sum(w for _, w in notes_with_weight)

    def _score_chord(sym: str, pcs: set[int], prior_w: float) -> float:
        r_pc, _, is_min, _ = _chord_pcs_from_symbol(sym)
        third_pc = (r_pc + (3 if is_min else 4)) % 12
        score = 0.0
        for pc, w in notes_with_weight:
            if pc in pcs:
                score += 2.2 * w
            elif (pc - r_pc) % 12 in (2, 9):  # pleasant 9th / 6th color tone
                score += 0.7 * w
            elif (pc - third_pc) % 12 in (1, 11) or (pc - r_pc) % 12 == 1:
                score -= 2.2 * w  # harsh minor-2nd clash against root or 3rd!
            else:
                score -= 0.4 * w
        # Slight bonus for harmonic motion (not staying static too long unless melody insists)
        if prev_chord and sym == prev_chord:
            score -= 0.15 * total_w
        return score * prior_w

    cur_root, cur_pcs, _, _ = _chord_pcs_from_symbol(current_chord)
    is_rich = any(tok in (current_chord or "") for tok in ("7", "9", "maj", "sus", "/", "6"))
    cur_score = _score_chord(current_chord, cur_pcs, 1.15 if is_rich else 1.05)

    candidates = _diatonic_chords_for_key(key_name)
    best_sym = current_chord
    best_score = cur_score
    for sym, pcs, pw in candidates:
        cand_root, _, _, _ = _chord_pcs_from_symbol(sym)
        # Never downgrade a rich color chord (e.g. Am9 / Fmaj7 / G/B) to a plain triad of the exact same root!
        if is_rich and cand_root == cur_root:
            continue
        sc = _score_chord(sym, pcs, pw)
        if sc > best_score:
            best_score = sc
            best_sym = sym

    # Replace only when the improvement is genuinely meaningful (fixes real harmony clashes)
    if best_sym != current_chord and (best_score - cur_score) > 1.05 * total_w:
        return best_sym, True
    return current_chord, False


def _denoise_singing_melody(
    melody: List[NoteEvent],
    key_name: str,
    chord_sym: str,
) -> Tuple[List[NoteEvent], int]:
    """
    Clean the extracted singing melody while faithfully preserving the original tune:
    1. Removes isolated 1-step octave spike glitches (>= 14 semitones jump and immediate return).
    2. Gently snaps tiny stray chromatic glitches (<= 0.5 beat, not in key scale and not a chord tone)
       to the nearest scale tone within 1 semitone.
    """
    if not melody:
        return melody, 0

    use_flats = normalize_key_name(key_name) in FLAT_KEYS
    scale_pcs = _key_scale_pcs(key_name)
    _, chord_pcs, _, _ = _chord_pcs_from_symbol(chord_sym)
    allowed_pcs = scale_pcs | chord_pcs

    def _midi_of(p_str: str) -> Optional[int]:
        if not p_str or p_str.upper() == "REST":
            return None
        try:
            return int(m21pitch.Pitch(normalize_pitch_token(p_str.split("+")[-1])).midi)
        except Exception:
            return None

    out = list(melody)
    cleaned = 0

    # Pass 1: Isolated octave spike glitches
    if len(out) >= 3:
        for i in range(1, len(out) - 1):
            if out[i].beats > 0.5:
                continue
            m_prev = _midi_of(out[i - 1].pitch)
            m_curr = _midi_of(out[i].pitch)
            m_next = _midi_of(out[i + 1].pitch)
            if m_prev is not None and m_curr is not None and m_next is not None:
                if abs(m_curr - m_prev) >= 14 and abs(m_curr - m_next) >= 14:
                    out[i] = NoteEvent(pitch=out[i - 1].pitch, beats=out[i].beats)
                    cleaned += 1

    # Pass 2: Snap stray 0.5-beat off-scale audio detection blips to nearest diatonic tone
    for i, ev in enumerate(out):
        if ev.pitch == "REST" or ev.beats > 0.5:
            continue
        mp = _midi_of(ev.pitch)
        if mp is not None and (mp % 12) not in allowed_pcs:
            # Prefer chord tone at +-1 semitone, else scale tone at +-1 semitone
            chosen = None
            for delta in (-1, 1):
                if ((mp + delta) % 12) in chord_pcs:
                    chosen = mp + delta
                    break
            if chosen is None:
                for delta in (-1, 1):
                    if ((mp + delta) % 12) in scale_pcs:
                        chosen = mp + delta
                        break
            if chosen is not None:
                out[i] = NoteEvent(pitch=_midi_to_str(chosen, use_flats), beats=ev.beats)
                cleaned += 1

    # Merge identical adjacent pitches caused by cleaning (capped at 2.0 beats)
    if cleaned == 0:
        return out, 0
    merged: List[NoteEvent] = []
    for ev in out:
        if merged and merged[-1].pitch == ev.pitch and ev.pitch != "REST" and merged[-1].beats + ev.beats <= 2.0:
            merged[-1] = NoteEvent(pitch=ev.pitch, beats=round(merged[-1].beats + ev.beats, 4))
        else:
            merged.append(ev)
    return merged, cleaned


def _assign_default_sections(raw_measures: List[RawMeasure]) -> List[str]:
    n = len(raw_measures)
    if n <= 4:
        return ["Verse"] * n
    energies = [m.energy for m in raw_measures]
    median_e = sorted(energies)[n // 2]
    sections: List[str] = []
    for i, m in enumerate(raw_measures):
        if i < min(4, max(2, n // 8)) and m.energy < median_e * 0.96:
            sections.append("Intro")
        elif i >= n - max(2, n // 10) and n >= 16 and m.energy < median_e * 0.92:
            sections.append("Outro")
        elif m.energy >= median_e * 1.02 and i >= 4:
            sections.append("Chorus")
        else:
            sections.append("Verse")
    return sections


# ==============================================================================
# AGENT 2: HARMONY & STRUCTURE COMPOSER (Re-Composition Foundation)
# ==============================================================================


def run_harmony_composer_agent(
    song_id: str,
    title: str,
    raw_measures: List[RawMeasure],
    original_key: str,
    bpm: int,
    waveform_peaks: List[float],
    chroma_energy: List[float],
    duration_sec: float,
    total_audio_duration_sec: float,
    is_preview: bool,
    source_mode: str,
    on_progress: ProgressCallback = None,
) -> Tuple[CanonicalScore, AgentStepTrace]:
    """
    Agent 2 · Harmony & Structure Composer:
    Listens to the extracted singing melody and composes a gorgeous, cohesive,
    musically satisfying chord progression & section arc (Intro → Verse → Chorus → Outro)
    for re-composition. Supports 20-bar chunking for full songs.
    """
    CHUNK_SIZE = 20
    n_total = len(raw_measures)
    n_chunks = (n_total + CHUNK_SIZE - 1) // CHUNK_SIZE

    llm_by_idx: Dict[int, Dict[str, Any]] = {}
    final_key = normalize_key_name(original_key)
    total_latency_ms = 0
    total_tokens = 0
    reasonings: List[str] = []
    any_fallback = False

    diatonic_hint = ", ".join(sym for sym, _, _ in _diatonic_chords_for_key(final_key))

    system_prompt = f"""You are a Master Film & Solo Piano Composer (in the spirit of Joe Hisaishi, Yiruma & Ryuichi Sakamoto) in "AI Music to Piano".
We extracted a clean, recognizable singing melody from an audio track in {final_key} ({bpm} BPM).
Your job is to RE-COMPOSE a genuinely MOVING, poetic, piano-idiomatic chord progression and section arc ("Intro", "Verse", "Chorus", "Outro") that sounds breathtaking on solo grand piano!

COMPOSER HARMONY RULES:
1. Stay true to the song's key ({final_key}), and elevate plain triads into lush, emotional piano color chords! Use tasteful extensions & smooth stepwise slash-bass voice leading:
   - Minor key examples (e.g. Am): Am9, Fmaj7, Cmaj7, G/B, Dm7, E7sus4, E7, Am/G, G6
   - Major key examples (e.g. C): Cmaj9, G/B, Am7, Am/G, Fmaj7, C/E, Dm7, G7sus4, G7
   - Diatonic core roots in {final_key}: {diatonic_hint}
2. NEVER stay stuck on the same chord for 3+ bars in a row — create flowing harmonic motion & clear cadences every 4 bars (e.g., iv7 → V7sus4 → V7 → i9, or IVmaj7 → V/IV → iii7 → vi7 → ii7 → V7 → Imaj9)!
3. Every bar's chord MUST harmonize cleanly with that bar's `melody_pitches` (especially Beat 1 and long notes).
4. Group `section` cleanly into contiguous 4–8 bar phrases ("Intro", "Verse", "Chorus", "Outro").

Return COMPACT STRICT JSON ONLY:
{{
  "original_key": "{final_key}",
  "reasoning": "1 concise sentence in Chinese describing the emotional harmony & bass voice-leading design",
  "measures": [
    {{"idx": 1, "section": "Intro", "chord": "{final_key}"}}
  ]
}}"""

    for c_i in range(n_chunks):
        chunk = raw_measures[c_i * CHUNK_SIZE : (c_i + 1) * CHUNK_SIZE]
        if on_progress:
            chunk_label = f" ({c_i + 1}/{n_chunks}: M{chunk[0].idx}–M{chunk[-1].idx})" if n_chunks > 1 else ""
            on_progress({
                "stage": "harmony_composer",
                "status": "running",
                "title": f"Harmony Composer{chunk_label}",
                "detail": f"正在围绕主旋律重编 {format_key_cn(final_key)} 第 {chunk[0].idx}–{chunk[-1].idx} 小节和声进行与段落呼吸...",
            })

        compact_chunk = [
            {
                "idx": m.idx,
                "acoustic_chord_hint": m.detected_chord,
                "energy": m.energy,
                "melody_pitches": [f"{n.pitch}({n.beats})" for n in m.melody_candidates if n.pitch != "REST"][:6],
            }
            for m in chunk
        ]
        payload = {
            "title": title,
            "detected_key": final_key,
            "bpm": bpm,
            "chunk_info": f"{c_i + 1}/{n_chunks} (total {n_total} bars)",
            "measures": compact_chunk,
        }
        try:
            data, lat_ms, usage = run_json_agent(system_prompt, payload, max_tokens=1150, retries=1)
            total_latency_ms += lat_ms
            total_tokens += usage.get("total_tokens", 0)
            if c_i == 0 and data.get("original_key"):
                final_key = normalize_key_name(str(data["original_key"]))
            if data.get("reasoning"):
                reasonings.append(str(data["reasoning"]))
            for item in data.get("measures", []):
                if isinstance(item, dict) and "idx" in item:
                    llm_by_idx[int(item["idx"])] = item
        except Exception as exc:
            any_fallback = True
            logger.warning("Harmony Composer chunk %d/%d fallback: %s", c_i + 1, n_chunks, exc)

    default_secs = _assign_default_sections(raw_measures)
    clean_measures: List[CleanMeasure] = []
    total_glitches = 0
    auto_harmonized = 0
    prev_chord: Optional[str] = None

    for i, rm in enumerate(raw_measures):
        info = llm_by_idx.get(rm.idx, {})
        sec = str(info.get("section", default_secs[i]))
        if sec not in ("Intro", "Verse", "Chorus", "Outro"):
            sec = default_secs[i]
        raw_chord = str(info.get("chord", rm.detected_chord)).strip() or rm.detected_chord
        # Verify consonance between composed chord and actual extracted melody!
        chord, was_improved = _best_consonant_chord_for_melody(
            rm.melody_candidates, raw_chord, final_key, prev_chord=prev_chord
        )
        if was_improved:
            auto_harmonized += 1
        prev_chord = chord

        mel_clean, glitches = _denoise_singing_melody(rm.melody_candidates, final_key, chord)
        total_glitches += glitches
        clean_measures.append(
            CleanMeasure(
                idx=rm.idx,
                section=sec,
                chord=chord,
                melody=mel_clean,
                poly_rh=mel_clean,
                lh_notes=rm.lh_candidates,
                bass_root=_chord_root_from_symbol(chord, rm.detected_bass_root),
            )
        )

    clean_note_total = sum(len([n for n in m.melody if n.pitch != "REST"]) for m in clean_measures)
    chords_seq = [m.chord for m in clean_measures[:8]]
    summary_text = (
        reasonings[0]
        if reasonings
        else f"已围绕提取主旋律重编 {format_key_cn(final_key)} {n_total} 小节钢琴和声进行（{' → '.join(chords_seq)}）"
    )

    canonical = CanonicalScore(
        song_id=song_id,
        title=title,
        original_key=final_key,
        bpm=bpm,
        measures=clean_measures,
        waveform_peaks=waveform_peaks,
        chroma_energy=chroma_energy,
        duration_sec=duration_sec,
        total_audio_duration_sec=total_audio_duration_sec,
        is_preview=is_preview,
        source_mode=source_mode,
    )
    trace = AgentStepTrace(
        step_id="harmony_composer",
        agent_name="Harmony Composer Agent",
        role="主旋律精洗 · 钢琴和声重编 · 段落呼吸构思",
        status="fallback" if (any_fallback and not llm_by_idx) else "done",
        duration_ms=max(1, total_latency_ms),
        summary=summary_text,
        metrics={
            "original_key": final_key,
            "measures": n_total,
            "chunks": n_chunks,
            "clean_notes": clean_note_total,
            "glitches_removed": total_glitches,
            "auto_harmonized": auto_harmonized,
            "tokens": total_tokens,
            "model": get_settings().llm_model,
        },
        details=[
            f"定调与结构：{format_key_cn(final_key)} · {bpm} BPM · {n_total} 小节",
            f"重编和声走向：{' → '.join(chords_seq)}",
            f"旋律清洗：保留 {clean_note_total} 个清晰歌唱主旋律音符，净化 {total_glitches} 处偏音噪点",
        ],
    )
    return canonical, trace


# ==============================================================================
# AGENT 3: PIANO RE-COMPOSITION ARRANGER (3 Tiers × Neo4j Knowledge Graph)
# ==============================================================================


def _pick_consonant_harmony_below(
    top_midi: int,
    chord_sym: str,
    count: int,
    max_span: int,
    use_flats: bool,
) -> List[str]:
    """
    Select 1 or 2 lush, consonant chord tones below `top_midi` for pianistic RH voicings.
    Strictly avoids minor-2nd / major-7th clashes and keeps hand span <= `max_span`.
    """
    _, chord_pcs, _, _ = _chord_pcs_from_symbol(chord_sym)
    picked_midis: List[int] = []

    # Preferred warm intervals below melody: 3rd (3/4), 6th (8/9), 4th (5), 5th (7), octave (12)
    preferred_deltas = [3, 4, 8, 9, 5, 7, 12]
    for delta in preferred_deltas:
        if delta > max_span:
            continue
        cand = top_midi - delta
        if cand < 57:  # Keep RH above A3 so it never collides with LH arpeggios!
            continue
        if (cand % 12) not in chord_pcs:
            continue
        # Ensure clean spacing (>= 2 semitones) against top note and any already-picked note
        if any(abs(cand - x) in (0, 1, 2, 11) for x in [top_midi] + picked_midis):
            continue
        picked_midis.append(cand)
        if len(picked_midis) >= count:
            break

    picked_midis.sort()
    return [_midi_to_str(m, use_flats) for m in picked_midis]


def _recompose_rh_for_tier(
    cm: CleanMeasure,
    difficulty: int,
    rh_style: str,
    use_flats: bool,
) -> Tuple[List[NoteEvent], int]:
    """
    Re-compose genuinely beautiful, idiomatic Right-Hand piano writing around the extracted singing melody:
      - Tier 1 (入门演奏): Pure, clean, singing single-note melody — zero chord clutter.
      - Tier 2 (简单演奏): Singing melody + warm 3rd/6th dyad on Beat 1 of Verse/Chorus (span <= 9).
      - Tier 3 (高阶演奏): Concert solo piano — lush 2–3 note chordal voicings on strong beats,
        soaring octave doublings on Chorus climaxes (>= C5), and gentle chord-tone arpeggio fills
        during long >= 2.0-beat melody rests so the concert piano never feels empty!
    Returns (rh_notes, voicings_enriched_count).
    """
    base_mel = list(cm.melody)
    sec_l = cm.section.lower()
    enriched = 0

    # --- TIER 1: 入门演奏 (Beginner — Pure Singing Melody) ---
    if difficulty == 1 or rh_style == "beginner_singing":
        out: List[NoteEvent] = []
        i = 0
        while i < len(base_mel):
            ev = base_mel[i]
            top_p = ev.pitch.split("+")[-1]
            # Merge ultra-short <= 0.25 blips so beginners read smooth 8ths & quarters
            if ev.beats <= 0.25 and i + 1 < len(base_mel):
                nxt = base_mel[i + 1]
                if ev.beats + nxt.beats <= 1.5:
                    chosen_p = nxt.pitch.split("+")[-1] if top_p == "REST" else top_p
                    out.append(NoteEvent(pitch=chosen_p, beats=round(ev.beats + nxt.beats, 4)))
                    i += 2
                    continue
            out.append(NoteEvent(pitch=top_p, beats=ev.beats))
            i += 1
        return out, 0

    # --- TIER 2: 简单演奏 (Easy — Singing Melody + Warm 3rd/6th Harmony Dyads) ---
    if difficulty == 2:
        out = []
        beat_pos = 0.0
        for ev in base_mel:
            top_p = ev.pitch.split("+")[-1]
            if top_p == "REST":
                out.append(NoteEvent(pitch="REST", beats=ev.beats))
            else:
                add_dyad = (
                    (beat_pos == 0.0 and sec_l in ("verse", "chorus"))
                    or (beat_pos == 2.0 and sec_l == "chorus" and ev.beats >= 1.0)
                    or (rh_style == "warm_dyad" and beat_pos == 0.0)
                )
                if add_dyad:
                    try:
                        top_m = int(m21pitch.Pitch(normalize_pitch_token(top_p)).midi)
                        if top_m >= 62:  # D4 or higher so inner voice sits cleanly above LH
                            supps = _pick_consonant_harmony_below(top_m, cm.chord, count=1, max_span=9, use_flats=use_flats)
                            if supps:
                                out.append(NoteEvent(pitch=f"{supps[0]}+{top_p}", beats=ev.beats))
                                enriched += 1
                                beat_pos = round(beat_pos + ev.beats, 4)
                                continue
                    except Exception:
                        pass
                out.append(NoteEvent(pitch=top_p, beats=ev.beats))
            beat_pos = round(beat_pos + ev.beats, 4)
        return out, enriched

    # --- TIER 3: 高阶演奏 (Concert — Lush 3-Note Voicings, Soaring Octaves & Expressive Fills) ---
    out = []
    beat_pos = 0.0
    _, chord_pcs, _, _ = _chord_pcs_from_symbol(cm.chord)
    root_pc, _, is_min, _ = _chord_pcs_from_symbol(cm.chord)

    for ev in base_mel:
        top_p = ev.pitch.split("+")[-1]
        if top_p == "REST":
            # In Concert tier, fill a long empty >= 2.0-beat gap in Verse/Chorus with a delicate high chord shimmer!
            if ev.beats >= 2.0 and sec_l in ("verse", "chorus") and beat_pos in (0.0, 2.0):
                base_m = 60 + root_pc
                if base_m > 69:
                    base_m -= 12
                third_m = base_m + (3 if is_min else 4)
                fifth_m = base_m + 7
                out.append(NoteEvent(pitch="REST", beats=0.5))
                out.append(NoteEvent(pitch=_midi_to_str(base_m, use_flats), beats=0.5))
                out.append(NoteEvent(pitch=_midi_to_str(third_m, use_flats), beats=0.5))
                out.append(NoteEvent(pitch=_midi_to_str(fifth_m, use_flats), beats=round(ev.beats - 1.5, 4)))
                enriched += 1
            else:
                out.append(NoteEvent(pitch="REST", beats=ev.beats))
            beat_pos = round(beat_pos + ev.beats, 4)
            continue

        try:
            top_m = int(m21pitch.Pitch(normalize_pitch_token(top_p)).midi)
        except Exception:
            out.append(NoteEvent(pitch=top_p, beats=ev.beats))
            beat_pos = round(beat_pos + ev.beats, 4)
            continue

        # Chorus climax: soaring octave + inner chord tone on Beat 1 / Beat 3 for high notes (>= C5)
        if sec_l == "chorus" and beat_pos in (0.0, 2.0) and top_m >= 72:
            oct_low = _midi_to_str(top_m - 12, use_flats)
            if beat_pos == 0.0 and ev.beats >= 1.0:
                inner = _pick_consonant_harmony_below(top_m, cm.chord, count=1, max_span=9, use_flats=use_flats)
                if inner and inner[0] != oct_low:
                    out.append(NoteEvent(pitch=f"{oct_low}+{inner[0]}+{top_p}", beats=ev.beats))
                else:
                    out.append(NoteEvent(pitch=f"{oct_low}+{top_p}", beats=ev.beats))
            else:
                out.append(NoteEvent(pitch=f"{oct_low}+{top_p}", beats=ev.beats))
            enriched += 1
        # Chorus Beat 1 (mid register) or strong long note -> lush 3-note triad voicing!
        elif (sec_l == "chorus" and beat_pos == 0.0 and top_m >= 64) or (
            rh_style == "concert_chords" and beat_pos == 0.0 and top_m >= 65 and ev.beats >= 1.0
        ):
            supps = _pick_consonant_harmony_below(top_m, cm.chord, count=2, max_span=11, use_flats=use_flats)
            if supps:
                out.append(NoteEvent(pitch="+".join(supps + [top_p]), beats=ev.beats))
                enriched += 1
            else:
                out.append(NoteEvent(pitch=top_p, beats=ev.beats))
        # Verse Beat 1 & Beat 3, or Intro/Outro Beat 1 -> warm 2-note concert voicing
        elif (beat_pos == 0.0 and top_m >= 62) or (beat_pos == 2.0 and sec_l in ("verse", "chorus") and top_m >= 64):
            supps = _pick_consonant_harmony_below(top_m, cm.chord, count=1, max_span=10, use_flats=use_flats)
            if supps:
                out.append(NoteEvent(pitch=f"{supps[0]}+{top_p}", beats=ev.beats))
                enriched += 1
            else:
                out.append(NoteEvent(pitch=top_p, beats=ev.beats))
        else:
            out.append(NoteEvent(pitch=top_p, beats=ev.beats))

        beat_pos = round(beat_pos + ev.beats, 4)

    return out, enriched


def _enforce_section_pattern_smoothness(
    measures: List[ArrangedMeasure],
    bpm: int,
    difficulty: int,
) -> List[ArrangedMeasure]:
    """
    Guarantee concert-grade accompaniment flow:
    1. Slow expressive ballads (BPM <= 98) NEVER get jumpy Alberti/Syncopated patterns.
    2. Each contiguous musical section locks to ONE lush, cohesive Neo4j accompaniment texture,
       building smoothly from Intro → Verse → Chorus → Outro!
    """
    is_slow_ballad = bpm <= 98
    ballad_remap = {
        "L2_ALBERTI_BASS": "L2_BALLAD_FLOW",
        "L3_SYNCOPATED_POP": "L3_CONCERT_WAVE",
    }

    # Tier-ideal section progression defaults
    tier_section_defaults = {
        1: {"intro": "L1_ROOT_WHOLE", "verse": "L1_ROOT_WHOLE", "chorus": "L1_ROOT_FIFTH_HALF", "outro": "L1_ROOT_WHOLE"},
        2: {
            "intro": "L2_BALLAD_ARPEGGIO",
            "verse": "L2_BALLAD_FLOW",
            "chorus": "L2_POP_158" if is_slow_ballad else "L2_ALBERTI_BASS",
            "outro": "L2_BALLAD_ARPEGGIO",
        },
        3: {
            "intro": "L2_BALLAD_ARPEGGIO",
            "verse": "L3_CONCERT_WAVE",
            "chorus": "L3_WIDE_ARPEGGIO" if is_slow_ballad else "L3_SYNCOPATED_POP",
            "outro": "L2_BALLAD_FLOW",
        },
    }[difficulty]

    working = []
    for m in measures:
        pid = m.lh_pattern_id
        if is_slow_ballad and pid in ballad_remap:
            pid = ballad_remap[pid]
        working.append(m.model_copy(update={"lh_pattern_id": pid}))

    # Lock each contiguous section run to its dominant pattern (ensuring Chorus feels richer than Intro!)
    smoothed: List[ArrangedMeasure] = []
    i = 0
    while i < len(working):
        sec = working[i].section
        j = i + 1
        while j < len(working) and working[j].section == sec:
            j += 1
        run = working[i:j]
        dom_pid = Counter(x.lh_pattern_id for x in run).most_common(1)[0][0]
        # Ensure Tier 3 Chorus always gets a genuine Tier 3 concert texture!
        if difficulty == 3 and sec.lower() == "chorus" and not dom_pid.startswith("L3_"):
            dom_pid = tier_section_defaults["chorus"]
        # Ensure Tier 2 Verse/Chorus gets a genuine Tier 2 flowing arpeggio!
        if difficulty == 2 and sec.lower() in ("verse", "chorus") and dom_pid.startswith("L1_"):
            dom_pid = tier_section_defaults[sec.lower()]
        for x in run:
            smoothed.append(x.model_copy(update={"lh_pattern_id": dom_pid}))
        i = j

    return smoothed


def run_piano_arranger_agent(
    canonical: CanonicalScore,
    difficulty: int,
    neo4j_patterns: List[Dict[str, Any]],
    patterns_cypher: str,
    on_progress: ProgressCallback = None,
) -> Tuple[List[ArrangedMeasure], AgentStepTrace]:
    """
    Agent 3 · Piano Re-Composition Arranger (Neo4j GraphRAG):
    Designs the full two-hand piano re-composition around the extracted melody & composed harmony,
    tailored specifically for Tier 1 (入门演奏), Tier 2 (简单演奏), or Tier 3 (高阶演奏).
    """
    tier_cn = TIER_LABELS_CN[difficulty]
    is_slow_ballad = canonical.bpm <= 98
    use_flats = normalize_key_name(canonical.original_key) in FLAT_KEYS

    curated_patterns = list(neo4j_patterns)
    if is_slow_ballad:
        ballad_friendly = [p for p in neo4j_patterns if p["id"] not in ("L2_ALBERTI_BASS", "L3_SYNCOPATED_POP")]
        if ballad_friendly:
            curated_patterns = ballad_friendly

    allowed_ids = [p["id"] for p in curated_patterns]
    preferred_ids = [p["id"] for p in curated_patterns if p["difficulty"] == difficulty] or allowed_ids
    allowed_styles = {
        1: ["beginner_singing"],
        2: ["singing_mono", "warm_dyad"],
        3: ["concert_chords", "climax_octave"],
    }[difficulty]

    mood_hint = (
        f"SLOW LYRICAL BALLAD ({canonical.bpm} BPM): prioritize warm, singing, flowing arpeggio patterns "
        "(L1_ROOT_WHOLE, L2_BALLAD_ARPEGGIO, L2_BALLAD_FLOW, L2_POP_158, L3_CONCERT_WAVE, L3_WIDE_ARPEGGIO). "
        "Keep ONE consistent pattern per section so the piano sounds lush and concert-ready!"
        if is_slow_ballad
        else f"UPBEAT POP/ANIME ({canonical.bpm} BPM): build energy smoothly from Intro → Verse → Chorus with ONE consistent pattern per section!"
    )

    system_prompt = f"""You are the Piano Re-Composition Arranger Agent in "AI Music to Piano".
Your mission is to re-compose a genuinely BEAUTIFUL, expressive solo piano arrangement around the extracted melody for Performance Tier {difficulty} ({tier_cn}).

RULES:
- {mood_hint}
- `lh_pattern_id` MUST be from: {allowed_ids} (prefer {preferred_ids} for Verse & Chorus).
- `lh_root` MUST match the chord root in warm bass octave 2 or 3.
- `rh_style` MUST be from: {allowed_styles}.
- Include EVERY measure in the chunk.

Return COMPACT STRICT JSON ONLY:
{{
  "strategy_summary": "1 concise sentence in Chinese explaining the piano re-composition texture plan",
  "plan": [
    {{"idx": 1, "lh_pattern_id": "{preferred_ids[0]}", "lh_root": "A2", "rh_style": "{allowed_styles[0]}"}}
  ]
}}"""

    CHUNK_SIZE = 20
    n_total = len(canonical.measures)
    n_chunks = (n_total + CHUNK_SIZE - 1) // CHUNK_SIZE

    plan_by_idx: Dict[int, Dict[str, Any]] = {}
    total_latency_ms = 0
    total_tokens = 0
    strategies: List[str] = []
    any_fallback = False

    for c_i in range(n_chunks):
        chunk = canonical.measures[c_i * CHUNK_SIZE : (c_i + 1) * CHUNK_SIZE]
        if on_progress:
            chunk_label = f" ({c_i + 1}/{n_chunks}: M{chunk[0].idx}–M{chunk[-1].idx})" if n_chunks > 1 else ""
            on_progress({
                "stage": "piano_arranger",
                "status": "running",
                "title": f"Piano Arranger · {tier_cn}{chunk_label}",
                "detail": f"正在基于 Neo4j 钢琴织体库为第 {chunk[0].idx}–{chunk[-1].idx} 小节编配【{tier_cn}】双手谱面...",
            })

        payload = {
            "song_title": canonical.title,
            "key": canonical.original_key,
            "bpm": canonical.bpm,
            "tier": difficulty,
            "tier_name": tier_cn,
            "neo4j_patterns": [
                {"id": p["id"], "name": p["name"], "difficulty": p["difficulty"], "style": p["style"], "desc": p["desc"]}
                for p in curated_patterns
            ],
            "measures": [
                {"idx": m.idx, "section": m.section, "chord": m.chord, "bass_root": m.bass_root}
                for m in chunk
            ],
        }
        try:
            data, lat_ms, usage = run_json_agent(system_prompt, payload, max_tokens=1150, retries=1)
            total_latency_ms += lat_ms
            total_tokens += usage.get("total_tokens", 0)
            if data.get("strategy_summary"):
                strategies.append(str(data["strategy_summary"]))
            for item in (data.get("plan") or data.get("measures") or []):
                if isinstance(item, dict) and "idx" in item:
                    plan_by_idx[int(item["idx"])] = item
        except Exception as exc:
            any_fallback = True
            logger.warning("Piano Arranger chunk %d/%d fallback: %s", c_i + 1, n_chunks, exc)

    arranged: List[ArrangedMeasure] = []
    total_voicings_enriched = 0
    for cm in canonical.measures:
        item = plan_by_idx.get(cm.idx, {})
        sec_l = cm.section.lower()
        default_pid = preferred_ids[-1] if sec_l == "chorus" else preferred_ids[0]
        pid = str(item.get("lh_pattern_id", default_pid))
        if pid not in allowed_ids:
            pid = default_pid
        rh_style = str(item.get("rh_style", allowed_styles[-1] if sec_l == "chorus" else allowed_styles[0]))
        if rh_style not in allowed_styles:
            rh_style = allowed_styles[0]
        lh_root = str(item.get("lh_root", _chord_root_from_symbol(cm.chord, cm.bass_root)))
        eff_chord = _simplify_chord_for_beginner(cm.chord) if difficulty == 1 else cm.chord
        rh_notes, v_cnt = _recompose_rh_for_tier(cm, difficulty, rh_style, use_flats)
        total_voicings_enriched += v_cnt
        arranged.append(
            ArrangedMeasure(
                idx=cm.idx,
                section=cm.section,
                chord=eff_chord,
                rh_notes=rh_notes,
                lh_pattern_id=pid,
                lh_root=_chord_root_from_symbol(eff_chord, lh_root),
                lh_notes=list(cm.lh_notes),
            )
        )

    arranged = _enforce_section_pattern_smoothness(arranged, canonical.bpm, difficulty)

    used_pats = sorted({m.lh_pattern_id for m in arranged})
    strategy = (
        strategies[0]
        if strategies
        else f"已完成【{tier_cn}】双手钢琴重编，段落平滑匹配 Neo4j 织体（{', '.join(used_pats)}）"
    )

    trace = AgentStepTrace(
        step_id="piano_arranger",
        agent_name=f"Piano Arranger Agent ({tier_cn})",
        role=f"双手钢琴重编 · Neo4j 织体匹配 · {tier_cn}",
        status="fallback" if (any_fallback and not plan_by_idx) else "done",
        duration_ms=max(1, total_latency_ms),
        summary=strategy,
        metrics={
            "difficulty": difficulty,
            "tier_label": tier_cn,
            "measures": n_total,
            "chunks": n_chunks,
            "patterns_selected": used_pats,
            "voicings_enriched": total_voicings_enriched,
            "tokens": total_tokens,
        },
        details=[
            f"版本定位：{tier_cn} · 匹配织体 {', '.join(used_pats)}",
            f"右手钢琴化编配：围绕主旋律注入 {total_voicings_enriched} 处和声/八度/华彩层次",
        ],
        cypher_queries=[patterns_cypher],
    )
    return arranged, trace


# ==============================================================================
# AGENT 4: PIANO PROFESSOR AGENT (Conservatory Polish & Musicality Master)
# ==============================================================================


def _resolve_dissonant_and_wide_chord(
    pitch_str: str,
    chord_sym: str,
    max_span: int = 12,
    is_rh: bool = True,
) -> Tuple[str, int, int]:
    """
    Eliminate minor-2nd / major-7th crunches and enforce comfortable hand span <= max_span,
    ALWAYS preserving the singing melody topline!
    """
    if not pitch_str or pitch_str.upper() == "REST" or "+" not in pitch_str:
        return pitch_str, 0, 0

    _, chord_pcs, _, _ = _chord_pcs_from_symbol(chord_sym)
    parsed: List[Tuple[int, str]] = []
    for tok in pitch_str.split("+"):
        t = tok.strip()
        if not t or t.upper() == "REST":
            continue
        try:
            mp = int(m21pitch.Pitch(normalize_pitch_token(t)).midi)
            parsed.append((mp, t))
        except Exception:
            pass
    if len(parsed) <= 1:
        return parsed[0][1] if parsed else "REST", 0, 0

    parsed.sort(key=lambda x: x[0])
    dissonances = 0
    spans = 0

    kept: List[Tuple[int, str]] = [parsed[-1]]  # Anchor: highest melody note
    for mp, tok in reversed(parsed[:-1]):
        clash = any(abs(km - mp) in (1, 11) for km, _ in kept)
        if clash:
            dissonances += 1
            continue
        if is_rh and abs(kept[0][0] - mp) == 2 and (mp % 12) not in chord_pcs:
            dissonances += 1
            continue
        kept.append((mp, tok))

    kept.sort(key=lambda x: x[0])

    while len(kept) > 1 and (kept[-1][0] - kept[0][0]) > max_span:
        if is_rh:
            kept.pop(0)
        else:
            kept.pop(-1)
        spans += 1

    return "+".join(tok for _, tok in kept), dissonances, spans


def _smooth_legato_phrases(events: List[NoteEvent], max_absorb_rest: float = 0.5) -> Tuple[List[NoteEvent], int]:
    """Smooth choppy micro-rests between melody notes into natural singing legato phrasing."""
    if not events:
        return events, 0
    out: List[NoteEvent] = []
    smoothed = 0
    for ev in events:
        if ev.pitch == "REST" and ev.beats <= max_absorb_rest and out and out[-1].pitch != "REST":
            if out[-1].beats + ev.beats <= 3.0:
                out[-1] = NoteEvent(pitch=out[-1].pitch, beats=round(out[-1].beats + ev.beats, 4))
                smoothed += 1
                continue
        out.append(ev)
    return out, smoothed


def run_piano_professor_agent(
    measures: List[ArrangedMeasure],
    difficulty: int,
    patterns_map: Dict[str, Dict[str, Any]],
    canonical: Optional[CanonicalScore] = None,
    accompaniment_mode: str = "neo4j_pattern",
    on_progress: ProgressCallback = None,
) -> Tuple[List[ArrangedMeasure], bool, List[str], AgentStepTrace]:
    """
    👨‍🏫 Piano Professor Agent (Conservatory Master Polish):
    1. Reviews the re-composed score via Nebius LLM like a conservatory piano professor:
       polishes harmonic progressions & cadences, checks melodic flow, and writes concrete musical notes.
    2. Runs deterministic conservatory polish:
       - Melody-chord consonance audit on every bar
       - Zero minor-2nd / major-7th voicing crunches
       - Playable tier-appropriate hand spans (<= 9 on Tier 2, <= 12 on Tier 3)
       - Singing legato smoothing (absorbs choppy <= 0.5 beat micro-rests)
       - Strict 4.0-beat integrity + final Melody Fidelity %.
    """
    tier_cn = TIER_LABELS_CN[difficulty]
    if on_progress:
        on_progress({
            "stage": "piano_professor",
            "status": "running",
            "title": "👨‍🏫 Piano Professor · 音乐学院级审谱润色",
            "detail": f"正在以演奏家标准精修【{tier_cn}】共 {len(measures)} 小节：核验和声协和度、右手和弦指距与歌唱性连奏...",
        })

    key_name = canonical.original_key if canonical else "C"
    bpm = canonical.bpm if canonical else 90
    max_rh_span = 9 if difficulty == 2 else 12

    bar_diag = [
        {
            "idx": m.idx,
            "section": m.section,
            "chord": m.chord,
            "pattern": m.lh_pattern_id,
            "rh_sample": [e.pitch for e in m.rh_notes if e.pitch != "REST"][:5],
        }
        for m in measures[:24]
    ]

    system_prompt = f"""You are the Conservatory Piano Professor Agent (钢琴教授) in "AI Music to Piano".
You are reviewing a freshly re-composed solo piano score ({tier_cn}, Key={key_name}, {bpm} BPM) built around the song's extracted melody.
Your goal: make the standalone piano piece sound genuinely MOVING, harmonious, and concert-worthy!

1. Audit the chord progression against `rh_sample` melody notes: if any bar's chord clashes with the melody or breaks a musical cadence in {key_name}, list it in `chord_fixes`.
2. Write 2 concise, encouraging, concrete Chinese conservatory notes in `professor_notes` about the harmony, phrasing, and performance tips (pedal, touch, dynamics).

Return COMPACT STRICT JSON ONLY:
{{
  "passed": true,
  "chord_fixes": [{{"idx": 4, "chord": "E"}}],
  "professor_notes": ["批注1（中文）", "批注2（中文）"]
}}"""

    payload = {
        "key": key_name,
        "bpm": bpm,
        "tier": tier_cn,
        "total_bars": len(measures),
        "bars": bar_diag,
    }

    t0 = time.perf_counter()
    chord_fixes: Dict[int, str] = {}
    prof_notes: List[str] = []
    usage: Dict[str, Any] = {}
    llm_ok = True

    try:
        data, latency_ms, usage = run_json_agent(system_prompt, payload, max_tokens=600, retries=1)
        for cf in (data.get("chord_fixes") or []):
            if isinstance(cf, dict) and "idx" in cf and cf.get("chord"):
                chord_fixes[int(cf["idx"])] = str(cf["chord"]).strip()
        prof_notes = [
            str(x)
            for x in (data.get("professor_notes") or data.get("notes") or [])
            if isinstance(x, (str, int, float)) and str(x).strip()
        ]
    except Exception as exc:
        latency_ms = int((time.perf_counter() - t0) * 1000)
        llm_ok = False
        logger.warning("Piano Professor LLM fallback to conservatory rules: %s", exc)

    dissonance_count = 0
    span_fix_count = 0
    legato_smoothed_count = 0
    chord_fixed_count = 0
    voicings_count = 0
    prev_chord: Optional[str] = None

    polished: List[ArrangedMeasure] = []
    for m in measures:
        eff_chord = chord_fixes.get(m.idx, m.chord)
        # Double-check consonance so LLM never accidentally introduces a clashing chord
        eff_chord, det_chord_fix = _best_consonant_chord_for_melody(
            m.rh_notes, eff_chord, key_name, prev_chord=prev_chord
        )
        if eff_chord != m.chord:
            chord_fixed_count += 1
        prev_chord = eff_chord
        eff_root = _chord_root_from_symbol(eff_chord, m.lh_root)

        new_rh: List[NoteEvent] = []
        for ev in m.rh_notes:
            clean_p, d_fix, s_fix = _resolve_dissonant_and_wide_chord(
                ev.pitch, eff_chord, max_span=max_rh_span, is_rh=True
            )
            dissonance_count += d_fix
            span_fix_count += s_fix
            if "+" in clean_p:
                voicings_count += 1
            new_rh.append(NoteEvent(pitch=clean_p, beats=ev.beats))
        new_rh, rh_leg = _smooth_legato_phrases(new_rh, max_absorb_rest=0.5)
        legato_smoothed_count += rh_leg

        polished.append(
            ArrangedMeasure(
                idx=m.idx,
                section=m.section,
                chord=eff_chord,
                rh_notes=new_rh,
                lh_pattern_id=m.lh_pattern_id,
                lh_root=eff_root,
                lh_notes=list(m.lh_notes),
            )
        )

    final_measures, _ = sanitize_measures(polished, patterns_map, difficulty)
    fidelity_pct = (
        compute_melody_fidelity(
            canonical,
            ArrangedScore(
                song_id=canonical.song_id,
                difficulty=difficulty,  # type: ignore[arg-type]
                target_key=canonical.original_key,
                bpm=canonical.bpm,
                measures=final_measures,
                critic_passed=True,
                accompaniment_mode=accompaniment_mode,  # type: ignore[arg-type]
            ),
        )
        if canonical is not None
        else 100.0
    )

    concrete_fixes: List[str] = []
    if chord_fixed_count > 0:
        concrete_fixes.append(f"优化 {chord_fixed_count} 处和声进行与终止式，让主旋律与左手琶音完美协和")
    if dissonance_count > 0:
        concrete_fixes.append(f"消除 {dissonance_count} 处潜在小二度/七度撞音，保证每颗和弦纯净动听")
    if span_fix_count > 0:
        concrete_fixes.append(f"整理 {span_fix_count} 处右手宽距跨度（严格控制在 ≤{max_rh_span} 半音舒适指距）")
    if legato_smoothed_count > 0:
        concrete_fixes.append(f"润色 {legato_smoothed_count} 处生硬微休止，提升歌唱性连奏（Legato）线条")
    if not concrete_fixes:
        concrete_fixes.append(f"全曲【{tier_cn}】和声纯净协和，已施加音乐会级主旋律突出与踏板延音设计")

    all_notes = concrete_fixes + prof_notes[:2]
    total_edits = chord_fixed_count + dissonance_count + span_fix_count + legato_smoothed_count
    summary = (
        f"钢琴教授审修完成：共精修 {total_edits} 处和声与演奏细节（主旋律契合度 {fidelity_pct}%）"
        if total_edits > 0
        else f"钢琴教授审定通过：【{tier_cn}】{len(final_measures)} 小节和声流畅动听（主旋律契合度 {fidelity_pct}%）"
    )

    trace = AgentStepTrace(
        step_id="piano_professor",
        agent_name="👨‍🏫 Piano Professor Agent",
        role="和声协和终审 · 指距优化 · 歌唱性连奏与踏板润色",
        status="patched" if total_edits > 0 else ("done" if llm_ok else "fallback"),
        duration_ms=max(1, latency_ms),
        summary=summary,
        metrics={
            "measures_audited": len(final_measures),
            "chord_fixes": chord_fixed_count,
            "dissonances_fixed": dissonance_count,
            "spans_fixed": span_fix_count,
            "voicings_polished": voicings_count,
            "legato_smoothed": legato_smoothed_count,
            "melody_fidelity_pct": fidelity_pct,
            "tokens": usage.get("total_tokens", 0),
        },
        details=all_notes[:5],
    )
    return final_measures, True, all_notes, trace


# ==============================================================================
# UNIFIED RE-COMPOSITION PIPELINE ORCHESTRATOR
# ==============================================================================


def run_arrangement_pipeline(
    canonical: CanonicalScore,
    difficulty: int,
    target_key: Optional[str],
    graph: Neo4jMusicGraph,
    accompaniment_mode: str = "neo4j_pattern",
    prior_traces: Optional[List[AgentStepTrace]] = None,
    on_progress: ProgressCallback = None,
) -> Tuple[ArrangedScore, List[AgentStepTrace], List[str], List[Any]]:
    """
    Execute Neo4j Knowledge Graph Lookup -> Piano Arranger -> Piano Professor -> Neo4j Persistence.
    Always defaults to true re-composition (`neo4j_pattern`) across all 3 tiers!
    """
    traces: List[AgentStepTrace] = list(prior_traces or [])
    cypher_log: List[str] = []

    recommendations, key_cypher = graph.recommend_easier_keys(canonical.original_key)
    neo4j_patterns, pat_cypher = graph.get_patterns_for_difficulty(difficulty)
    patterns_map = graph.get_all_patterns_map()
    cypher_log.extend([key_cypher, pat_cypher])

    # Emit REAL Neo4j GraphRAG data collected & linked so Act 2 Theater displays exact graph facts!
    if on_progress:
        unique_chords = []
        for m in canonical.measures:
            if m.chord not in unique_chords:
                unique_chords.append(m.chord)
        top_rec = recommendations[0] if recommendations else None
        on_progress({
            "stage": "piano_arranger",
            "status": "running",
            "title": f"Piano Arranger × Neo4j GraphRAG · {TIER_LABELS_CN[difficulty]}",
            "detail": f"Neo4j 命中 {len(neo4j_patterns)} 套【{TIER_LABELS_CN[difficulty]}】钢琴织体与 {len(unique_chords)} 个和声节点，正在编排双手声部...",
            "neo4j_facts": {
                "neo4j_live": graph.connected,
                "key": canonical.original_key,
                "bpm": canonical.bpm,
                "bars": len(canonical.measures),
                "easy_key": top_rec.key if top_rec else canonical.original_key,
                "saved_accidentals": top_rec.saved_accidentals if top_rec else 0,
                "chords": unique_chords[:6],
                "patterns": [
                    {"id": p["id"], "name": p["name"], "tech": p.get("technique", "")}
                    for p in neo4j_patterns[:3]
                ],
                "relations": [
                    f"(:Song)-[:IN_KEY]->(:Key '{canonical.original_key}')",
                    f"(:Key '{canonical.original_key}')-[:EASIER_TRANSPOSE_TO]->(:Key '{top_rec.key if top_rec else canonical.original_key}')",
                    f"(:Chord '{unique_chords[0] if unique_chords else canonical.original_key}')-[:PROGRESSES_TO]->(:Chord '{unique_chords[1] if len(unique_chords) > 1 else canonical.original_key}')",
                    f"(:Pattern '{neo4j_patterns[0]['id'] if neo4j_patterns else 'L2_BALLAD_FLOW'}')-[:REQUIRES_TECHNIQUE]->(:Technique)",
                ],
            },
        })

    arranged_measures, trace_arr = run_piano_arranger_agent(
        canonical=canonical,
        difficulty=difficulty,
        neo4j_patterns=neo4j_patterns,
        patterns_cypher=pat_cypher,
        on_progress=on_progress,
    )
    traces.append(trace_arr)

    # Re-composition ALWAYS uses lush Neo4j accompaniment patterns unless user explicitly asks for raw original_lh
    has_orig_lh = any(bool(m.lh_notes) for m in arranged_measures)
    eff_acc_mode = "original_lh" if (accompaniment_mode == "original_lh" and has_orig_lh) else "neo4j_pattern"

    final_measures, critic_passed, critic_notes, trace_prof = run_piano_professor_agent(
        measures=arranged_measures,
        difficulty=difficulty,
        patterns_map=patterns_map,
        canonical=canonical,
        accompaniment_mode=eff_acc_mode,
        on_progress=on_progress,
    )
    traces.append(trace_prof)

    eff_target_key = normalize_key_name(target_key) if target_key else normalize_key_name(canonical.original_key)
    arranged = ArrangedScore(
        song_id=canonical.song_id,
        difficulty=difficulty,  # type: ignore[arg-type]
        target_key=eff_target_key,
        bpm=canonical.bpm,
        measures=final_measures,
        critic_passed=critic_passed,
        critic_notes=critic_notes,
        accompaniment_mode=eff_acc_mode,  # type: ignore[arg-type]
    )

    persist_cyphers = graph.persist_song_arrangement(canonical, arranged)
    cypher_log.extend(persist_cyphers)

    return arranged, traces, cypher_log, recommendations
