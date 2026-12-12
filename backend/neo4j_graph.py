"""Neo4j Knowledge Graph & GraphRAG engine for AI Music to Piano."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from neo4j import GraphDatabase, Driver
from neo4j.exceptions import Neo4jError, ServiceUnavailable

from backend.config import ROOT_DIR, get_settings
from backend.schemas import (
    ArrangedScore,
    CanonicalScore,
    GraphEdgeViz,
    GraphNodeViz,
    GraphVizPayload,
    KeyRecommendation,
    PlaybackEvent,
)

logger = logging.getLogger("aimusic2piano.neo4j")

# Canonical pitch-class sets (Major + Minor keys for visual keyboard rendering & fallback parity)
KEY_FALLBACK_DATA: Dict[str, Dict[str, Any]] = {
    "C":   {"name": "C",   "mode": "major", "accidentals": 0, "beginner_score": 10, "desc": "全白键大调，最适合入门", "scale_pcs": [0, 2, 4, 5, 7, 9, 11]},
    "G":   {"name": "G",   "mode": "major", "accidentals": 1, "beginner_score": 9,  "desc": "仅1个升号(F#)，手感极佳", "scale_pcs": [7, 9, 11, 0, 2, 4, 6]},
    "F":   {"name": "F",   "mode": "major", "accidentals": 1, "beginner_score": 9,  "desc": "仅1个降号(Bb)，适合抒情曲", "scale_pcs": [5, 7, 9, 10, 0, 2, 4]},
    "D":   {"name": "D",   "mode": "major", "accidentals": 2, "beginner_score": 7,  "desc": "2个升号，音色明亮", "scale_pcs": [2, 4, 6, 7, 9, 11, 1]},
    "Bb":  {"name": "Bb",  "mode": "major", "accidentals": 2, "beginner_score": 7,  "desc": "2个降号，流行常见调", "scale_pcs": [10, 0, 2, 3, 5, 7, 9]},
    "A":   {"name": "A",   "mode": "major", "accidentals": 3, "beginner_score": 5,  "desc": "3个升号，中级难度", "scale_pcs": [9, 11, 1, 2, 4, 6, 8]},
    "Eb":  {"name": "Eb",  "mode": "major", "accidentals": 3, "beginner_score": 5,  "desc": "3个降号，温暖厚重", "scale_pcs": [3, 5, 7, 8, 10, 0, 2]},
    "E":   {"name": "E",   "mode": "major", "accidentals": 4, "beginner_score": 4,  "desc": "4个升号，指法跨度大", "scale_pcs": [4, 6, 8, 9, 11, 1, 3]},
    "Ab":  {"name": "Ab",  "mode": "major", "accidentals": 4, "beginner_score": 3,  "desc": "4个降号，黑键较多", "scale_pcs": [8, 10, 0, 1, 3, 5, 7]},
    "Db":  {"name": "Db",  "mode": "major", "accidentals": 5, "beginner_score": 2,  "desc": "5个降号，新手易弹错", "scale_pcs": [1, 3, 5, 6, 8, 10, 0]},
    "F#":  {"name": "F#",  "mode": "major", "accidentals": 6, "beginner_score": 1,  "desc": "6个升号，高阶调性", "scale_pcs": [6, 8, 10, 11, 1, 3, 5]},
    "Am":  {"name": "Am",  "mode": "minor", "accidentals": 0, "beginner_score": 10, "desc": "全白键自然小调，最易上手的抒情小调", "scale_pcs": [9, 11, 0, 2, 4, 5, 7]},
    "Em":  {"name": "Em",  "mode": "minor", "accidentals": 1, "beginner_score": 9,  "desc": "仅1个升号(F#)，吉他与钢琴热门小调", "scale_pcs": [4, 6, 7, 9, 11, 0, 2]},
    "Dm":  {"name": "Dm",  "mode": "minor", "accidentals": 1, "beginner_score": 9,  "desc": "仅1个降号(Bb)，深沉戏剧化小调", "scale_pcs": [2, 4, 5, 7, 9, 10, 0]},
    "Bm":  {"name": "Bm",  "mode": "minor", "accidentals": 2, "beginner_score": 7,  "desc": "2个升号，动漫/影视常用小调", "scale_pcs": [11, 1, 2, 4, 6, 7, 9]},
    "Gm":  {"name": "Gm",  "mode": "minor", "accidentals": 2, "beginner_score": 7,  "desc": "2个降号，优雅忧郁小调", "scale_pcs": [7, 9, 10, 0, 2, 3, 5]},
    "F#m": {"name": "F#m", "mode": "minor", "accidentals": 3, "beginner_score": 5,  "desc": "3个升号，富有张力的流行小调", "scale_pcs": [6, 8, 9, 11, 1, 2, 4]},
    "Cm":  {"name": "Cm",  "mode": "minor", "accidentals": 3, "beginner_score": 5,  "desc": "3个降号，经典悲壮小调", "scale_pcs": [0, 2, 3, 5, 7, 8, 10]},
    "C#m": {"name": "C#m", "mode": "minor", "accidentals": 4, "beginner_score": 4,  "desc": "4个升号，进阶抒情小调", "scale_pcs": [1, 3, 4, 6, 8, 9, 11]},
    "Fm":  {"name": "Fm",  "mode": "minor", "accidentals": 4, "beginner_score": 3,  "desc": "4个降号，黑键密集小调", "scale_pcs": [5, 7, 8, 10, 0, 1, 3]},
    "Bbm": {"name": "Bbm", "mode": "minor", "accidentals": 5, "beginner_score": 2,  "desc": "5个降号，高阶黑键小调", "scale_pcs": [10, 0, 1, 3, 5, 6, 8]},
}

PATTERN_FALLBACK_DATA: Dict[str, Dict[str, Any]] = {
    "L1_ROOT_WHOLE": {
        "id": "L1_ROOT_WHOLE", "difficulty": 1, "name": "入门温暖长音根音",
        "intervals": [0], "rhythm": [4.0], "max_span": 0, "style": "ballad",
        "desc": "每小节一个沉稳根音，配合踏板纯净温暖，零基础即刻上手", "technique": "单音平稳移位", "technique_level": 1,
    },
    "L1_ROOT_FIFTH_HALF": {
        "id": "L1_ROOT_FIFTH_HALF", "difficulty": 1, "name": "入门根音五度二分",
        "intervals": [0, 7], "rhythm": [2.0, 2.0], "max_span": 7, "style": "ballad",
        "desc": "前半拍根音、后半拍纯五度，稳健优雅且充满和声共鸣", "technique": "单音平稳移位", "technique_level": 1,
    },
    "L2_BALLAD_ARPEGGIO": {
        "id": "L2_BALLAD_ARPEGGIO", "difficulty": 2, "name": "抒情四分分解琶音",
        "intervals": [0, 7, 12, 16], "rhythm": [1.0, 1.0, 1.0, 1.0], "max_span": 16, "style": "ballad",
        "desc": "经典1-5-8-10四分抒情分解，温暖细腻、呼吸感极佳", "technique": "八度分解和弦", "technique_level": 2,
    },
    "L2_BALLAD_FLOW": {
        "id": "L2_BALLAD_FLOW", "difficulty": 2, "name": "抒情流水1-5-8波浪",
        "intervals": [0, 7, 12, 7, 12, 7], "rhythm": [0.5, 0.5, 1.0, 0.5, 0.5, 1.0], "max_span": 12, "style": "ballad",
        "desc": "流行钢琴最动听的波浪式分解，柔和托起歌唱主旋律", "technique": "八度分解和弦", "technique_level": 2,
    },
    "L2_POP_158": {
        "id": "L2_POP_158", "difficulty": 2, "name": "流行1-5-8-10抒情型",
        "intervals": [0, 7, 12, 16, 12], "rhythm": [0.5, 0.5, 1.0, 1.0, 1.0], "max_span": 16, "style": "pop",
        "desc": "饱满动人的现代流行钢琴伴奏型，层次清晰自然", "technique": "八度分解和弦", "technique_level": 2,
    },
    "L2_ALBERTI_BASS": {
        "id": "L2_ALBERTI_BASS", "difficulty": 2, "name": "轻快流行分解低音",
        "intervals": [0, 7, 12, 7, 0, 7, 12, 7], "rhythm": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], "max_span": 12, "style": "bright",
        "desc": "连贯轻盈的八分流动织体，适合中快板明亮流行曲", "technique": "八度分解和弦", "technique_level": 2,
    },
    "L3_CONCERT_WAVE": {
        "id": "L3_CONCERT_WAVE", "difficulty": 3, "name": "音乐会十度浪漫波浪",
        "intervals": [0, 7, 12, 14, 16, 12, 7, 12], "rhythm": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], "max_span": 16, "style": "cinematic",
        "desc": "融入九度色彩音的浪漫派流动织体，如电影配乐般深情华丽", "technique": "跨八度浪漫琶音", "technique_level": 3,
    },
    "L3_WIDE_ARPEGGIO": {
        "id": "L3_WIDE_ARPEGGIO", "difficulty": 3, "name": "高阶跨八度宏大琶音",
        "intervals": [0, 7, 12, 16, 19, 16, 12, 7], "rhythm": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], "max_span": 19, "style": "cinematic",
        "desc": "跨越一个半八度的宏大流动琶音，瞬间拉满副歌史诗张力", "technique": "跨八度浪漫琶音", "technique_level": 3,
    },
    "L3_SYNCOPATED_POP": {
        "id": "L3_SYNCOPATED_POP", "difficulty": 3, "name": "高阶现代切分律动",
        "intervals": [0, 12, 7, 12, 16, 7], "rhythm": [1.0, 0.5, 1.0, 0.5, 0.5, 0.5], "max_span": 16, "style": "groove",
        "desc": "带现代流行切分律动的宽音域左手，动感富有弹性", "technique": "现代切分律动", "technique_level": 3,
    },
}

# Normalize enharmonic keys while PRESERVING major vs minor mode!
KEY_NORMALIZE_MAP: Dict[str, str] = {
    "C#": "Db", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb", "B": "E", "Cb": "E",
    "Dbm": "C#m", "D#m": "Cm", "Ebm": "Cm", "Gbm": "F#m", "G#m": "Fm", "Abm": "Fm", "A#m": "Bbm",
}


def normalize_key_name(key_name: str) -> str:
    k = (key_name or "C").strip()
    is_minor = bool(re.search(r"(minor|min|m)$", k, re.IGNORECASE)) and not k.lower().endswith("major")
    k = re.sub(r"\s*(major|minor|maj|min)\s*$", "", k, flags=re.IGNORECASE).strip()
    k = k.replace("♭", "b").replace("♯", "#").replace("-", "b")
    if is_minor and not k.endswith("m"):
        k = k + "m"
    if k in KEY_FALLBACK_DATA:
        return k
    if k in KEY_NORMALIZE_MAP:
        return KEY_NORMALIZE_MAP[k]
    return "Am" if is_minor else "C"


def format_key_cn(key_name: str) -> str:
    nk = normalize_key_name(key_name)
    if nk.endswith("m"):
        return f"{nk[:-1]} 小调"
    return f"{nk} 大调"


def _chord_roman_function(chord_sym: str, key_name: str) -> Tuple[str, str]:
    """Compute intuitive Roman numeral & Chinese harmonic function label for rich chords in key_name."""
    from backend.audio_engine import KEY_TO_PC, _parse_chord_quality_details, key_is_minor, key_tonic_pc

    q = _parse_chord_quality_details(chord_sym)
    root_pc = KEY_TO_PC.get(q["root"], 0)
    is_min = q["is_minor"]
    deg = (root_pc - key_tonic_pc(key_name)) % 12

    if key_is_minor(key_name):
        table = {
            0: ("i", "主和弦 · 情感归宿"),
            2: ("ii°", "过渡和弦 · 推进"),
            3: ("III", "关系大调 · 明亮"),
            5: ("iv", "下属和弦 · 抒情推进"),
            7: ("V" if not is_min else "v", "属和弦 · 张力解决"),
            8: ("VI", "下中音 · 温暖铺垫"),
            10: ("VII", "下主音 · 流行过渡"),
        }
    else:
        table = {
            0: ("I", "主和弦 · 稳定归宿"),
            2: ("ii", "二级和弦 · 柔和推进"),
            4: ("iii", "三级和弦 · 细腻过渡"),
            5: ("IV", "下属和弦 · 开阔抒情"),
            7: ("V", "属和弦 · 强烈归向"),
            9: ("vi", "关系小调 · 温柔深情"),
            11: ("vii°", "导和弦 · 张力引导"),
        }
    return table.get(deg, ("Alt", "色彩变化和弦"))


def _chord_midi_triad(chord_sym: str) -> List[int]:
    """Return lush playable middle-register MIDI voicing (including 7th/9th color!) for auditioning a chord."""
    from backend.audio_engine import KEY_TO_PC, _parse_chord_quality_details

    q = _parse_chord_quality_details(chord_sym)
    root_pc = KEY_TO_PC.get(q["root"], 0)
    root_m = 48 + root_pc  # C3..B3
    third_iv = 5 if q["is_sus4"] else (2 if q["is_sus2"] else (3 if q["is_minor"] else 4))
    fifth_iv = 6 if q["is_dim"] else 7
    notes = [root_m, root_m + third_iv, root_m + fifth_iv]
    if q["has_maj7"]:
        notes.append(root_m + 11)
    elif q["has_dom7"]:
        notes.append(root_m + 10)
    elif q["has_9"]:
        notes.append(root_m + 14)
    return notes


class Neo4jMusicGraph:
    """Manages Neo4j connection, GraphRAG queries, song persistence, and multimodal graph exports."""

    def __init__(self) -> None:
        self._driver: Optional[Driver] = None
        self.connected: bool = False
        self.last_error: Optional[str] = None
        self._connect_and_seed()

    def _connect_and_seed(self) -> None:
        settings = get_settings()
        try:
            self._driver = GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_username, settings.neo4j_password),
                connection_timeout=5.0,
            )
            self._driver.verify_connectivity()
            self.connected = True
            self.last_error = None
            logger.info("Connected to Neo4j at %s", settings.neo4j_uri)
            self.ensure_seeded()
        except Exception as exc:
            self.connected = False
            self.last_error = str(exc)
            logger.warning("Neo4j unavailable (%s); using in-memory fallback until connected.", exc)

    def reconnect(self) -> bool:
        self.close()
        self._connect_and_seed()
        return self.connected

    def close(self) -> None:
        if self._driver is not None:
            try:
                self._driver.close()
            except Exception:
                pass
            self._driver = None
        self.connected = False

    def ensure_seeded(self) -> None:
        if not self.connected or self._driver is None:
            return
        seed_path = ROOT_DIR / "neo4j" / "seed.cypher"
        if not seed_path.exists():
            return
        raw_cypher = seed_path.read_text(encoding="utf-8")
        # Remove single-line // comments and split by semicolon
        cleaned_lines = [ln for ln in raw_cypher.splitlines() if not ln.strip().startswith("//")]
        statements = [s.strip() for s in "\n".join(cleaned_lines).split(";") if s.strip()]
        with self._driver.session() as session:
            for stmt in statements:
                session.run(stmt)
        logger.info("Neo4j knowledge graph seeded (%d Cypher statements executed).", len(statements))

    def get_db_stats(self) -> Dict[str, Any]:
        if not self.connected or self._driver is None:
            return {
                "neo4j_connected": False,
                "nodes": len(KEY_FALLBACK_DATA) + len(PATTERN_FALLBACK_DATA) + 4,
                "relationships": 16,
                "songs_persisted": 0,
                "error": self.last_error,
            }
        try:
            with self._driver.session() as session:
                n_rec = session.run("MATCH (n) RETURN count(n) AS c").single()
                r_rec = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()
                s_rec = session.run("MATCH (s:Song) RETURN count(s) AS c").single()
                labels_rec = session.run("MATCH (n) UNWIND labels(n) AS l RETURN l, count(*) AS c").data()
                return {
                    "neo4j_connected": True,
                    "nodes": n_rec["c"] if n_rec else 0,
                    "relationships": r_rec["c"] if r_rec else 0,
                    "songs_persisted": s_rec["c"] if s_rec else 0,
                    "label_counts": {row["l"]: row["c"] for row in labels_rec},
                }
        except (Neo4jError, ServiceUnavailable) as exc:
            self.connected = False
            self.last_error = str(exc)
            return {"neo4j_connected": False, "error": str(exc)}

    def recommend_easier_keys(self, original_key: str) -> Tuple[List[KeyRecommendation], str]:
        norm_key = normalize_key_name(original_key)
        cypher = (
            f"MATCH (orig:Key {{name: '{norm_key}'}}) "
            "OPTIONAL MATCH (orig)-[r:EASIER_TRANSPOSE_TO]->(easy:Key) "
            "RETURN orig.accidentals AS orig_acc, orig.beginner_score AS orig_score, "
            "easy.name AS name, easy.accidentals AS acc, easy.beginner_score AS score, "
            "easy.desc AS desc, easy.scale_pcs AS scale_pcs, r.saved_accidentals AS saved "
            "ORDER BY easy.beginner_score DESC, easy.accidentals ASC LIMIT 3"
        )
        recs: List[KeyRecommendation] = []
        if self.connected and self._driver is not None:
            try:
                with self._driver.session() as session:
                    rows = session.run(
                        """
                        MATCH (orig:Key {name: $key})
                        OPTIONAL MATCH (orig)-[r:EASIER_TRANSPOSE_TO]->(easy:Key)
                        RETURN orig.accidentals AS orig_acc,
                               orig.beginner_score AS orig_score,
                               easy.name AS name,
                               easy.accidentals AS acc,
                               easy.beginner_score AS score,
                               easy.desc AS desc,
                               easy.scale_pcs AS scale_pcs,
                               r.saved_accidentals AS saved
                        ORDER BY easy.beginner_score DESC, easy.accidentals ASC
                        LIMIT 3
                        """,
                        key=norm_key,
                    ).data()
                for row in rows:
                    if not row.get("name"):
                        continue
                    saved = int(row.get("saved") or 0)
                    orig_acc = int(row.get("orig_acc") or 0)
                    reason = (
                        f"原曲为 {format_key_cn(norm_key)}（{orig_acc} 个升降号），"
                        f"建议一键转为 {format_key_cn(row['name'])}，黑键/升降号减少 {saved} 个"
                    )
                    recs.append(
                        KeyRecommendation(
                            key=row["name"],
                            accidentals=int(row["acc"]),
                            beginner_score=int(row["score"]),
                            saved_accidentals=saved,
                            desc=row["desc"],
                            reason=reason,
                            scale_pcs=list(row.get("scale_pcs") or []),
                        )
                    )
                if not recs:
                    # Already an easy key (like C or Am): suggest same-mode friendly keys
                    c_info = KEY_FALLBACK_DATA.get(norm_key, KEY_FALLBACK_DATA["C"])
                    same_mode_easy = ["Am", "Em", "Dm"] if norm_key.endswith("m") else ["C", "G", "F"]
                    for k_name in same_mode_easy:
                        if k_name == norm_key:
                            continue
                        info = KEY_FALLBACK_DATA[k_name]
                        recs.append(
                            KeyRecommendation(
                                key=k_name,
                                accidentals=info["accidentals"],
                                beginner_score=info["beginner_score"],
                                saved_accidentals=max(0, c_info["accidentals"] - info["accidentals"]),
                                desc=info["desc"],
                                reason=f"当前 {format_key_cn(norm_key)} 已非常友好（0黑键/低难度），也可一键切换至 {format_key_cn(k_name)}（{info['desc']}）",
                                scale_pcs=info["scale_pcs"],
                            )
                        )
                return recs, cypher
            except Exception as exc:
                logger.warning("Neo4j recommend_easier_keys failed: %s", exc)

        # Fallback
        orig = KEY_FALLBACK_DATA.get(norm_key, KEY_FALLBACK_DATA["C"])
        for k_name in ["C", "G", "F"]:
            if k_name == norm_key:
                continue
            info = KEY_FALLBACK_DATA[k_name]
            saved = max(0, orig["accidentals"] - info["accidentals"])
            reason = (
                f"原曲为 {norm_key} 大调（{orig['accidentals']} 个升降号），建议转为 {k_name} 大调，减少 {saved} 个升降号"
                if saved > 0
                else f"当前 {norm_key} 调已很友好，可自由切换至 {k_name} 大调"
            )
            recs.append(
                KeyRecommendation(
                    key=k_name,
                    accidentals=info["accidentals"],
                    beginner_score=info["beginner_score"],
                    saved_accidentals=saved,
                    desc=info["desc"],
                    reason=reason,
                    scale_pcs=info["scale_pcs"],
                )
            )
        return recs, cypher

    def get_patterns_for_difficulty(self, level: int) -> Tuple[List[Dict[str, Any]], str]:
        cypher = (
            f"MATCH (p:Pattern)-[:REQUIRES_TECHNIQUE]->(t:Technique) "
            f"WHERE p.difficulty <= {level} "
            "RETURN p.id AS id, p.name AS name, p.difficulty AS difficulty, "
            "p.intervals AS intervals, p.rhythm AS rhythm, p.max_span AS max_span, "
            "p.style AS style, p.desc AS desc, t.name AS technique, t.level AS technique_level "
            f"ORDER BY CASE WHEN p.difficulty = {level} THEN 0 ELSE 1 END, p.difficulty DESC"
        )
        if self.connected and self._driver is not None:
            try:
                with self._driver.session() as session:
                    rows = session.run(
                        """
                        MATCH (p:Pattern)-[:REQUIRES_TECHNIQUE]->(t:Technique)
                        WHERE p.difficulty <= $level
                        RETURN p.id AS id,
                               p.name AS name,
                               p.difficulty AS difficulty,
                               p.intervals AS intervals,
                               p.rhythm AS rhythm,
                               p.max_span AS max_span,
                               p.style AS style,
                               p.desc AS desc,
                               t.name AS technique,
                               t.level AS technique_level
                        ORDER BY CASE WHEN p.difficulty = $level THEN 0 ELSE 1 END, p.difficulty DESC
                        """,
                        level=level,
                    ).data()
                if rows:
                    return rows, cypher
            except Exception as exc:
                logger.warning("Neo4j get_patterns_for_difficulty failed: %s", exc)

        fallback = [p for p in PATTERN_FALLBACK_DATA.values() if p["difficulty"] <= level]
        fallback.sort(key=lambda x: (0 if x["difficulty"] == level else 1, -x["difficulty"]))
        return fallback, cypher

    def get_all_patterns_map(self) -> Dict[str, Dict[str, Any]]:
        if self.connected and self._driver is not None:
            try:
                with self._driver.session() as session:
                    rows = session.run(
                        """
                        MATCH (p:Pattern)
                        OPTIONAL MATCH (p)-[:REQUIRES_TECHNIQUE]->(t:Technique)
                        RETURN p.id AS id, p.name AS name, p.difficulty AS difficulty,
                               p.intervals AS intervals, p.rhythm AS rhythm, p.max_span AS max_span,
                               p.style AS style, p.desc AS desc,
                               coalesce(t.name, '基础指法') AS technique,
                               coalesce(t.level, p.difficulty) AS technique_level
                        """
                    ).data()
                if rows:
                    return {row["id"]: row for row in rows}
            except Exception as exc:
                logger.warning("Neo4j get_all_patterns_map failed: %s", exc)
        return dict(PATTERN_FALLBACK_DATA)

    def persist_song_arrangement(
        self,
        canonical: CanonicalScore,
        arranged: ArrangedScore,
    ) -> List[str]:
        """Persist Song -> Key, Song -> Section -> Pattern into Neo4j in real time."""
        orig_key = normalize_key_name(canonical.original_key)
        tgt_key = normalize_key_name(arranged.target_key)
        cypher_log: List[str] = []

        # Aggregate pattern usage & sections
        pattern_usage: Dict[str, List[int]] = {}
        sections_map: Dict[str, Dict[str, Any]] = {}
        for m in arranged.measures:
            pattern_usage.setdefault(m.lh_pattern_id, []).append(m.idx)
            sec_key = m.section or "Verse"
            if sec_key not in sections_map:
                sections_map[sec_key] = {
                    "name": sec_key,
                    "measures": [],
                    "chords": [],
                    "patterns": set(),
                }
            sections_map[sec_key]["measures"].append(m.idx)
            sections_map[sec_key]["chords"].append(m.chord)
            sections_map[sec_key]["patterns"].add(m.lh_pattern_id)

        cypher_log.append(
            f"MERGE (s:Song {{id: '{canonical.song_id}'}}) "
            f"SET s.title='{canonical.title}', s.bpm={arranged.bpm}, s.difficulty={arranged.difficulty} "
            f"MERGE (s)-[:IN_KEY]->(:Key {{name: '{orig_key}'}}) "
            f"MERGE (s)-[:ARRANGED_IN_KEY]->(:Key {{name: '{tgt_key}'}})"
        )
        cypher_log.append(
            f"MATCH (s:Song {{id: '{canonical.song_id}'}}), (p:Pattern) "
            f"WHERE p.id IN {list(pattern_usage.keys())} "
            "MERGE (s)-[:USES_PATTERN]->(p)"
        )

        # Persist real (:Chord)-[:PROGRESSES_TO]->(:Chord) harmonic transitions into local Neo4j!
        from backend.audio_engine import transpose_chord_symbol

        t_chords = [transpose_chord_symbol(m.chord, orig_key, tgt_key) for m in arranged.measures]
        transitions: Dict[Tuple[str, str], int] = {}
        for i in range(len(t_chords) - 1):
            c_from, c_to = t_chords[i], t_chords[i + 1]
            if c_from != c_to:
                transitions[(c_from, c_to)] = transitions.get((c_from, c_to), 0) + 1

        if transitions:
            sample_t = next(iter(transitions.keys()))
            cypher_log.append(
                f"MERGE (c1:Chord {{name: '{sample_t[0]}'}}) MERGE (c2:Chord {{name: '{sample_t[1]}'}}) "
                f"MERGE (c1)-[r:PROGRESSES_TO {{song_id: '{canonical.song_id}'}}]->(c2)"
            )

        if not self.connected or self._driver is None:
            return cypher_log

        try:
            with self._driver.session() as session:
                # Upsert Song & Key links
                session.run(
                    """
                    MERGE (s:Song {id: $song_id})
                    SET s.title = $title,
                        s.bpm = $bpm,
                        s.original_key = $orig_key,
                        s.target_key = $tgt_key,
                        s.difficulty = $difficulty,
                        s.measure_count = $measure_count,
                        s.source_mode = $source_mode,
                        s.updated_at = datetime()
                    WITH s
                    OPTIONAL MATCH (s)-[old_r:USES_PATTERN|IN_KEY|ARRANGED_IN_KEY|HAS_SECTION]->()
                    DELETE old_r
                    WITH s
                    MATCH (k_orig:Key {name: $orig_key})
                    MERGE (s)-[:IN_KEY {role: 'original'}]->(k_orig)
                    WITH s
                    MATCH (k_tgt:Key {name: $tgt_key})
                    MERGE (s)-[:ARRANGED_IN_KEY {role: 'target', difficulty: $difficulty}]->(k_tgt)
                    """,
                    song_id=canonical.song_id,
                    title=canonical.title,
                    bpm=arranged.bpm,
                    orig_key=orig_key,
                    tgt_key=tgt_key,
                    difficulty=arranged.difficulty,
                    measure_count=len(arranged.measures),
                    source_mode=canonical.source_mode,
                )

                # Link Song -> Pattern
                for pid, m_list in pattern_usage.items():
                    session.run(
                        """
                        MATCH (s:Song {id: $song_id})
                        WITH s
                        MATCH (p:Pattern {id: $pid})
                        MERGE (s)-[r:USES_PATTERN]->(p)
                        SET r.measures = $measures, r.count = $count, r.difficulty = $difficulty
                        """,
                        song_id=canonical.song_id,
                        pid=pid,
                        measures=m_list,
                        count=len(m_list),
                        difficulty=arranged.difficulty,
                    )

                # Link Song -> Section -> Pattern
                for sec_name, info in sections_map.items():
                    sec_id = f"{canonical.song_id}::{sec_name}"
                    session.run(
                        """
                        MATCH (s:Song {id: $song_id})
                        MERGE (sec:Section {id: $sec_id})
                        SET sec.name = $name,
                            sec.measures = $measures,
                            sec.chords = $chords
                        MERGE (s)-[:HAS_SECTION]->(sec)
                        WITH sec
                        UNWIND $patterns AS pid
                        MATCH (p:Pattern {id: pid})
                        MERGE (sec)-[:APPLIES_PATTERN]->(p)
                        """,
                        song_id=canonical.song_id,
                        sec_id=sec_id,
                        name=sec_name,
                        measures=info["measures"],
                        chords=info["chords"],
                        patterns=list(info["patterns"]),
                    )

                # Persist Chord nodes & PROGRESSES_TO harmonic flow edges!
                for (c_from, c_to), cnt in transitions.items():
                    session.run(
                        """
                        MERGE (c1:Chord {name: $c_from})
                        MERGE (c2:Chord {name: $c_to})
                        MERGE (c1)-[r:PROGRESSES_TO {song_id: $song_id}]->(c2)
                        SET r.count = $cnt
                        WITH c1, c2
                        MATCH (s:Song {id: $song_id})
                        MERGE (s)-[:USES_CHORD]->(c1)
                        MERGE (s)-[:USES_CHORD]->(c2)
                        """,
                        c_from=c_from,
                        c_to=c_to,
                        song_id=canonical.song_id,
                        cnt=cnt,
                    )
        except Exception as exc:
            logger.warning("Neo4j persist_song_arrangement failed: %s", exc)

        return cypher_log

    def get_song_graph_viz(
        self,
        canonical: CanonicalScore,
        arranged: ArrangedScore,
        recommendations: List[KeyRecommendation],
        playback_events: List[PlaybackEvent],
        cypher_log: Optional[List[str]] = None,
    ) -> GraphVizPayload:
        """Build a multimodal GraphVizPayload bridging Neo4j graph nodes with visual/audio data cards."""
        orig_key = normalize_key_name(canonical.original_key)
        tgt_key = normalize_key_name(arranged.target_key)
        patterns_map = self.get_all_patterns_map()

        nodes: List[GraphNodeViz] = []
        edges: List[GraphEdgeViz] = []
        seen_nodes: set[str] = set()

        def add_node(node: GraphNodeViz) -> None:
            if node.id not in seen_nodes:
                seen_nodes.add(node.id)
                nodes.append(node)

        # 1. Audio/Visual Feature Node (Waveform + Chroma Spectrum Thumbnail)
        audio_node_id = f"audio::{canonical.song_id}"
        add_node(
            GraphNodeViz(
                id=audio_node_id,
                label="Audio Spectrum",
                node_type="AudioVisual",
                subtitle=f"{canonical.source_mode.upper()} · {canonical.bpm} BPM",
                props={
                    "mode": canonical.source_mode,
                    "bpm": canonical.bpm,
                    "duration_sec": round(canonical.duration_sec or len(canonical.measures) * 4 * 60 / canonical.bpm, 1),
                    "measures": len(canonical.measures),
                },
                visual_payload={
                    "kind": "waveform_chroma",
                    "waveform": canonical.waveform_peaks[:48],
                    "chroma": canonical.chroma_energy[:12],
                },
            )
        )

        # 2. Central Song Node
        song_node_id = f"song::{canonical.song_id}"
        add_node(
            GraphNodeViz(
                id=song_node_id,
                label=canonical.title[:22],
                node_type="Song",
                subtitle=f"Lv.{arranged.difficulty} · {tgt_key} Major",
                props={
                    "song_id": canonical.song_id,
                    "title": canonical.title,
                    "original_key": orig_key,
                    "target_key": tgt_key,
                    "bpm": arranged.bpm,
                    "difficulty": arranged.difficulty,
                    "measures": len(arranged.measures),
                },
                visual_payload={"kind": "song_hub", "bpm": arranged.bpm, "difficulty": arranged.difficulty},
            )
        )
        edges.append(
            GraphEdgeViz(
                id=f"e_audio_song",
                source=audio_node_id,
                target=song_node_id,
                rel_type="EXTRACTED_TO",
                label="BasicPitch → Clean",
                stage=1,
            )
        )

        # 3. Original Key Node + Recommended Easy Key Nodes (with Mini 12-Key Piano Keyboard visuals!)
        orig_k_info = KEY_FALLBACK_DATA.get(orig_key, KEY_FALLBACK_DATA["C"])
        orig_key_id = f"key::{orig_key}"
        add_node(
            GraphNodeViz(
                id=orig_key_id,
                label=f"{format_key_cn(orig_key)} (原调)",
                node_type="Key",
                subtitle=f"{orig_k_info['accidentals']} 升降号 · 友好度 {orig_k_info['beginner_score']}/10",
                props=orig_k_info,
                visual_payload={
                    "kind": "mini_keyboard",
                    "key": orig_key,
                    "scale_pcs": orig_k_info["scale_pcs"],
                    "accidentals": orig_k_info["accidentals"],
                    "is_target": orig_key == tgt_key,
                },
            )
        )
        edges.append(
            GraphEdgeViz(
                id="e_song_orig_key",
                source=song_node_id,
                target=orig_key_id,
                rel_type="IN_KEY",
                label="IN_KEY",
                stage=2,
            )
        )

        # Target key if different from original
        if tgt_key != orig_key:
            tgt_info = KEY_FALLBACK_DATA.get(tgt_key, KEY_FALLBACK_DATA["C"])
            tgt_key_id = f"key::{tgt_key}"
            add_node(
                GraphNodeViz(
                    id=tgt_key_id,
                    label=f"{format_key_cn(tgt_key)} (当前)",
                    node_type="EasyKey",
                    subtitle=f"{tgt_info['accidentals']} 升降号 · 当前演奏调",
                    props=tgt_info,
                    visual_payload={
                        "kind": "mini_keyboard",
                        "key": tgt_key,
                        "scale_pcs": tgt_info["scale_pcs"],
                        "accidentals": tgt_info["accidentals"],
                        "is_target": True,
                    },
                )
            )
            edges.append(
                GraphEdgeViz(
                    id=f"e_song_tgt_key",
                    source=song_node_id,
                    target=tgt_key_id,
                    rel_type="ARRANGED_IN_KEY",
                    label="ACTIVE KEY",
                    stage=5,
                )
            )

        # Top recommended easier keys
        for rec in recommendations[:2]:
            rec_id = f"key::{rec.key}"
            add_node(
                GraphNodeViz(
                    id=rec_id,
                    label=f"{format_key_cn(rec.key)} (推荐)",
                    node_type="EasyKey",
                    subtitle=f"省 {rec.saved_accidentals} 黑键 · 友好度 {rec.beginner_score}/10",
                    props={
                        "name": rec.key,
                        "accidentals": rec.accidentals,
                        "beginner_score": rec.beginner_score,
                        "saved_accidentals": rec.saved_accidentals,
                        "desc": rec.desc,
                    },
                    visual_payload={
                        "kind": "mini_keyboard",
                        "key": rec.key,
                        "scale_pcs": rec.scale_pcs or KEY_FALLBACK_DATA.get(rec.key, {}).get("scale_pcs", []),
                        "accidentals": rec.accidentals,
                        "is_target": rec.key == tgt_key,
                    },
                )
            )
            if rec.key != orig_key:
                edges.append(
                    GraphEdgeViz(
                        id=f"e_easy_{orig_key}_{rec.key}",
                        source=orig_key_id,
                        target=rec_id,
                        rel_type="EASIER_TRANSPOSE_TO",
                        label=f"-{rec.saved_accidentals} 黑键" if rec.saved_accidentals > 0 else "友好转调",
                        stage=2,
                        props={"saved_accidentals": rec.saved_accidentals},
                    )
                )

        # 4. Real Harmonic Progression Graph (:Chord)-[:PROGRESSES_TO]->(:Chord) + Measure Sync Map!
        from backend.audio_engine import transpose_chord_symbol

        transposed_chords: List[str] = [
            transpose_chord_symbol(m.chord, orig_key, tgt_key) for m in arranged.measures
        ]
        chord_measures: Dict[str, List[int]] = {}
        chord_order: List[str] = []
        chord_patterns: Dict[str, set[str]] = {}
        chord_transitions: Dict[Tuple[str, str], int] = {}

        for idx_i, m in enumerate(arranged.measures):
            tc = transposed_chords[idx_i]
            if tc not in chord_measures:
                chord_order.append(tc)
                chord_measures[tc] = []
                chord_patterns[tc] = set()
            chord_measures[tc].append(m.idx)
            chord_patterns[tc].add(m.lh_pattern_id)
            if idx_i + 1 < len(arranged.measures):
                nxt_c = transposed_chords[idx_i + 1]
                if nxt_c != tc:
                    chord_transitions[(tc, nxt_c)] = chord_transitions.get((tc, nxt_c), 0) + 1

        # Create up to 8 primary Chord nodes (keeps graph crystal-clear even on 80-bar full songs!)
        primary_chords = chord_order[:8]
        used_patterns: set[str] = set()
        for tc in primary_chords:
            cid = f"chord::{tc}"
            roman, fn_cn = _chord_roman_function(tc, tgt_key)
            m_list = chord_measures[tc]
            add_node(
                GraphNodeViz(
                    id=cid,
                    label=f"{tc} ({roman})",
                    node_type="Chord",
                    subtitle=f"{fn_cn} · 出现 {len(m_list)} 小节",
                    props={
                        "chord": tc,
                        "roman": roman,
                        "function": fn_cn,
                        "measures": m_list[:12],
                        "count": len(m_list),
                    },
                    visual_payload={
                        "kind": "chord_card",
                        "chord": tc,
                        "roman": roman,
                        "function": fn_cn,
                        "midi_triad": _chord_midi_triad(tc),
                        "measures": m_list,
                    },
                )
            )
            edges.append(
                GraphEdgeViz(
                    id=f"e_song_chord_{tc}",
                    source=song_node_id,
                    target=cid,
                    rel_type="USES_CHORD",
                    label=f"{roman}",
                    stage=2,
                )
            )
            for pid in chord_patterns[tc]:
                used_patterns.add(pid)
                edges.append(
                    GraphEdgeViz(
                        id=f"e_chord_pat_{tc}_{pid}",
                        source=cid,
                        target=f"pat::{pid}",
                        rel_type="APPLIES_PATTERN",
                        label="伴奏织体",
                        stage=3,
                    )
                )

        # Add harmonic progression flow edges between Chord nodes (e.g. Am -> Dm -> G -> C -> F -> E -> Am)
        for (c1, c2), cnt in chord_transitions.items():
            if c1 in primary_chords and c2 in primary_chords:
                edges.append(
                    GraphEdgeViz(
                        id=f"e_prog_{c1}_{c2}",
                        source=f"chord::{c1}",
                        target=f"chord::{c2}",
                        rel_type="PROGRESSES_TO",
                        label=f"×{cnt}" if cnt > 1 else "→",
                        stage=3,
                        props={"count": cnt, "from": c1, "to": c2},
                    )
                )

        # Build Measure-by-Measure Live Playback Sync Map so the Neo4j Graph animates LIVE with every measure!
        measure_sync: List[Dict[str, Any]] = []
        for idx_i, m in enumerate(arranged.measures):
            tc = transposed_chords[idx_i]
            nxt_c = transposed_chords[idx_i + 1] if idx_i + 1 < len(arranged.measures) else None
            roman, fn_cn = _chord_roman_function(tc, tgt_key)
            pinfo = patterns_map.get(m.lh_pattern_id, PATTERN_FALLBACK_DATA.get(m.lh_pattern_id, PATTERN_FALLBACK_DATA["L2_POP_158"]))
            is_orig_lh = arranged.accompaniment_mode == "original_lh" and bool(m.lh_notes)
            measure_sync.append(
                {
                    "measure_idx": m.idx,
                    "section": m.section,
                    "chord": tc,
                    "next_chord": nxt_c if nxt_c != tc else None,
                    "roman": roman,
                    "function": fn_cn,
                    "chord_node_id": f"chord::{tc}",
                    "next_edge_id": f"e_prog_{tc}_{nxt_c}" if (nxt_c and nxt_c != tc) else None,
                    "pattern_node_id": f"pat::{m.lh_pattern_id}",
                    "pattern_name": "原曲真实左手 (ByteDance)" if is_orig_lh else pinfo["name"],
                    "technique_node_id": f"tech::{pinfo.get('technique', '单音平稳移位')}",
                    "technique_name": pinfo.get("technique", "单音平稳移位"),
                    "key_node_id": f"key::{tgt_key}",
                    "intervals": pinfo.get("intervals", [0]),
                    "rhythm": pinfo.get("rhythm", [4.0]),
                }
            )

        # 5. Layer 3: Either Real Transcribed Acoustic Diagnostics (when 1:1 Original LH) OR Active Neo4j Pattern!
        from music21 import pitch as m21pitch
        from backend.audio_engine import normalize_pitch_token

        is_1to1_original = arranged.accompaniment_mode == "original_lh" and any(bool(m.lh_notes) for m in arranged.measures)

        if is_1to1_original:
            # Compute REAL acoustic difficulty metrics per measure from the actual transcribed notes!
            bar_scores: List[Tuple[int, float, int, int]] = []
            max_span_all = 0
            total_poly_bars = 0
            for m in arranged.measures:
                n_cnt = 0
                bar_span = 0
                has_poly = False
                for ev in m.rh_notes + m.lh_notes:
                    if ev.pitch == "REST":
                        continue
                    toks = ev.pitch.split("+")
                    n_cnt += len(toks)
                    if len(toks) >= 2:
                        has_poly = True
                        try:
                            ms = [m21pitch.Pitch(normalize_pitch_token(t)).midi for t in toks]
                            bar_span = max(bar_span, max(ms) - min(ms))
                        except Exception:
                            pass
                if has_poly:
                    total_poly_bars += 1
                max_span_all = max(max_span_all, bar_span)
                bar_scores.append((m.idx, n_cnt + bar_span * 0.6, n_cnt, bar_span))

            hardest = sorted(bar_scores, key=lambda x: -x[1])[:3]
            hard_label = ", ".join(f"M{x[0]}" for x in hardest)
            orig_pat_id = "pat::ORIGINAL_1TO1"
            add_node(
                GraphNodeViz(
                    id=orig_pat_id,
                    label="原曲 1:1 真实双声部",
                    node_type="Pattern",
                    subtitle=f"重点难点：{hard_label} · 最大手距 {max_span_all} 半音",
                    props={
                        "mode": "original_lh",
                        "hardest_measures": [x[0] for x in hardest],
                        "max_chord_span_semitones": max_span_all,
                        "polyphonic_measures": total_poly_bars,
                        "desc": f"完整保留 ByteDance 真实扒谱（重点练琴小节：{hard_label}，实测最大同时按键跨度 {max_span_all} 半音）",
                    },
                    visual_payload={
                        "kind": "pattern_matrix",
                        "intervals": [0, 7, 12, 7, 4, 12],
                        "rhythm": [0.5, 0.5, 1.0, 0.5, 0.5, 1.0],
                        "style": "original",
                        "difficulty": 3,
                    },
                )
            )
            # Re-link chords -> ORIGINAL_1TO1 instead of synthetic patterns
            edges = [e for e in edges if e.rel_type != "APPLIES_PATTERN"]
            for tc in primary_chords:
                edges.append(
                    GraphEdgeViz(
                        id=f"e_chord_orig_{tc}",
                        source=f"chord::{tc}",
                        target=orig_pat_id,
                        rel_type="APPLIES_PATTERN",
                        label="原谱伴奏",
                        stage=3,
                    )
                )
            # Map real measured technique
            real_tech = (
                "跨八度宽距和弦" if max_span_all >= 11
                else ("复调双手声部控制" if total_poly_bars >= max(2, len(arranged.measures) // 4) else "自然抒情分解琶音")
            )
            tech_id = f"tech::{real_tech}"
            add_node(
                GraphNodeViz(
                    id=tech_id,
                    label=real_tech,
                    node_type="Technique",
                    subtitle="基于真实谱面实测诊断",
                    props={"name": real_tech, "hardest_measures": [x[0] for x in hardest]},
                    visual_payload={"kind": "technique_badge", "level": 3},
                )
            )
            edges.append(
                GraphEdgeViz(
                    id="e_orig_tech",
                    source=orig_pat_id,
                    target=tech_id,
                    rel_type="REQUIRES_TECHNIQUE",
                    label="实测难点",
                    stage=4,
                )
            )
            for ms in measure_sync:
                ms["pattern_node_id"] = orig_pat_id
                ms["pattern_name"] = "原曲 1:1 真实左手"
                ms["technique_node_id"] = tech_id
                ms["technique_name"] = f"{real_tech}（重点小节 {hard_label}）"
        else:
            for pid in sorted(used_patterns):
                pinfo = patterns_map.get(pid, PATTERN_FALLBACK_DATA.get(pid, PATTERN_FALLBACK_DATA["L1_ROOT_WHOLE"]))
                pat_id = f"pat::{pid}"
                add_node(
                    GraphNodeViz(
                        id=pat_id,
                        label=pinfo["name"],
                        node_type="Pattern",
                        subtitle=f"Lv.{pinfo['difficulty']} · 跨度 {pinfo['max_span']} 半音",
                        props=pinfo,
                        visual_payload={
                            "kind": "pattern_matrix",
                            "intervals": pinfo["intervals"],
                            "rhythm": pinfo["rhythm"],
                            "style": pinfo["style"],
                            "difficulty": pinfo["difficulty"],
                        },
                    )
                )
                tech_name = pinfo.get("technique", "单音平稳移位")
                tech_id = f"tech::{tech_name}"
                add_node(
                    GraphNodeViz(
                        id=tech_id,
                        label=tech_name,
                        node_type="Technique",
                        subtitle=f"Lv.{pinfo.get('technique_level', pinfo['difficulty'])} 核心技巧",
                        props={"name": tech_name, "level": pinfo.get("technique_level", pinfo["difficulty"])},
                        visual_payload={"kind": "technique_badge", "level": pinfo.get("technique_level", 1)},
                    )
                )
                edges.append(
                    GraphEdgeViz(
                        id=f"e_pat_tech_{pid}",
                        source=pat_id,
                        target=tech_id,
                        rel_type="REQUIRES_TECHNIQUE",
                        label="REQUIRES",
                        stage=4,
                    )
                )

        stats = self.get_db_stats()
        return GraphVizPayload(
            nodes=nodes,
            edges=edges,
            cypher_log=cypher_log or [],
            neo4j_live=self.connected,
            stats=stats,
            measure_sync=measure_sync,
        )


# Singleton graph instance
_graph_instance: Optional[Neo4jMusicGraph] = None


def get_music_graph() -> Neo4jMusicGraph:
    global _graph_instance
    if _graph_instance is None:
        _graph_instance = Neo4jMusicGraph()
    return _graph_instance
