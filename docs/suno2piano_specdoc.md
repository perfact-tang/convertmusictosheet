# Suno2Piano — 技术规格说明书 (SpecDoc)

> **定位**：面向黑客松快速落地的 AI 钢琴编曲工作台。用户上传 Suno 生成的音乐（MP3/WAV），系统通过本地音频 AI 解析旋律与和声，结合 **Neo4j 乐理知识图谱（GraphRAG）** 与 **Nebius Token Factory（或 `ai&`）多 Agent 编曲引擎**，输出可一键切换**调号（C 调 / G 调 / F 调等）**、可调节**演奏难易度（入门 / 进阶 / 演奏级）**的交互式钢琴五线谱，并支持浏览器实时钢琴试听与 MusicXML/MIDI 导出。

---

## 1. 系统架构与技术栈

### 1.1 端到端数据流

```mermaid
flowchart LR
    UI["Frontend (index.html + OSMD + Tone.js)"] -->|Upload MP3/WAV| API["FastAPI Backend"]
    API --> Audio["Audio AI Engine (Demucs + Basic Pitch)"]
    Audio -->|Raw MIDI| M21A["music21 Analyzer (Quantize / Key / Measures)"]
    M21A -->|Canonical JSON| A1["Agent 1: Harmony & Melody Cleaner"]
    A1 -->|Clean Score JSON| Graph[("Neo4j Aura Free (Keys / Patterns / Techniques)")]
    Graph -->|GraphRAG Templates & Key Advice| A2["Agent 2: Difficulty Arranger"]
    A2 -->|Arranged JSON| A3["Agent 3: Playability Critic"]
    A3 -->|Validated JSON| M21B["music21 Compiler & Transposer"]
    M21B -->|MusicXML + Playback JSON| UI
    UI -->|Switch Key (<100ms, No LLM)| M21B
    UI -->|Switch Difficulty (Reuse Cached Audio)| A2
```

### 1.2 核心技术栈

| 层级 | 技术选型 | 职责与选型理由 |
| :--- | :--- | :--- |
| **Web 后端** | Python 3.11 + FastAPI + Uvicorn | 异步接口、静态前端托管、统一封装音频处理与 Agent 调用 |
| **音频 AI（耳朵）** | Meta `demucs` (可选开关) + Spotify `basic-pitch` | `demucs` 分离人声/伴奏并剔除鼓点；`basic-pitch` 轻量 CPU 友好，将音频转为 MIDI |
| **确定性乐理引擎** | `music21` + `pydub` + `ffmpeg` | 音频裁剪、节拍量化、定调、**零延迟算法移调**、编译标准双行钢琴谱（Grand Staff MusicXML） |
| **多 Agent LLM** | OpenAI Python SDK（兼容 **Nebius Token Factory** 与 **`ai& Inference`**） | 通过环境变量一键切换 Provider；只输出严格 JSON，不直接生成 XML |
| **图数据库** | **Neo4j Aura Free** + `neo4j` Python Driver | 存储调性黑键代价、分级左手伴奏织体模板、技巧标签，以及解析后的曲目图谱 |
| **前端界面** | 单文件 `frontend/index.html` + Tailwind CDN + **OSMD** + **Tone.js** | 零构建开销，浏览器直接渲染 MusicXML 五线谱并实时发声试听钢琴效果 |
| **运行与部署** | 本地开发优先 → **GCP Cloud Run** 单容器部署 | Cloud Run 配置 `4Gi RAM / 2 vCPU / 300s timeout`，托管于东京区域 `asia-northeast1` |

---

## 2. 项目目录结构与环境变量

### 2.1 目录树

```text
suno-to-piano/
├── .env.example
├── Dockerfile
├── requirements.txt
├── neo4j/
│   └── seed.cypher               # 乐理知识图谱初始化脚本（幂等）
├── backend/
│   ├── __init__.py
│   ├── config.py                 # 环境变量加载与校验
│   ├── schemas.py                # Pydantic 数据模型（API 与 Agent JSON 协议）
│   ├── audio_engine.py           # 裁剪 + Demucs + Basic Pitch + music21 分析/移调/编译
│   ├── neo4j_graph.py            # Neo4j 连接、GraphRAG 查询、曲目图谱写入与可视化导出
│   ├── agents.py                 # 3-Agent 编曲流水线（含 JSON 校验与兜底）
│   ├── store.py                  # 内存缓存（song_id -> CanonicalScore / ArrangedScore）+ Demo 预置
│   └── main.py                   # FastAPI 路由与静态文件挂载
├── frontend/
│   └── index.html                # 单页钢琴编曲工作台
└── demos/                        # 预置 1-2 首解析好的 JSON 兜底数据（防黑客松现场翻车）
    └── sample_pop_ballad.json
```

### 2.2 环境变量规范（`.env.example`）

```env
# === LLM Provider（默认 Nebius Token Factory，可一键切换为 ai& Inference）===
# Nebius: https://api.tokenfactory.nebius.com/v1/
# ai&:    https://api.aiand.com/v1
LLM_BASE_URL=https://api.tokenfactory.nebius.com/v1/
LLM_API_KEY=your_api_key_here
LLM_MODEL=moonshotai/Kimi-K2.5

# === Neo4j Aura Free ===
NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password

# === 音频处理控制 ===
# true: 先跑 Demucs 去除鼓点再转 MIDI（推荐，效果干净）；false: 直接跑 basic-pitch（极速模式）
ENABLE_DEMUCS=true
# 截取上传音频的最大秒数（黑客松实时演示推荐 30~45 秒）
MAX_AUDIO_SECONDS=45
```

---

## 3. 核心数据协议（`backend/schemas.py`）

为防止 LLM 产生不可解析的乐谱，所有模块间严格通过以下 Pydantic 模型传递数据：

```python
from typing import List, Literal, Optional
from pydantic import BaseModel, Field

class NoteEvent(BaseModel):
    pitch: str          # 例如 "C4", "F#4", "REST"（休止符）
    beats: float        # 拍数，例如 0.5(八分), 1.0(四分), 2.0(二分), 4.0(全音符)

class RawMeasure(BaseModel):
    idx: int            # 小节序号，从 1 开始
    melody_candidates: List[NoteEvent]
    chord_pitches: List[str]  # 该小节内检测到的伴奏音高集合

class CleanMeasure(BaseModel):
    idx: int
    section: str = "Verse"    # Intro / Verse / Chorus / Outro
    chord: str                # 标准和弦符号，如 "C", "Am", "F", "G7", "Db"
    melody: List[NoteEvent]   # 清洗后的单音主旋律，beats 总和必须为 4.0

class CanonicalScore(BaseModel):
    song_id: str
    title: str
    original_key: str         # 例如 "Db", "C", "G", "Am"
    bpm: int = Field(default=96, ge=40, le=200)
    time_signature: str = "4/4"
    measures: List[CleanMeasure]

class ArrangedMeasure(BaseModel):
    idx: int
    section: str
    chord: str
    rh_notes: List[NoteEvent] # 右手音符列表（可含单音或和弦写法如 "C4+E4"），beats 总和 = 4.0
    lh_pattern_id: str        # 必须对应 Neo4j 中的 Pattern.id
    lh_root: str              # 左手根音音高，如 "C3", "A2", "F2"

class ArrangedScore(BaseModel):
    song_id: str
    difficulty: Literal[1, 2, 3]
    target_key: str
    bpm: int
    measures: List[ArrangedMeasure]
    critic_passed: bool
    critic_notes: List[str] = []
```

---

## 4. 模块详细设计

### 4.1 音频解析与乐理编译模块（`backend/audio_engine.py`）

1. **音频预处理 (`preprocess_audio`)**
   - 使用 `pydub` / `ffmpeg` 将上传的 MP3/WAV 统一转换为单声道或立体声 44.1kHz WAV，并截取前 `MAX_AUDIO_SECONDS`（默认 45 秒）。
2. **音频 AI 转录 (`transcribe_audio_to_midi`)**
   - **当 `ENABLE_DEMUCS=true`**：调用 `demucs` (`htdemucs` 模型) 分离出 `vocals.wav`、`other.wav`、`bass.wav`（直接丢弃 `drums.wav`）。分别对 `vocals.wav`（作为主旋律轨）和 `other.wav`（作为和声轨）运行 `basic_pitch.inference.predict()` 生成两个 MIDI 对象。
   - **当 `ENABLE_DEMUCS=false`**：直接对整段 WAV 运行 `basic-pitch` 生成单个 MIDI，并在 `music21` 中按中央 C（MIDI 60 / C4）上下粗分旋律与伴奏。
3. **music21 结构化提取 (`midi_to_raw_measures`)**
   - 使用 `music21.converter.parse()` 读取 MIDI，过滤掉时长 `< 0.12` 拍的碎片噪点音符。
   - 量化到 1/2 拍（八分音符）网格，按 `4/4` 拍切分为小节列表 `List[RawMeasure]`。
   - 调用 `score.analyze('key')` 获取 `original_key`（如 `"Db"` 或 `"C"`），估算平均 BPM。
4. **确定性移调与 MusicXML 编译 (`compile_to_musicxml`)**
   - **输入**：`ArrangedScore` + 目标调 `target_key` + 从 Neo4j 查出的 `patterns_map`（包含每个 `pattern_id` 对应的 `intervals` 与 `rhythm`）。
   - **构建双行钢琴谱（Grand Staff）**：
     - 创建 `music21.stream.Score`，包含 `rh_part`（高音谱号 `TrebleClef`）和 `lh_part`（低音谱号 `BassClef`），并绑定 `instrument.Piano()`。
     - 遍历每个 `ArrangedMeasure`：
       - 右手按 `rh_notes` 写入音符/和弦（若小节总拍数不为 `4.0`，做确定性补休止符或截断兜底，确保 MusicXML 100% 合法）。
       - 左手根据 `lh_root` 与 Neo4j `Pattern` 的 `intervals`（半音偏移数组）和 `rhythm`（时值数组）程序化生成左手伴奏音符。
   - **一键移调（零 LLM 延迟）**：计算 `original_key` 到 `target_key` 的最短半音距离 `semitones`（控制在 `-6` 到 `+6` 之间避免音区过高或过低），调用 `score.transpose(semitones)` 并更新调号 `music21.key.Key(target_key)`。
   - **输出**：
     - 标准 `musicxml` 字符串（供前端 OSMD 渲染）；
     - 扁平化的 `playback_events` 数组（`[{time_sec, pitch, duration_sec, hand}]`，供前端 Tone.js 精准播放钢琴声）。

---

### 4.2 Neo4j 知识图谱模块（`neo4j/seed.cypher` & `backend/neo4j_graph.py`）

#### 初始化脚本（`neo4j/seed.cypher`）

系统启动时若图谱为空，自动执行以下幂等脚本：

```cypher
// 1. 常用大调节点（含升降号数量与新手友好度评分）
UNWIND [
  {name: 'C',  accidentals: 0, beginner_score: 10, desc: '全白键，最适合入门'},
  {name: 'G',  accidentals: 1, beginner_score: 9,  desc: '仅1个升号(F#)，手感极佳'},
  {name: 'F',  accidentals: 1, beginner_score: 9,  desc: '仅1个降号(Bb)，适合抒情曲'},
  {name: 'D',  accidentals: 2, beginner_score: 7,  desc: '2个升号，音色明亮'},
  {name: 'Bb', accidentals: 2, beginner_score: 7,  desc: '2个降号，流行常见调'},
  {name: 'A',  accidentals: 3, beginner_score: 5,  desc: '3个升号，中级难度'},
  {name: 'Eb', accidentals: 3, beginner_score: 5,  desc: '3个降号，温暖厚重'},
  {name: 'E',  accidentals: 4, beginner_score: 4,  desc: '4个升号，指法跨度大'},
  {name: 'Ab', accidentals: 4, beginner_score: 3,  desc: '4个降号，黑键较多'},
  {name: 'Db', accidentals: 5, beginner_score: 2,  desc: '5个降号，新手易弹错'},
  {name: 'F#', accidentals: 6, beginner_score: 1,  desc: '6个升号，高阶调性'}
] AS k
MERGE (n:Key {name: k.name})
SET n.accidentals = k.accidentals, n.beginner_score = k.beginner_score, n.desc = k.desc;

// 2. 分级左手伴奏织体模板（供 Agent 2 GraphRAG 检索）
UNWIND [
  {
    id: 'L1_ROOT_WHOLE', difficulty: 1, name: '入门根音长音',
    intervals: [0], rhythm: [4.0], max_span: 0,
    style: 'ballad', desc: '每小节仅弹1个低音根音，零跨度压力'
  },
  {
    id: 'L1_ROOT_FIFTH_HALF', difficulty: 1, name: '入门根音五度二分',
    intervals: [0, 7], rhythm: [2.0, 2.0], max_span: 7,
    style: 'pop', desc: '前半小节根音、后半小节五度音，稳健好听'
  },
  {
    id: 'L2_POP_158', difficulty: 2, name: '流行1-5-8分解和弦',
    intervals: [0, 7, 12, 7], rhythm: [0.5, 0.5, 1.0, 2.0], max_span: 12,
    style: 'pop', desc: '最经典的流行钢琴抒情伴奏型'
  },
  {
    id: 'L2_ALBERTI_BASS', difficulty: 2, name: '轻快阿尔贝蒂低音',
    intervals: [0, 7, 4, 7, 0, 7, 4, 7], rhythm: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], max_span: 7,
    style: 'bright', desc: '连贯流动的八分音符分解和弦'
  },
  {
    id: 'L3_WIDE_ARPEGGIO', difficulty: 3, name: '演奏级跨八度流动琶音',
    intervals: [0, 7, 12, 16, 19, 16, 12, 7], rhythm: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], max_span: 19,
    style: 'cinematic', desc: '大跨度流动琶音，营造宏大钢琴织体'
  },
  {
    id: 'L3_SYNCOPATED_POP', difficulty: 3, name: '演奏级切分律动低音',
    intervals: [0, 12, 7, 12, 16, 7], rhythm: [1.0, 0.5, 1.0, 0.5, 0.5, 0.5], max_span: 16,
    style: 'groove', desc: '带切分重音的现代流行律动左手'
  }
] AS p
MERGE (n:Pattern {id: p.id})
SET n.difficulty = p.difficulty, n.name = p.name, n.intervals = p.intervals,
    n.rhythm = p.rhythm, n.max_span = p.max_span, n.style = p.style, n.desc = p.desc;

// 3. 演奏技巧节点与关联
MERGE (t1:Technique {name: '单音平稳移位', level: 1})
MERGE (t2:Technique {name: '八度分解和弦', level: 2})
MERGE (t3:Technique {name: '跨八度快速琶音', level: 3})
MERGE (t4:Technique {name: '切分节奏控制', level: 3})

WITH t1, t2, t3, t4
MATCH (p1:Pattern {difficulty: 1}) MERGE (p1)-[:REQUIRES_TECHNIQUE]->(t1)
WITH t2, t3, t4
MATCH (p2:Pattern {difficulty: 2}) MERGE (p2)-[:REQUIRES_TECHNIQUE]->(t2)
WITH t3, t4
MATCH (p3:Pattern {id: 'L3_WIDE_ARPEGGIO'}) MERGE (p3)-[:REQUIRES_TECHNIQUE]->(t3)
WITH t4
MATCH (p4:Pattern {id: 'L3_SYNCOPATED_POP'}) MERGE (p4)-[:REQUIRES_TECHNIQUE]->(t4);
```

#### 核心图谱方法（`backend/neo4j_graph.py`）

- `recommend_easier_keys(original_key: str)`：查询 `beginner_score` 更高的调性，返回减少的黑键数与推荐文案（例如：`"原曲为 Db 大调（5 个降号），建议一键转为 C 大调，升降号减少 5 个"`）。
- `get_patterns_for_difficulty(level: int)`：按 `difficulty <= level`（优先等于 `level`）检索可用 `Pattern` 及关联 `Technique`，注入给 Agent 2 的 Prompt。
- `persist_song_arrangement(song_id, title, key, arranged: ArrangedScore)`：将本次生成的 `(:Song)-[:IN_KEY]->(:Key)` 与 `(:Song)-[:USES_PATTERN]->(:Pattern)` 实时写入 Neo4j，方便在演示时展示真实入库的知识图谱。
- `get_song_graph_viz(song_id)`：返回 `{nodes: [...], edges: [...]}` 给前端侧边栏渲染曲目乐理图谱。

---

### 4.3 多 Agent 编曲流水线（`backend/agents.py`）

所有 Agent 统一调用 `run_json_agent(system_prompt, user_payload)`，通过 `response_format={"type": "json_object"}` 强制返回 JSON，并做 Pydantic 校验与自动重试（最多 1 次）。

| Agent | 角色与职责 | 输入 | 输出与硬性约束 |
| :--- | :--- | :--- | :--- |
| **Agent 1: Harmony & Melody Cleaner** | 乐谱去噪与和声定型。清洗转录出来的碎音，为每小节规整出干净的 `melody` 与标准 `chord`，并标注 `section`（Intro/Verse/Chorus）。 | `RawMeasure[]`, `original_key`, `bpm` | `CanonicalScore` JSON。**硬性约束**：每小节 `melody` 的 `beats` 之和必须严格等于 `4.0`。 |
| **Agent 2: GraphRAG Difficulty Arranger** | 分级钢琴编曲师。结合目标难度（1/2/3）与 **Neo4j 检索出的 `Pattern` 列表**，重构右手旋律密度并为每小节选择最契合情绪的左手 `lh_pattern_id` 与 `lh_root`。 | `CanonicalScore`, `difficulty`, `neo4j_patterns` | `ArrangedMeasure[]` JSON。Lv1 去十六分音符仅留单音；Lv2 副歌加双音和声；Lv3 允许八度双音与切分。 |
| **Agent 3: Playability Critic** | 可弹性质检员。逐小节审查 Agent 2 结果：检查每小节拍数是否为 `4.0`、右手跨度是否 `<= 12` 半音、右手最低音是否高于左手最高音（不打架）。 | `ArrangedMeasure[]`, `difficulty` | `{"passed": bool, "notes": str[], "fixed_measures": [...]}`。仅返回需要修正的小节补丁。 |

> **工程兜底机制（必须实现）**：在 Agent 3 之后，`audio_engine.py` 编译前必须跑一段纯 Python 校验函数 `sanitize_measures()`——如果任何小节的 `beats` 总和仍不等于 `4.0`，或 `lh_pattern_id` 不在 Neo4j 合法列表内，由代码自动补齐/回退默认 Pattern，保证任何情况下前端都不会报 500 错误。

---

## 5. REST API 契约（`backend/main.py`）

| Method & Path | 功能说明 | 请求参数 | 关键返回字段 |
| :--- | :--- | :--- | :--- |
| `GET /` | 托管前端单页应用 | 无 | `frontend/index.html` |
| `GET /api/health` | 健康检查 | 无 | `{"status": "ok", "llm_provider": "...", "neo4j_connected": true}` |
| `GET /api/demos` | 获取预置 Demo 曲目列表 | 无 | `[{"song_id": "demo_1", "title": "...", "original_key": "Db"}]` |
| `POST /api/analyze` | 上传 Suno 音频并全链路解析 | `multipart/form-data`: `file`, `difficulty` (1/2/3), `target_key` (可选), `use_demucs` (bool) | `song_id`, `original_key`, `target_key`, `difficulty`, `musicxml`, `playback_events`, `key_recommendations`, `graph_viz`, `agent_trace` |
| `POST /api/songs/{song_id}/transpose` | **秒级切换调号（不调 LLM）** | JSON: `{"target_key": "C"}` | `target_key`, `musicxml`, `playback_events` |
| `POST /api/songs/{song_id}/rearrange` | **切换难易度（复用音频缓存，只重跑 Agent 2+3 & Neo4j）** | JSON: `{"difficulty": 1, "target_key": "C"}` | `difficulty`, `musicxml`, `playback_events`, `graph_viz`, `agent_trace` |
| `GET /api/songs/{song_id}/export/{fmt}` | 导出乐谱文件 | `fmt` = `musicxml` 或 `midi` | 对应二进制文件下载响应 |

---

## 6. 前端交互规格（`frontend/index.html`）

采用清爽深色/钢琴白高对比度 Studio 布局，单文件即可运行：

1. **顶部工具栏**
   - 音频上传拖拽区（支持 `.mp3` / `.wav`）+ **2 个“一键加载 Demo”按钮**（现场网络卡顿时秒开演示）。
   - 解析模式开关：`高质量分轨 (Demucs)` vs `极速模式 (Direct)`。
2. **核心控制条（解析完成后激活）**
   - **难度分段开关**：`Lv.1 入门新手` / `Lv.2 流行进阶` / `Lv.3 演奏级`（点击调用 `/rearrange`）。
   - **调号下拉选择器**：`原调` / `C 大调 (推荐)` / `G 大调` / `F 大调` / `D 大调` / `Eb 大调`（点击调用 `/transpose`，100ms 刷新）。
   - **试听与导出**：`播放钢琴谱` / `停止`（Tone.js `PolySynth` 或 Salamander 钢琴采样播放 `playback_events`）+ `导出 MusicXML` + `导出 MIDI`。
3. **主画布（左侧 70% 宽度）**
   - 使用 **OpenSheetMusicDisplay (OSMD)** 渲染 `musicxml`（白色纸张卡片容器，支持缩放与垂直滚动）。
4. **Neo4j GraphRAG & Agent 洞察面板（右侧 30% 宽度）**
   - **Neo4j 降难转调建议卡片**：若检测到原曲黑键多，高亮提示并提供“一键应用 C 调”按钮。
   - **GraphRAG 织体与技巧标签**：展示本次选中的 Neo4j `Pattern` 名称、所需 `Technique` 徽章，以及简洁的节点关系视图（可用轻量 SVG/Canvas 或 Vis.js CDN 绘制 `Song -> Key / Pattern -> Technique`）。
   - **多 Agent 质检日志**：展示 Agent 1（定调与小节数）、Agent 2（编曲策略）、Agent 3（可弹性质检通过状态与修正记录）。

---

## 7. 本地运行与 Cloud Run 部署指南

### 7.1 本地启动步骤

```bash
# 1. 确保系统已安装 ffmpeg
# macOS: brew install ffmpeg | Ubuntu: sudo apt-get install ffmpeg

# 2. 创建虚拟环境并安装依赖
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. 配置环境变量
cp .env.example .env
# 填入 NEBIUS（或 ai&）的 API Key 与 Neo4j Aura Free 凭据

# 4. 启动服务
uvicorn backend.main:app --reload --port 8080
# 浏览器打开 http://localhost:8080
```

### 7.2 GCP Cloud Run 部署规范

`Dockerfile` 关键要求：
- 基础镜像：`python:3.11-slim`
- 安装系统依赖：`ffmpeg`、`libsndfile1`
- 预下载 `basic-pitch` 权重（可选：在 Docker build 阶段导入一次，减少冷启动时间）
- 启动命令：`CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8080"]`

部署命令：

```bash
gcloud run deploy suno-to-piano \
  --source . \
  --region asia-northeast1 \
  --memory 4Gi \
  --cpu 2 \
  --timeout 300 \
  --allow-unauthenticated \
  --set-env-vars "LLM_BASE_URL=...,LLM_API_KEY=...,LLM_MODEL=...,NEO4J_URI=...,NEO4J_USERNAME=neo4j,NEO4J_PASSWORD=...,ENABLE_DEMUCS=false,MAX_AUDIO_SECONDS=45"
```

---

## 8. Antigravity 分阶段开发清单（Acceptance Criteria）

请按以下顺序逐步实现并验证，确保每一步都可独立运行：

- **Phase 1：最小闭环（Audio + music21 + OSMD + Tone.js）**
  - [ ] 搭建 `FastAPI` + `frontend/index.html`，跑通 MP3/WAV 上传。
  - [ ] 实现 `audio_engine.py`（先用 `ENABLE_DEMUCS=false` 跑通 `basic-pitch` → `music21` → MusicXML）。
  - [ ] 前端 OSMD 成功渲染五线谱，Tone.js 成功播放声音，`/transpose` 接口能在 200ms 内完成 C/G/F 调切换。
- **Phase 2：接入 Neo4j Aura + Nebius/ai& 三 Agent**
  - [ ] 编写 `neo4j/seed.cypher` 与 `neo4j_graph.py`，验证启动自动建图及 `recommend_easier_keys`、`get_patterns_for_difficulty` 查询正常。
  - [ ] 实现 `agents.py` 三 Agent 流水线与 `sanitize_measures()` 兜底校验，跑通 Lv.1 / Lv.2 / Lv.3 差异化编曲并验证左手织体确实随难度变化。
  - [ ] 前端右侧面板展示 Neo4j 转调建议、织体技巧图谱与 Critic 质检结果。
- **Phase 3：效果升级与演示防翻车**
  - [ ] 接入 `Demucs` 分轨开关（`ENABLE_DEMUCS=true`），对比开启前后谱面干净度。
  - [ ] 保存 1–2 首解析好的 Suno 曲目到 `demos/`，前端增加“一键加载示例”按钮。
  - [ ] 编写 `Dockerfile` 并完成本地容器测试及 GCP Cloud Run 上线。
