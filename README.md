# 🎹 AI Music to Piano

> **听辨任意音乐主旋律，由 5-Agent 协作流水线、Nebius 405B 旗舰大模型、钢琴教授 Agent 与 Neo4j 乐理知识图谱重新谱写真正动听的钢琴独奏谱。**

![AI Music to Piano Studio](frontend/assets/studio_recompose.png)

---

## 1. 项目介绍

### 项目背景与核心思路
传统的音频转 MIDI 工具往往直接输出充满碎音、错拍与刺耳撞音的原始音符，单独用钢琴弹奏时既不好听，也常常因原曲黑键过多或超八度跨度而难以演奏。

**AI Music to Piano** 采用了全新的 **「提取主旋律 → AI 重新谱曲 → 钢琴教授精修」** 范式：
1. **精准提取歌唱主旋律**：通过 ByteDance High-Res Piano（`F1=96.77%`）或 Basic Pitch ONNX 双引擎听辨原曲，结合 IOI 防倍速节拍锁定与 24 大小调自然音阶检测，提取干净、可哼唱的主旋律线。
2. **多智能体协同重谱**：调用 **Nebius Token Factory (`NousResearch/Hermes-4-405B`)** 围绕主旋律重编色彩和声进行（如 `Am9 → Am/G → Fmaj7 → Dm7 → E7sus4 → E7`）与段落呼吸，并按演奏水平注入不同织体。
3. **三个独立演奏版本**：
   - **入门演奏（Beginner / 入門演奏）**：纯净单音歌唱主旋律 + 温暖根音/五度长音低音，零基础即可上手。
   - **简单演奏（Easy / かんたん演奏）**：主旋律搭配柔和三度/六度双音 + 流行抒情分解琶音，轻松又饱满。
   - **高阶演奏（Concert / 上級演奏）**：音乐会级 2–3 声部右手和弦、副歌高潮八度齐奏、18ms 钢琴滚奏琶音与跨八度浪漫织体。
4. **沉浸式交互与演讲展示**：
   - **三幕式体验**：独立上传页 → 5-Agent 实时动画剧场（**转换期同步播放原曲 + WebAudio 实时频谱律动**）→ OSMD 五线谱 & Salamander 大三角钢琴试听工坊（支持暂停/继续/停止、原曲对比、改参数重谱、45s 预览一键升级全曲、导出 `MusicXML / MIDI`）。
   - **中 / 日 / 英三语实时切换**：全站工坊与内置 3 分钟演讲 Slide 均支持 `中文` / `日本語` / `EN` 无缝切换。

### 5-Agent 协同架构
| 阶段 | Agent 名称 | 核心引擎 | 职责 |
| :---: | :--- | :--- | :--- |
| **01** | **Melody Extractor** | ByteDance Piano / Basic Pitch + Librosa | 听辨原曲，消除延音误触发，提取干净 8 分主旋律、调性与 BPM |
| **02** | **Harmony Composer** | Nebius `NousResearch/Hermes-4-405B` | 围绕主旋律重编色彩七/九和弦、斜杠低音进行与 `Intro/Verse/Chorus/Outro` 结构 |
| **03** | **Piano Arranger** | `Hermes-4-405B` × **Neo4j GraphRAG** | 按版本检索 Neo4j 可弹织体与降黑键移调路径，编排双手声部 |
| **04** | **Piano Professor** | `Hermes-4-405B` + 音乐学院乐理守卫 | 核验主旋律-和弦协和度、消除小二度撞音、约束 `≤12` 半音手距并平滑连奏 |
| **05** | **Grand Staff Compiler** | `music21` 确定性编译 | 保证严格 4.0 拍时值与零延迟移调，注入滚奏/力度/踏板并输出 `MusicXML` 与 `MIDI` |

### Neo4j 知识图谱的作用
- **编曲期（GraphRAG 护栏）**：维护 `21` 个大小调、`9` 套分级伴奏织体与核心技巧节点，约束大模型生成真正可弹的伴奏，并沿 `(:Key)-[:EASIER_TRANSPOSE_TO]->(:Key)` 计算减少黑键的移调建议（如 `Db 大调 → C 大调` 立省 5 个黑键）。
- **播放期（实时和声联动）**：随钢琴播放实时高亮当前和弦、沿 `(:Chord)-[:PROGRESSES_TO]->(:Chord)` 预告下一和弦，并支持点击节点直接试听色彩和弦。
- **跨曲目沉淀 & 轻量降级**：每次生成自动写入本地 Neo4j 沉淀和声图谱；若未启动 Neo4j，系统会自动切换为内置内存乐理表无缝运行。

### 项目目录结构
```text
convertmusictosheet/
├── backend/
│   ├── main.py           # FastAPI 主服务、SSE 流式接口、/slides 与导出路由
│   ├── agents.py         # 5-Agent 重谱与钢琴教授精修流水线
│   ├── audio_engine.py   # 音频听辨、IOI 节拍网格、主旋律提取、music21 编译
│   ├── neo4j_graph.py    # Neo4j 图数据库读写、GraphRAG 查询与实时播放联动数据
│   ├── schemas.py        # Pydantic 数据契约
│   ├── store.py          # 会话缓存与示范曲加载
│   └── config.py         # 环境变量与模型配置
├── frontend/
│   ├── index.html        # AI Music to Piano 三幕式演奏工坊（ZH/EN/JA）
│   ├── slides.html       # 3 分钟演讲 7 页 16:9 Slide（ZH/JA/EN + 一键导出 PDF）
│   └── assets/           # 界面截图资源
├── neo4j/
│   └── seed.cypher       # 21 大小调、9 套伴奏织体与技巧知识图谱初始化脚本
├── demos/                # 2 首内置示范曲数据
├── requirements.txt      # Python 依赖列表
├── Dockerfile            # Cloud Run / 容器化部署文件
└── .env.example          # 环境变量配置模板
```

---

## 2. 本机启动方法

### 环境要求
- **Python**: `3.11`（推荐 `3.11.x`）
- **ffmpeg**: 音频解码与格式转换（macOS 可通过 `brew install ffmpeg` 安装）
- **Neo4j**（可选，推荐安装以启用实时图谱持久化；未安装时会自动降级为内置内存图谱）

### 第一步：克隆代码并创建虚拟环境
```bash
git clone <your-repo-url>
cd convertmusictosheet

# 创建 Python 3.11 虚拟环境（推荐使用 uv 或 python3.11 -m venv）
python3.11 -m venv .venv
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

> **提示**：首次使用 `ByteDance 高精度钢琴` 引擎时，后端会自动下载官方权重文件（约 164 MB）到 `~/piano_transcription_inference_data/`，请保持网络畅通；也可在页面下拉框选择 `Basic Pitch 极速通用` 引擎快速测试。

### 第二步：配置环境变量 `.env`
复制 `.env.example` 为 `.env`，并填入您的 Nebius API Key（或其他兼容 OpenAI 协议的推理接口）：

```bash
cp .env.example .env
```

编辑 `.env`：
```env
# === LLM Provider（Nebius Token Factory）===
LLM_BASE_URL=https://api.tokenfactory.nebius.com/v1/
LLM_API_KEY=your_nebius_api_key_here
LLM_MODEL=NousResearch/Hermes-4-405B

# === Neo4j（本地服务或 Neo4j Aura）===
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=suno2piano_local_pass

# === 音频处理选项 ===
ENABLE_DEMUCS=false
MAX_AUDIO_SECONDS=45
```

### 第三步：（可选）启动本地 Neo4j 服务
以 macOS Homebrew 为例：
```bash
brew install neo4j
neo4j-admin dbms set-initial-password suno2piano_local_pass
brew services start neo4j
```
后端启动时会自动检测连接并幂等执行 `neo4j/seed.cypher` 初始化乐理知识图谱。

### 第四步：启动 Web 服务
```bash
.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8080
```

启动成功后，终端会输出类似日志：
```text
AI Music to Piano v3 ready | LLM=Nebius Token Factory (NousResearch/Hermes-4-405B) | ByteDancePiano=READY | Neo4j=CONNECTED | Demos=2
Uvicorn running on http://0.0.0.0:8080
```

### 第五步：打开浏览器体验
- **在线钢琴重谱工坊**：http://localhost:8080
- **3 分钟演讲 Slide（支持中/日/英切换与一键导出 PDF）**：http://localhost:8080/slides
- **健康检查接口**：http://localhost:8080/api/health

---

### （可选）Docker / Cloud Run 启动方式
```bash
docker build -t ai-music-to-piano .
docker run -p 8080:8080 --env-file .env ai-music-to-piano
```
