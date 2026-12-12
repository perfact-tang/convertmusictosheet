// 1. 常用大调与小调节点（21个调性，同调式降难推荐）
UNWIND [
  {name: 'C',   mode: 'major', accidentals: 0, beginner_score: 10, desc: '全白键大调，最适合入门', scale_pcs: [0,2,4,5,7,9,11]},
  {name: 'G',   mode: 'major', accidentals: 1, beginner_score: 9,  desc: '仅1个升号(F#)，手感极佳', scale_pcs: [7,9,11,0,2,4,6]},
  {name: 'F',   mode: 'major', accidentals: 1, beginner_score: 9,  desc: '仅1个降号(Bb)，温暖抒情', scale_pcs: [5,7,9,10,0,2,4]},
  {name: 'D',   mode: 'major', accidentals: 2, beginner_score: 7,  desc: '2个升号，音色明亮', scale_pcs: [2,4,6,7,9,11,1]},
  {name: 'Bb',  mode: 'major', accidentals: 2, beginner_score: 7,  desc: '2个降号，流行常见调', scale_pcs: [10,0,2,3,5,7,9]},
  {name: 'A',   mode: 'major', accidentals: 3, beginner_score: 5,  desc: '3个升号，中级难度', scale_pcs: [9,11,1,2,4,6,8]},
  {name: 'Eb',  mode: 'major', accidentals: 3, beginner_score: 5,  desc: '3个降号，温暖厚重', scale_pcs: [3,5,7,8,10,0,2]},
  {name: 'E',   mode: 'major', accidentals: 4, beginner_score: 4,  desc: '4个升号，指法跨度大', scale_pcs: [4,6,8,9,11,1,3]},
  {name: 'Ab',  mode: 'major', accidentals: 4, beginner_score: 3,  desc: '4个降号，黑键较多', scale_pcs: [8,10,0,1,3,5,7]},
  {name: 'Db',  mode: 'major', accidentals: 5, beginner_score: 2,  desc: '5个降号，新手易弹错', scale_pcs: [1,3,5,6,8,10,0]},
  {name: 'F#',  mode: 'major', accidentals: 6, beginner_score: 1,  desc: '6个升号，高阶调性', scale_pcs: [6,8,10,11,1,3,5]},
  {name: 'Am',  mode: 'minor', accidentals: 0, beginner_score: 10, desc: '全白键自然小调，最易上手的抒情小调', scale_pcs: [9,11,0,2,4,5,7]},
  {name: 'Em',  mode: 'minor', accidentals: 1, beginner_score: 9,  desc: '仅1个升号(F#)，经典抒情小调', scale_pcs: [4,6,7,9,11,0,2]},
  {name: 'Dm',  mode: 'minor', accidentals: 1, beginner_score: 9,  desc: '仅1个降号(Bb)，深沉戏剧化小调', scale_pcs: [2,4,5,7,9,10,0]},
  {name: 'Bm',  mode: 'minor', accidentals: 2, beginner_score: 7,  desc: '2个升号，影视/动漫常用小调', scale_pcs: [11,1,2,4,6,7,9]},
  {name: 'Gm',  mode: 'minor', accidentals: 2, beginner_score: 7,  desc: '2个降号，优雅忧郁小调', scale_pcs: [7,9,10,0,2,3,5]},
  {name: 'F#m', mode: 'minor', accidentals: 3, beginner_score: 5,  desc: '3个升号，富有张力的流行小调', scale_pcs: [6,8,9,11,1,2,4]},
  {name: 'Cm',  mode: 'minor', accidentals: 3, beginner_score: 5,  desc: '3个降号，经典悲壮小调', scale_pcs: [0,2,3,5,7,8,10]},
  {name: 'C#m', mode: 'minor', accidentals: 4, beginner_score: 4,  desc: '4个升号，进阶抒情小调', scale_pcs: [1,3,4,6,8,9,11]},
  {name: 'Fm',  mode: 'minor', accidentals: 4, beginner_score: 3,  desc: '4个降号，黑键密集小调', scale_pcs: [5,7,8,10,0,1,3]},
  {name: 'Bbm', mode: 'minor', accidentals: 5, beginner_score: 2,  desc: '5个降号，高阶黑键小调', scale_pcs: [10,0,1,3,5,6,8]}
] AS k
MERGE (n:Key {name: k.name})
SET n.mode = k.mode, n.accidentals = k.accidentals, n.beginner_score = k.beginner_score, n.desc = k.desc, n.scale_pcs = k.scale_pcs;

MATCH (hard:Key)
WITH hard
MATCH (easy:Key)
WHERE hard.mode = easy.mode AND easy.beginner_score >= 9 AND hard.accidentals > easy.accidentals
MERGE (hard)-[r:EASIER_TRANSPOSE_TO]->(easy)
SET r.saved_accidentals = hard.accidentals - easy.accidentals;

// 2. 重新谱曲三档伴奏织体库（入门演奏 Lv.1 / 简单演奏 Lv.2 / 高阶演奏 Lv.3）
// intervals 使用和弦音度数半音偏移（编译引擎会自动按大/小/七和弦智能修正三音与七音！）
UNWIND [
  {
    id: 'L1_ROOT_WHOLE', difficulty: 1, name: '入门温暖长音根音',
    intervals: [0], rhythm: [4.0], max_span: 0,
    style: 'ballad', desc: '每小节一个沉稳根音，配合踏板纯净温暖，零基础即刻上手'
  },
  {
    id: 'L1_ROOT_FIFTH_HALF', difficulty: 1, name: '入门根音五度二分',
    intervals: [0, 7], rhythm: [2.0, 2.0], max_span: 7,
    style: 'ballad', desc: '前半拍根音、后半拍纯五度，稳健优雅且充满和声共鸣'
  },
  {
    id: 'L2_BALLAD_ARPEGGIO', difficulty: 2, name: '抒情四分分解琶音',
    intervals: [0, 7, 12, 16], rhythm: [1.0, 1.0, 1.0, 1.0], max_span: 16,
    style: 'ballad', desc: '经典1-5-8-10四分抒情分解，温暖细腻、呼吸感极佳'
  },
  {
    id: 'L2_BALLAD_FLOW', difficulty: 2, name: '抒情流水1-5-8波浪',
    intervals: [0, 7, 12, 7, 12, 7], rhythm: [0.5, 0.5, 1.0, 0.5, 0.5, 1.0], max_span: 12,
    style: 'ballad', desc: '流行钢琴最动听的波浪式分解，柔和托起歌唱主旋律'
  },
  {
    id: 'L2_POP_158', difficulty: 2, name: '流行1-5-8-10抒情型',
    intervals: [0, 7, 12, 16, 12], rhythm: [0.5, 0.5, 1.0, 1.0, 1.0], max_span: 16,
    style: 'pop', desc: '饱满动人的现代流行钢琴伴奏型，层次清晰自然'
  },
  {
    id: 'L2_ALBERTI_BASS', difficulty: 2, name: '轻快流行分解低音',
    intervals: [0, 7, 12, 7, 0, 7, 12, 7], rhythm: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], max_span: 12,
    style: 'bright', desc: '连贯轻盈的八分流动织体，适合中快板明亮流行曲'
  },
  {
    id: 'L3_CONCERT_WAVE', difficulty: 3, name: '音乐会十度浪漫波浪',
    intervals: [0, 7, 12, 14, 16, 12, 7, 12], rhythm: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], max_span: 16,
    style: 'cinematic', desc: '融入九度色彩音的浪漫派流动织体，如电影配乐般深情华丽'
  },
  {
    id: 'L3_WIDE_ARPEGGIO', difficulty: 3, name: '高阶跨八度宏大琶音',
    intervals: [0, 7, 12, 16, 19, 16, 12, 7], rhythm: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], max_span: 19,
    style: 'cinematic', desc: '跨越一个半八度的宏大流动琶音，瞬间拉满副歌史诗张力'
  },
  {
    id: 'L3_SYNCOPATED_POP', difficulty: 3, name: '高阶现代切分律动',
    intervals: [0, 12, 7, 12, 16, 7], rhythm: [1.0, 0.5, 1.0, 0.5, 0.5, 0.5], max_span: 16,
    style: 'groove', desc: '带现代流行切分律动的宽音域左手，动感富有弹性'
  }
] AS p
MERGE (n:Pattern {id: p.id})
SET n.difficulty = p.difficulty, n.name = p.name, n.intervals = p.intervals,
    n.rhythm = p.rhythm, n.max_span = p.max_span, n.style = p.style, n.desc = p.desc;

// 3. 演奏技巧节点与关联
MERGE (t1:Technique {name: '单音平稳移位'}) SET t1.level = 1, t1.desc = '手位稳定，低音单音支撑';
MERGE (t2:Technique {name: '八度分解和弦'}) SET t2.level = 2, t2.desc = '流行钢琴黄金1-5-8/10分解织体';
MERGE (t3:Technique {name: '跨八度浪漫琶音'}) SET t3.level = 3, t3.desc = '宽音域流动穿指与色彩九度控制';
MERGE (t4:Technique {name: '现代切分律动'}) SET t4.level = 3, t4.desc = '双手复合律动与弱拍重音';

MATCH (p1:Pattern {difficulty: 1}) WITH p1 MATCH (t1:Technique {name: '单音平稳移位'}) MERGE (p1)-[:REQUIRES_TECHNIQUE]->(t1);
MATCH (p2:Pattern {difficulty: 2}) WITH p2 MATCH (t2:Technique {name: '八度分解和弦'}) MERGE (p2)-[:REQUIRES_TECHNIQUE]->(t2);
MATCH (p3:Pattern) WHERE p3.id IN ['L3_WIDE_ARPEGGIO', 'L3_CONCERT_WAVE'] WITH p3 MATCH (t3:Technique {name: '跨八度浪漫琶音'}) MERGE (p3)-[:REQUIRES_TECHNIQUE]->(t3);
MATCH (p4:Pattern {id: 'L3_SYNCOPATED_POP'}) WITH p4 MATCH (t4:Technique {name: '现代切分律动'}) MERGE (p4)-[:REQUIRES_TECHNIQUE]->(t4);
