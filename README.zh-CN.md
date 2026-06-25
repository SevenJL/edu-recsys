# 🎓 edu-recsys

> K12 教育视频推荐微服务  
> 基于 [X.AI Phoenix](https://github.com/xai-org/x-algorithm) (Apache 2.0) 改造 — Twitter/X "For You" 推荐算法开源版本

[English](README.md) | 中文

---

## 项目简介

一个**无状态的 Python 微服务**，当前采用“混合 MVP”实现：默认 `hybrid` 模式在没有训练好模型资产时使用确定性的教育规则排序，避免随机模型影响推荐；未来 `model` 模式用于接入训练好的双塔检索 + Grok-1 Transformer 精排资产。你的 Java 后端通过 HTTP 传入用户画像 + 候选视频 JSON，服务返回带分数、概率和推荐理由的排序结果。

```
┌──────────────┐   POST /api/v1/recommend    ┌──────────────────────┐
│  Java (PG)   │ ──────────────────────────> │  edu-recsys (Python) │
│  用户+做题数据 │  {user, history, candidates} │  ├─ 规则打分器        │
│              │ <────────────────────────── │  ├─ 推荐理由生成      │
└──────────────┘  {results: [{id,score,...}]}  │  ├─ 可选 ANN 索引     │
                                               │  └─ 预留模型路径      │
┌──────────────┐                               └──────────────────────┘
│  Go (视频)    │  (不直接调用 — Java 组装       Docker · GPU · <10ms
│  视频元数据    │   候选视频后统一请求)
└──────────────┘
```

## 快速开始

### 本地开发 (CPU)

```bash
pip install -e phoenix/
python phoenix/server.py --port 8080
```

验证：

```bash
curl -X POST http://localhost:8080/api/v1/recommend \
  -H "Content-Type: application/json" \
  -d '{"user":{"user_id":"u_001","grade":9,"preferred_subjects":[1,2,3],"weak_kp_ids":[3,4],"strong_kp_ids":[1,5]},"history":[],"candidates":[{"video_id":"v_001","subject_id":1,"kp_ids":[3],"difficulty":3,"teacher_id":"t_01","tag_ids":[1,2]}],"top_k":5}'
```

### Docker 生产部署 (GPU 推荐)

```bash
docker compose up -d
```

浏览器打开 `http://localhost:8080/docs` 查看 Swagger 交互文档。

---

## API 文档

### `POST /api/v1/recommend`

为指定用户推荐视频。服务**完全无状态** — 所有数据由调用方通过请求体传入，服务不连接数据库、不缓存、无副作用。

#### 请求参数

```jsonc
{
  "user": {
    "user_id": "u_001",              // 必填：用户唯一标识
    "grade": 9,                      // 年级：7=初一 8=初二 9=初三 10=高一 11=高二 12=高三
    "preferred_subjects": [1, 2, 3], // 偏好科目 ID 列表
    "weak_kp_ids": [3, 4, 16],       // 薄弱知识点 ID（来自做题数据）
    "strong_kp_ids": [1, 5, 24]      // 已掌握知识点 ID
  },
  "history": [{                      // 观看历史（最多128条，超出自动截断）
    "video_id": "v_012",             // 视频 ID
    "subject_id": 1,                 // 科目：1=数学 2=物理 3=化学 4=生物 5=英语 6=语文 7=历史 8=地理 9=政治
    "kp_ids": [3, 4],                // 视频涉及的知识点
    "watch_ratio": 0.85,             // 完播比例 (0-1)
    "liked": true,                   // 是否点赞
    "collected": false,              // 是否收藏
    "shared": false,                 // 是否分享
    "replayed": false,               // 是否重播
    "watch_duration_sec": 1530,      // 观看时长（秒）
    "quiz_after_score": 0.72,        // 看完后的做题正确率 (0-1) ⭐ 核心指标
    "timestamp": 1719300000          // 可选：观看时间戳
  }],
  "candidates": [{                   // 候选视频（建议200-1000个）
    "video_id": "v_012",             // 视频唯一 ID
    "title": "二次函数精讲",           // 视频标题（仅用于解释性，非必填）
    "subject_id": 1,
    "grade_min": 8,                  // 适用年级下限
    "grade_max": 12,                 // 适用年级上限
    "kp_ids": [3, 4],                // 涉及知识点
    "difficulty": 3,                 // 难度：1-5
    "duration_sec": 1800,            // 时长（秒）
    "teacher_id": "t_01",            // 讲师 ID
    "tag_ids": [1, 2, 3]             // 标签 ID：1=概念讲解 2=例题精讲 3=解题技巧 4=实验演示 5=考点突破 6=易错题集 7=真题解析 8=名师课堂 9=考前冲刺 10=同步课堂
  }],
  "top_k": 20                        // 返回结果数量 (1-200)
}
```

#### 响应参数

```jsonc
{
  "results": [
    {
      "video_id": "v_012",
      "score": 2.7911,                     // 最终加权分数（越高越好）
      "retrieval_score": 0.2720,           // 双塔模型检索相似度
      "probs": {                           // 10种行为的预测概率
        "watch_complete": 0.806,           // 预测完播概率
        "quiz_improvement": 0.676,         // 预测做题进步概率 ⭐
        "like": 0.297,                     // 预测点赞概率
        "collect": 0.770,                  // 预测收藏概率
        "share": 0.721,                    // 预测分享概率
        "replay": 0.642,                   // 预测重播概率
        "follow_teacher": 0.402,           // 预测关注讲师概率
        "comment": 0.588,                  // 预测评论概率
        "skip": 0.353,                     // 预测快速跳过概率（负向）
        "not_interested": 0.352            // 预测"不感兴趣"概率（负向）
      },
      "reasons": [                         // 推荐理由
        {"type": "weak", "label": "补弱", "kps": ["二次函数"]},
        {"type": "pref", "label": "偏好科目"}
      ]
    }
  ],
  "meta": {
    "elapsed_ms": 4.2,                    // 总耗时（毫秒）
    "candidates_in": 500,                 // 传入的候选视频数
    "candidates_unique": 500,             // 去重后的候选视频数
    "retrieved": 500,                     // 参与排序的候选数
    "returned": 20,                       // 最终返回的结果数
    "scoring_mode": "rules",              // 实际使用的打分模式
    "model_loaded": false,                // 是否已加载训练好的模型资产
    "candidate_batches": 16,              // 按 candidate_len 计算的候选批次数
    "warnings": [],
    "version": "1.0.0"
  }
}
```

### `GET /health`

```json
{"status": "ok", "version": "1.0.0"}
```

### `GET /docs`

交互式 Swagger API 文档。

---

## 算法原理

### 混合 MVP 推荐架构

```
默认路径 — 规则 / hybrid fallback
  用户画像 + 观看历史 + 候选视频
  → 年级、薄弱知识点、偏好科目、历史反馈、quiz_after_score、难度、时长、已看降权
  → 10种行为伪概率
  → 加权求和 → 最终分数

预留路径 — 模型推理
  需要训练好的 retrieval/ranker checkpoint 和版本化 embedding 表。
  如果资产缺失，hybrid 自动回退规则；model 模式会明确报错。

最终分数 = 1.0×P(完播) + 1.2×P(做题进步) + 0.7×P(收藏) + 0.5×P(点赞)
          + 0.6×P(重播) + 0.4×P(关注) + 0.3×P(评论) + 0.3×P(分享)
          − 0.5×P(跳过) − 0.8×P(不感兴趣)
```

### 为什么"做题进步"权重最高 (1.2)？

教育推荐的核心目标是**学生是否真正学会了**。如果看完某视频后，对应知识点的做题正确率提升 → 视频有效 → 应该被更多推荐。这是教育推荐与社交推荐的本质区别——**学习效果是终极衡量标准**。

### Grok-1 Transformer 的候选隔离注意力

预留的模型精排阶段使用特殊的注意力掩码：
- 用户 + 历史：互相可以完整关注（因果注意力）
- 候选视频 → 用户/历史：**可以关注**
- 候选视频 → 候选视频：**不可以互相关注**（仅保留自注意力对角线）

这样确保每个候选视频的分数与其他候选无关，排序结果不受批次内其他候选影响。

---

## 行为类型完整列表

| # | 行为 | 权重 | 含义 | 数据来源 |
|---|---|---|---|---|
| 0 | `watch_complete` | **+1.0** | 观看了80%以上 | 视频播放埋点 |
| 1 | `like` | +0.5 | 点赞 | 视频交互埋点 |
| 2 | `collect` | +0.7 | 收藏/加入书签 | 视频交互埋点 |
| 3 | `share` | +0.3 | 分享给同学 | 视频交互埋点 |
| 4 | `replay` | +0.6 | 重复观看 | 视频播放埋点 |
| 5 | `follow_teacher` | +0.4 | 关注了讲师 | 视频交互埋点 |
| 6 | `comment` | +0.3 | 发表评论/提问 | 视频交互埋点 |
| 7 | `quiz_improvement` | **+1.2** ⭐ | 做题正确率提升 | 做题记录埋点 |
| 8 | `skip` | **−0.5** | 10秒内快速跳过 | 视频播放埋点 |
| 9 | `not_interested` | **−0.8** | 标记"不感兴趣" | 视频交互埋点 |

---

## 接入指南

### Java (Spring Boot)

```java
// 1. 从 PostgreSQL 查询用户画像和做题数据，拼装请求
var request = Map.of(
    "user", Map.of("user_id", userId, "grade", grade, ...),
    "history", historyList,   // 从你的 DB 查询
    "candidates", videoList,  // 从视频服务获取候选
    "top_k", 20
);

// 2. HTTP POST 到推荐服务
var response = restTemplate.postForObject(
    "http://edu-recsys:8080/api/v1/recommend",
    request,
    RecommendResponse.class
);

// 3. 按 score 降序取 Top-N
var ranked = response.getResults().stream()
    .sorted(Comparator.comparing(Result::getScore).reversed())
    .limit(10)
    .map(Result::getVideoId)
    .toList();
```

### Go

```go
type RecommendRequest struct {
    User       UserProfile      `json:"user"`
    History    []UserHistory    `json:"history"`
    Candidates []VideoCandidate `json:"candidates"`
    TopK       int              `json:"top_k"`
}

resp, err := http.Post(
    "http://edu-recsys:8080/api/v1/recommend",
    "application/json",
    bytes.NewReader(jsonBody),
)
// 解析 resp → RecommendResponse，按 Score 降序排列
```

### 调用方注意事项

1. **每次传入 200-1000 个候选视频**。默认规则打分会处理全部候选；可选 ANN/模型路径内部按批处理。
2. **传入最多 128 条观看历史**。超出部分服务自动截断。
3. **尽量传入 `quiz_after_score`**（看完后的做题正确率）。这是权重最高的行为特征。
4. **服务完全无状态**，无 Session、无缓存、无数据库。可以通过负载均衡水平扩展。

---

## 配置参数

### 服务启动参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--host` | `0.0.0.0` | 监听地址 |
| `--port` | `8080` | HTTP 端口 |
| `--reload` | `false` | 热重载（仅开发环境） |

### 模型参数 (`edu/recommender.py`)

| 参数 | 默认值 | 说明 |
|---|---|---|
| `emb_size` | 128 | 嵌入向量维度 |
| `num_layers` | 4 | Transformer 层数 |
| `num_heads` | 4 | 注意力头数 |
| `key_size` | 32 | 每个头的 Key 维度 |
| `history_len` | 128 | 最大历史序列长度 |
| `candidate_len` | 32 | 每批次最大候选数 |
| `ann_threshold` | 10000 | 候选超过此阈值切换 HNSW 索引 |

### 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `EDU_RECSYS_MODE` | `hybrid` | `rules`、`hybrid` 或 `model` |
| `EDU_RECSYS_CHECKPOINT_DIR` | 未设置 | 训练好模型资产所在目录 |

---

## 性能基准

默认规则 MVP 在本地 CPU 上的典型耗时：

| 候选视频数 | 总耗时 |
|---|---|
| 50 | ~2 ms |
| 500 | 低个位数 ms |

实际耗时取决于 Python 运行环境和请求体大小。

---

## 项目结构

```
x-algorithm/
├── Dockerfile                     Docker 镜像定义
├── docker-compose.yml             Docker Compose 配置（含 GPU 支持）
├── LICENSE                        Apache 2.0
├── README.md                      英文文档
├── README.zh-CN.md                本文档
└── phoenix/
    ├── grok.py                    Grok-1 Transformer 核心实现（RMSNorm + RoPE + GQA）
    ├── recsys_model.py            精排模型 — 10种教育行为预测 + 候选隔离注意力
    ├── recsys_retrieval_model.py  双塔检索模型 — 扩展教育特征的 CandidateTower
    ├── runners.py                 推理器 — 模型加载、初始化、前向传播封装
    ├── run_pipeline.py            CLI 命令行 demo（开发验证用）
    ├── server.py                  uvicorn 启动入口
    ├── pyproject.toml             Python 依赖声明
    └── edu/
        ├── __init__.py
        ├── actions.py             行为名称 + 权重配置
        ├── schema.py              Pydantic 请求/响应数据模型
        ├── index.py               ANN 索引封装（FAISS 或 NumPy fallback）
        ├── recommender.py         推荐编排器：规则/模型选择 → 排序 → 构建响应
        └── service.py             FastAPI 应用 + 路由定义
```

## 路线图

- [x] v1.0 — 无状态推荐 API（当前版本）
- [ ] v1.1 — 模型训练流水线（从调用方 DB 导出训练数据）
- [ ] v1.2 — 训练好的 Checkpoint 加载与推理
- [ ] v1.3 — A/B 实验框架（多臂老虎机）
- [ ] v2.0 — 在线学习（增量权重更新）

---

## 开源协议

[Apache 2.0](LICENSE) — 与原 X.AI Phoenix 项目保持一致。

## 致谢

- [X.AI Phoenix](https://github.com/xai-org/x-algorithm) — Twitter/X 推荐算法开源版本
- [Grok-1](https://github.com/xai-org/grok-1) — Phoenix 使用的 Transformer 架构
- 本项目将 Twitter 的 19 种社交行为（点赞/转发/停留…）改造为 10 种教育行为（完播/做题进步/收藏/跳过…），适配初高中学习场景
