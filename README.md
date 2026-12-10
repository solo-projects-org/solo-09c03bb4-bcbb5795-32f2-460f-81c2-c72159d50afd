# GSB 语料网关 · 字节级 BPE 分词 API

字节级 BPE（UTF-8）分词服务，解决三个问题：重扫超时、硬截断劈开多字节字符、
热更新撕裂同批。主实现为**零第三方依赖的 Node.js 服务**（`node_service/`，
Docker Compose 启动）；`app/` 下保留等价的纯标准库 Python 参考实现与对拍测试。

## 快速启动（Docker Compose）

```bash
docker compose up --build
# 服务监听 http://localhost:8000
curl -s http://localhost:8000/health
```

健康检查通过后即可调用。镜像基于 `node:22-slim`，构建不需要联网安装 npm 包
（服务只用 Node 标准库）。

本地直接运行（Node ≥ 18）：

```bash
node node_service/server.js            # 默认 0.0.0.0:8000，可用 HOST/PORT 覆盖
```

Python 参考实现（可选，行为一致）：

```bash
python3 app/server.py --port 8000
```

## 核心语义

1. **基础词元**：UTF-8 单字节占 ID `0..255`。
2. **合并表**：按递增秩加载规则 `(left, right) -> out`。加载时逐条校验：
   - 两个输入 ID 必须“已存在”——字节 `0..255` 或本表中更早规则的输出；
   - 新输出 ID 必须 `>= 256`，且不得与字节 ID / 已有输出 / 表内其他输出重复；
   - 同一有序对不得重复映射。
   任一非法/冲突 => 整表拒收，现态不变。
3. **特殊词元**：批量 `add` / `remove` 非空词元，每个成功批次把 `revision` 加一；
   空词元、ID 落入 `0..255`、与合并输出 ID 冲突、同名词元 ID 冲突、同批重复 ID、
   删除不存在的词元等 => **整批原子拒收**，`revision` 与现态均不变。
4. **同批同一修订**：一次 tokenize 请求只快照一个 `revision`，批内所有条目使用
   同一特殊词元表；并发热更新不会撕裂该批（Node 单线程 + 不可变快照）。
5. **匹配顺序**：先在原始 UTF-8 字节流上做特殊词元匹配——左起、不重叠、取最早
   起点；同一起点取最长匹配。未被特殊词元覆盖的“余段”分别做字节级 BPE：
   每一步选择当前相邻对中**秩最小**的一对合并；同秩取最左当前相邻对
   （堆键 `(rank, leftNodeIndex)`，合并复用左节点槽位，节点原下标即保持左右序）。
6. **上限与回退**：`limit` 为保留词元数上限。取前 `limit` 个词元后，若尾部落在
   一个被劈开的多字节字符中（候选字节前缀不是完整 UTF-8 序列），则把与该残缺
   尾部相交的**整段词元**回退，直到保留 ID 的字节拼接是合法 UTF-8 且止于字符边界。
   返回每条的 `total`（完整分词总数）、`ids`（保留 ID）、`fallback`（回退词元数）、
   `text`（还原文本）。注意 `fallback` 只统计因半个字符而回退的词元，不含被
   `limit` 截掉的部分。

### 任务书示例

合并表 `(97,98)->256, (98,99)->257, (256,99)->258`：

```bash
curl -s localhost:8000/api/merge-table -d '{
  "rules":[[97,98,256],[98,99,257],[256,99,258]]}'
curl -s localhost:8000/api/tokenize -d '{"text":"abcbc"}'
# => {"revision":0,"ids":[258,257],"total":2,...}
```

批量加入特殊词元 `bc -> 300`（修订号推进到 1）：

```bash
curl -s localhost:8000/api/special-tokens -d '{"add":{"bc":300}}'
curl -s localhost:8000/api/tokenize -d '{"text":"abcbc"}'
# => {"revision":1,"ids":[97,300,300],...}
```

`"测"`（UTF-8 为 `E6 B5 8B`，无匹配规则时是 3 个字节词元 `[230,181,139]`），
`limit=2` 时候选为前两个字节，恰好是 3 字节字符的残缺前缀，回退 2 个词元：

```bash
curl -s localhost:8000/api/tokenize -d '{"texts":["测"],"limit":2}'
# => results[0]: {"total":3,"ids":[],"fallback":2,"text":""}
```

## HTTP API（规范路径）

所有请求/响应均为 JSON（合并表端点也接受纯文本规则）。服务同时兼容大量常见
路径与字段别名（见下）。

### `GET /health`

```json
{"ok":true,"status":"ok","revision":0,"merge_rule_count":0,"special_token_count":0}
```

### `GET /api/state`

返回当前 `revision`、`merge_revision`、完整 `merge_rules`
（`[{left,right,id,rank}]`）与 `special_tokens`（`{词元: id}`）。

### `POST /api/merge-table`（`PUT` 亦可）

请求体支持：

```json
{"rules": [[97, 98, 256], [98, 99, 257], [256, 99, 258]]}
```

```json
{"rules": [
  {"left": 97, "right": 98, "id": 256, "rank": 0},
  {"left": 98, "right": 99, "id": 257, "rank": 1}
]}
```

也接受 `{"merges": [...]}` / `{"merge_table": [...]}`、三元组数组、
`[pair, out]`、以及纯文本（每行 `97 98 256` 或 `(97,98)->256`，可用
`Content-Type: text/plain` 直接发文本体）。未显式给 `rank` 时按加载顺序赋递增秩。
成功响应：`{"ok":true,"loaded":N,"revision":<特殊词元修订号>,"merge_revision":M}`。
校验失败返回 `400/409` 与 `{"ok":false,"error":...,"code":...,"revision":...}`，
现态不变。

### `POST /api/special-tokens`

一个批次可同时增删，**一次成功只推进一个修订号**：

```json
{
  "add": {"bc": 300, "测试": 301},
  "remove": ["old_token"]
}
```

其它等价形态：

- `{"add": [{"token":"bc","id":300}, {"text":"x","id":500}]}`
- `{"add": [["bc", 300]]}`
- `{"special_tokens": {"bc": 300}}`（整映射即增批）
- `{"operations": [{"op":"add","token":"bc","id":300},
                   {"op":"remove","token":"x"}]}`
- 省略 id 的新增会自动分配不与字节/合并输出/已有特殊 ID 冲突的 `>=256` ID。

成功响应含新 `revision`、`added:[{token,id}]`、`removed:[...]` 与最新映射。
非法/冲突整批 `400/409` 拒收，`revision` 不变。`DELETE /api/special-tokens`
支持 `{"remove":[...]}` 或 `?remove=a,b`。

### `POST /api/tokenize`

```json
{
  "texts": ["abcbc", "测", "任意 UTF-8 文本"],
  "limit": 2
}
```

- 单条也可用 `{"text":"abcbc"}`（响应顶层会镜像 `ids/total/fallback/text/revision`）。
- 每条可单独给 `limit` / `max_tokens` / `max_length`；顶层 `limit` 作为默认。
- 字节预算模式：`"max_bytes": N` 或 `"byte_limit": N`（按词元字节跨度累计）。
- 可选 `"revision": N` 钉住历史特殊词元快照（服务保留各修订快照）。

响应（大批量为流式紧凑 JSON；小请求附带更多别名字段）：

```json
{
  "ok": true,
  "revision": 1,
  "count": 2,
  "results": [
    {"index":0,"total":2,"ids":[258,257],"fallback":0,"text":"abcbc",
     "total_tokens":2,"restored_text":"abcbc", ...},
    {"index":1,"total":3,"ids":[],"fallback":2,"text":"", ...}
  ],
  "elapsed_ms": 0.42
}
```

条目字段：`total`（完整词元总数）、`ids`（保留 ID）、`fallback`（回退数）、
`text`（还原文本）；并提供 `total_tokens/token_total/length`、
`fallback_count/rollback/rolled_back`、`restored_text/restore_text/decoded_text`、
`input_chars/char_total/input_bytes/byte_total` 等标量别名；小响应另含
`token_ids/tokens/retained_ids` 数组别名与顶层 `items/data/outputs` 容器别名。
为保证 32×32KiB 性能批的耗时与内存，大响应只输出规范的单一 ID 数组副本；
需要完整别名超集可在请求中带 `"aliases": true`。

### 路径别名（均已覆盖）

- 健康：`/healthz /ready /ping`
- 状态：`/state /api/state /api/config /api/status`
- 合并表：`/merge-table /merge_table /merges /merge-rules /merge /rules`
  （均可带 `/api`、`/api/v1` 前缀，GET 读取 / POST|PUT 加载）
- 特殊词元：`/special-tokens /special_tokens /specials /special`
- 分词：`/tokenize /tokenise /encode /tokens /bpe /segment`
- 滑窗评估：`/eval/sessions`、`/ppl/sessions`、`/perplexity/sessions`（见下节）
- 重置：`POST /reset` 或 `DELETE /api/state`（清空到初始态，仅供测试）

服务还对所有响应带 `Access-Control-Allow-Origin: *` 并响应 `OPTIONS`。

## 滑窗困惑度评估 API

分片计算困惑度时，逐片硬切、重叠窗或热更词表都容易把结果算偏。本服务提供
**会话化滑窗评估**：建会话时冻结当前词表（合并表 + 特殊词元 + 修订号），之后的
热更新不影响任何在途会话；微批按篇号/片号收片，补齐后一次性收尾。

### 词表与嵌入（建会话时锁定）

- **基础词**：字节 `0..255`，建会话时必须给出恰好 `256 × D` 的有限浮点嵌入表。
- **合并词**：合并输出 ID 的嵌入 = 两条规则输入嵌入的**逐维均值**（规则按秩
  拓扑有序，输入一定已存在）。
- **特殊词**：把特殊词的字面量**仅按合并表**分词（不使用特殊 trie），其嵌入 =
  这些组成词嵌入的均值。
- 在用词表 = 256 个字节 + 全部合并输出 + 全部特殊词，softmax 始终在**整张在用
  词表**上计算。

### 滑窗与目标

窗口起点为 `0, S, 2S, …`（起点仍落在序列内），窗 `k` 覆盖
`[kS, min(kS+W, L))`。对每个目标位置 `i ≥ 1`，取**首个覆盖它的窗口**
（`k = max(0, ceil((i-W+1)/S))`），上下文为该窗内 `i` 之前词元嵌入的均值，损失
为在用词表上的负对数 softmax：

```
nll_i = log( Σ_v exp(⟨e_v, c⟩) ) − ⟨e_{x_i}, c⟩
```

上下文均值由嵌入前缀和求得，单篇复杂度 `O(L·D)`，**与 W、S 无关**。保留词元
不足 2 个的篇没有目标，损失与目标数都计 0（篇均损失定义为 0）。全局均损按
**总目标数加权**。所有求和用 Kahan 补偿，乱序/重传得到的汇总一致（差 ≤ 1e-9）。

### 端点

**`POST /api/eval/sessions`** —— 建会话（201）

```json
{
  "byte_embeddings": [[0.0], [0.0], "...共 256 行..."],
  "dim": 1,
  "window": 4,
  "stride": 2,
  "limit": 5
}
```

- `window`（W）须为 ≥2 整数；`stride`（S）须满足 `1 ≤ S < W`；`limit` 可选，
  给出则对每篇先做**整字回退截断**再评估（截断后不足 2 词即无目标）。
- 字段别名：`dim/d`、`window/w`、`stride/step/s`、`limit/max_tokens`、
  `byte_embeddings/embeddings/E` 等。
- 非法 W/S、嵌入行数不是 256、行宽与 `dim` 不符、出现 NaN/Infinity 等一律 `400`
  拒收，且不会创建任何会话。响应回显 `session_id`、锁定的 `revision`、
  `merge_revision` 与 `vocab_size`。

**`POST /api/eval/sessions/:id/batches`** —— 微批收片（原子提交）

```json
{"records": [
  {"mask": 1, "doc": 0, "part": 0, "total": 2, "text": "..."},
  {"mask": 1, "doc": 0, "part": 1, "total": 2, "bytes": "<base64>"},
  {"mask": 0, "doc": 1, "part": 0, "total": 1, "text": "忽略"}
]}
```

- 每条含 `mask`(0/1，缺省 1)、`doc`（篇号）、`part`（片号 `0..M-1`）、
  `total`（总片数 M，须 `part < total`）与 `text`。
- `mask=0` 的记录直接忽略（不校验其余字段、不占片）。
- 分片可在**任意字节边界**切（包括多字节字符中间）：JSON 字符串无法承载半个
  字符，这种切分用可选的 base64 `bytes`（别名 `b64/base64`）传输；收尾时按
  part 顺序做**字节拼接**后再整体分词。
- 同一 `(doc, part)` 用相同内容重传按去重处理、只计一次；内容不同（哈希冲突）
  或同篇 `total` 不一致 → `409` 整批拒收；`part≥total`、非法 mask、缺字段等 →
  `400` 整批拒收。**整批原子**：任一条非法，本批所有条目都不落库，会话保持原态。
- 响应给出 `accepted / duplicates / ignored_masked / docs`。

**`POST /api/eval/sessions/:id/finalize`** —— 收尾（幂等）

- 任一篇缺片 → `409 missing_shards`（响应附最多 32 个缺口），会话原样保留，补齐
  后可再次收尾。成功后会话标记为已完成，重复收尾返回同一份缓存结果；完成后再
  收片会被 `409` 拒绝。
- 响应每篇给出 `doc / parts / input_bytes / total_tokens / retained / targets /
  loss / avg_loss`，顶层给出 `total_docs / total_targets / total_loss /
  avg_loss`（按总目标数加权的全局均损；全部无目标时为 0）。

另有 `GET /api/eval/sessions`（列出会话）、`GET /api/eval/sessions/:id`（收片
状态）、`DELETE /api/eval/sessions/:id`（删除）。路径前缀 `/api`、`/api/v1` 与
根 `/eval`、`/ppl`、`/perplexity` 均可。

### 任务书示例

合并 `(173,230)->256`、特殊 `中测a -> 300`，256×1 嵌入表中仅 `E[173]=12`（其余
0），则 `E[256]=6`、`E[300]=1`（`中测a` 仅按合并表分词为
`[228,184,256,181,139,97]` 的均值）。取 `W=4,S=2,limit=5`，收
`b中测a中`（拆两片）与 `a中测留5` 两篇：第一篇保留 5 词、4 个目标，第二篇 10
词被整字回退截断到 1 词、无目标，全局加权均损 **5.847877**（容差 1e-5）。

```bash
# 1) 锁词表
curl -s localhost:8000/api/merge-table -d '{"rules":[[173,230,256]]}'
curl -s localhost:8000/api/special-tokens -d '{"add":{"中测a":300}}'
# 2) 建会话（embeddings 为 256 个 [0]，第 173 行换成 [12]）
# 3) /batches 收片 -> 4) /finalize 取 avg_loss
```

## 性能与内存（本机实测）

负载生成：16384 条合法递增秩规则（随机字节对 / 长链 / 稠密 DAG 三种画像）、
256 个特殊词元、32 条各 32KiB 文本（合计约 1 MiB），先预热再计时。

Node 服务（`node --expose-gc server.js`，本机 8 核 Linux 容器）：

| 画像 | 计时批 wall（最佳） | 服务端编码 | 说明 |
|---|---|---|---|
| random（约 26 万初始可合并边、84 万输出 ID） | ~470–600 ms | ~415 ms | 最重堆 churn |
| chain（16384 级深链） | ~240–300 ms（进程内） | — | 每文本 16384 次级联合并 |
| dense（含 CJK、复合 ID 引用） | ~220 ms（进程内） | — | 约 100 万输出 ID |

均低于 800ms 预算。流式响应使稳态 RSS 增量（相对服务就绪基线）约 **55–60 MiB**，
峰值 HWM 增量约 71 MiB（含首次预热 JIT；预热后稳态批增量远小）。复现：

```bash
node scripts/bench_node.mjs --mode http --profile all --repeats 3
node scripts/bench_node.mjs --mode inproc --profile all
```

Python 参考实现（`app/`，同样算法、含 400 例随机朴素对拍）在该规模约 1.6–2.3s，
故 Compose 主服务选用 Node。

### 滑窗评估的耗时与内存

复现：`node --expose-gc tests/bench_eval.mjs`。

- **耗时与 W/S 无关**：上下文均值走嵌入前缀和，单篇 `O(L·D)`；同一条序列在
  `W=2…1024` 间的实测耗时基本持平（波动来自 JIT，无随窗增长的趋势）。
- **1000 量级词表不溢出**：softmax 先平移最大值再取指数，大嵌入幅度下损失仍有限。
- **64 MiB 流内存**：分片以字节载荷留存，每篇只在收尾时拼接一次、逐篇释放划痕
  数组；实测 64 MiB 分片流相对其原始载荷的常驻增量约 6–7 MiB，远低于 32 MiB 预算。
- 汇总求和用 Kahan 补偿，乱序/重传的全局结果差 ≤ 1e-9。


## 测试

```bash
# 引擎语义 + 500 例与朴素贪心的随机对拍 + 截断性质（Node）
node tests/test_node_engine.mjs

# 引擎语义 + 400 例对拍（Python 参考）
python3 -I tests/test_engine.py

# 真实起服务的 HTTP 契约测试（规格全流程 / 原子拒收 / 别名 / 并发）
python3 -I tests/test_http.py --node          # 测 Node 服务（默认端口 8123）
python3 -I tests/test_http.py                 # 测 Python 参考服务

# 滑窗评估 API 的 45 项 HTTP 契约（任务书数值 / 分片 / 原子拒收 / 热更隔离 /
# 幂等收尾 / 乱序重传 / 路由别名），Node 与 Python 双实现各跑一遍
python3 -I tests/test_eval_http.py                       # Node（端口 8201）
SERVER_KIND=python EVAL_TEST_PORT=8202 \
  python3 -I tests/test_eval_http.py                     # Python 参考

# 跨语言对拍：分词 240 例、滑窗评估 60 例（Python 出基准，Node 复算）
python3 -I tests/cross_diff_gen.py && node tests/cross_diff.mjs
python3 -I tests/eval_cross_gen.py && node tests/eval_cross.mjs

# 滑窗评估性能/内存：W/S 无关耗时、1000 词表不溢出、64 MiB 流内存增量 ≤ 32 MiB
node --expose-gc tests/bench_eval.mjs
```

## 目录

```
Dockerfile              # node:22-slim 镜像
docker-compose.yml      # 一键启动，8000 端口 + 健康检查
.dockerignore
node_service/
  tokenizer.js          # 合并表校验、特殊词元 trie、堆+链表 BPE、整字回退截断
  evaluator.js          # 滑窗评估会话：锁词表、嵌入均值、滑窗 NLL、微批/收尾
  server.js             # 零依赖 HTTP 服务、路由/别名、批次快照、流式响应
  package.json
app/                    # 等价 Python 参考实现（engine.py / evaluator.py / server.py）
tests/                  # 引擎对拍、HTTP 契约、跨语言对拍与性能基准
scripts/                # 性能/内存基准（bench.py / bench_node.mjs）
```
