# 码间 · 团队代码问答

选择一个 Git 仓库，用自然语言提问，查看流式答案与对应提交的代码片段。默认索引码间自身。支持 Python、C/C++/CUDA、Go、Rust、JavaScript、TypeScript、Markdown 源文件。服务按启动时的提交生成索引，引用页展示路径和行号。达到输出长度上限时回答可能截断。

## Majian-Serve v3 · 推理引擎实验分支

[源码](https://github.com/yujiazhan/majian/tree/v3-infra) · [测试方法](https://github.com/yujiazhan/majian/blob/v3-infra/BENCHMARK_V3.md) · [逐轮数据](https://github.com/yujiazhan/majian/tree/v3-infra/examples/v3)

主分支保留代码问答服务和原有实验。要运行下面的 v3 调度与 CUDA 内核，请切换到 **`v3-infra`**。

### 两路生成中途插入 980 个输入 token，会发生什么？

![真实混合步回放，紫色为 eager，绿色为动态分段图和一步预执行](examples/mixed-replay.gif)

**单卡 RTX 3090 · Qwen3-4B · FA2 · 8 倍慢放**。上方是 eager 混合步，下方开启动态分段图及一步预执行。A、B 各占一个解码位置，每个满步剩下 62 个位置处理新请求，最后一步处理 50 个。小刻度表示 A、B 各自新增的输出 token。

同一组输入，两次运行从新请求加入时对齐。第 16 步结束时，新请求拿到首个 token，混合阶段累计耗时分别为 **739.4 ms 和 286.3 ms**。三条请求完整生成的 101 个 token ID 全部一致。[逐步计时](https://github.com/yujiazhan/majian/blob/v3-infra/examples/v3/pipeline-flash2.json)来自 seed 1 的引擎实测，条内动画为插值，完成步数由记录决定。这里没有测量 HTTP 排队或网络传输。

### 单卡 8B 引擎实测

| Qwen3-8B · B=8 | 稳态 Decode | 整轮生成 |
|---|---:|---:|
| BF16 + FA2 | 381.68 tok/s | 342.03 tok/s |
| Triton W4 + INT8 KV | 461.69 tok/s | 372.77 tok/s |
| CUDA W4 + INT8 KV | **881.53 tok/s** | **660.15 tok/s** |

每条输入 128、输出 64，预热后三轮中位数。整轮含首步，不含 HTTP。CUDA W4 的整轮吞吐达到同精度 Triton 路径的 **1.77 倍**。本地 HumanEval 单样本通过数为 BF16 的 115/164、CUDA W4 + INT8 KV 的 109/164。4B 泊松流量下，动态分段图配合一步预执行没有降低 TTFT P95。[质量、延迟与复现条件](https://github.com/yujiazhan/majian/blob/v3-infra/BENCHMARK_V3.md)

```bash
git clone --branch v3-infra --single-branch https://github.com/yujiazhan/majian.git majian-v3
```

---

## 主分支项目贡献

| 技术 | 实现与验证 |
| --- | --- |
| 分块预填充、prefill/decode 交替调度、CUDA Graph | 将长输入拆成多个 prefill 步骤，在步骤之间给正在生成的请求安排 decode，并接入 CUDA Graph 回放。单张 RTX 3090 运行 Qwen3-4B 时，相比 256-token 分块的 eager 配置，768-token 分块配合 Graph 将短请求首字延迟 P95 从 **1,957 ms 降到 242 ms**，达标吞吐从 **2.56 提升到 6.35 请求/秒**。[五组同卡消融](REPORT.md) |
| 八卡分组与 TP 分片贪心解码 | 对比 TP1/2/4/8，将 TP 完整词表通信缩成每条序列每个 rank 的一个候选。64 并发时八个单卡副本整机达到 **3,303 输出 tokens/s**，8 和 32 并发时两个 TP4 副本的吞吐最高。[八卡逐轮数据](examples/eight-gpu-scaling.json) |
| 批量 IPC 传输 | 每个模型步把已生成的 token 一次发送给网关，再按请求分发。该路径默认启用，可用 `--no-batch-ipc` 对照。 |
| 下投影 INT4 / INT8 量化 | 可在单卡副本启动时压缩 Qwen3 的 MLP 下投影。打包 INT4 将这部分存储从 1.793 GB 降至 0.476 GB，动态 INT8 降至 0.897 GB。 |
| KV 块事件上报、链式前缀哈希、多副本路由 | 跟踪各副本已写入和淘汰的缓存块，结合未命中的输入长度和在途负载选择 GPU。双卡热点突发时，达标吞吐从 **10.94 提升到 12.125 请求/秒**。无共享前缀时则从 6.36 降至 5.81。主分支通过 `--routing cache-load` 启用，默认为 `tokens`。[双卡路由对照](ROUTING.md) |
| 低秩压缩、投机验证与等待拼批（可选实验） | 实现截断 SVD 分解 MLP 下投影、三元组候选的目标模型验证，以及副本空闲时的拼批窗口。SVD-512 的代码 top-1 一致数为 12/1536；投机验证在串行对照中有 18/24 条输出完全一致；等待 3 ms 在八并发下将吞吐从 336.66 降至 291.16 tokens/s。三者默认关闭。[实现、开关与质量数据](INFERENCE_EXPERIMENTS.md) |
| Git 快照索引、BM25 检索、FastAPI 流式接口、多进程推理 | 对指定提交的源码分块检索，逐 token 返回回答，引用可定位到同一提交的文件和行号。配套压测器按固定时间重放请求，记录客户端收到每个 token 的时刻，用于复现长请求插入时的输出停顿。[检索实现](app/retrieval.py) · [压测工具](benchmarks/replay.py) |

达标吞吐指每秒完成的请求中，同时满足首字延迟 ≤ 2 秒、生成期间最大相邻 token 间隔 ≤ 150 ms 的请求数。

## Quick start

Use Linux, Python 3.12 and a CUDA development environment with compatible PyTorch, Triton and FlashAttention 2. In a fresh checkout:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf download Qwen/Qwen3-4B --local-dir models/Qwen3-4B
mkdir -p results
./run.sh --groups 0 --chunk 768 --cuda-graph
```

Open http://127.0.0.1:8765 and ask a question about the indexed Git repository. Use `--repo` to select a different checkout.

## 已测性能

Qwen3-4B，单张 RTX 3090。三轮固定到达序列，每轮 12 个请求，短输入 64、长输入 2048，每个请求输出 48 tokens。旧交替调度的 256-token 分块与 768-token 分块加 decode CUDA Graph 相比，短请求首字 P95 从 1957 ms 降至 242 ms，输出停顿 P95 从 96 ms 变为 102 ms，达标吞吐从 2.56 提高到 6.35 请求/s。完整条件与消融见 [实验报告](REPORT.md)。

![单卡首字与输出停顿对照](examples/latency.svg)

[两组原始重放数据](examples/)包含每个请求的输出 token 与客户端时间戳。

## 八张 RTX 3090 怎么分组

在 yjz05 上运行 Qwen3-4B BF16，**64 并发优先用八个单卡副本**。每个副本独立做连续批处理，整机输出吞吐为 **3,303 tokens/s**，约为同负载单卡的 **4.09 倍**。在 8 和 32 并发两档，两个 TP4 副本的输出吞吐最高。如果更看重首 token 延迟，八个单卡副本在三档中都最快。

| 八卡布局 | 8 并发 | 32 并发 | 64 并发 | 64 并发首 token P95 | 64 并发端到端 P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单卡基线 | 473 | 786 | 807 | 1,334 ms | 3,772 ms |
| 8 个 TP1 副本 | 583 | 1,879 | 3,303 | 263 ms | 897 ms |
| 4 个 TP2 副本 | 711 | 2,250 | 2,476 | 340 ms | 1,174 ms |
| 2 个 TP4 副本 | 868 | 2,319 | 2,040 | 558 ms | 1,270 ms |
| 1 个 TP8 副本 | 657 | 1,123 | 1,164 | 1,158 ms | 2,609 ms |

前三列是整机每秒输出 token 数。每个请求在同一轮开始时发出，输入按 3∶1 混合 64 与 512 个伪随机 token，各生成 48 个 token。每档先预热，再以三组固定种子测三轮，表中取中位数。计时覆盖本机 HTTP 流式接口、排队、推理和文本解码。代码检索与提示模板不在计时范围内。所有八卡配置独占同一台机器，使用 PCIe 互联、BF16、贪心解码、fair 调度、768-token 分块和 decode CUDA Graph。32 并发时 TP4 比 TP2 的吞吐高约 3%，但首 token P95 分别是 325 和 214 ms。[逐轮吞吐、延迟与 token ID](examples/eight-gpu-scaling.json)

**TP 通信优化。** 贪心解码时，各 rank 在本地词表分片求最大值，只向 rank 0 发送每条序列的候选分数和全局 token ID（8 字节）。rank 0 选出全局最大值，遇到并列分数取最小 token ID。同一 TP 布局下，64 并发吞吐相较完整词表 gather 分别提高 **7.2%（TP2）、1.8%（TP4）、4.3%（TP8）**。每种 TP 布局用两个固定提示各生成 32 个 token，优化前后 192 个位置全部一致。压测接口还将词表大小缓存在启动阶段，消除了网关在请求排队时反复查询词表的开销。两组 TP 消融都使用这一修正。

部署和复测可以使用以下命令。布局名中的前一个数字表示副本数。

```bash
# 高并发吞吐优先
./run.sh --groups 8x-tp1 --policy fair --chunk 768 --cuda-graph

# 在空闲八卡上逐组启动、压测和关闭实例
for layout in 8x-tp1 4x-tp2 2x-tp4 1x-tp8; do
    python -m benchmarks.scaling --groups "$layout" --out "results/$layout.json"
done

# 完整词表 gather 对照
python -m benchmarks.scaling --groups 4x-tp2 --full-vocab-gather --out results/tp2-full.json
```

## 批量传输与权重精度

默认使用 BF16 权重，并按模型步合并进程间的流式输出，客户端仍按请求接收 token。显存受限时可在启动命令后添加 `--compression int4` 或 `--compression int8`。这两个选项支持 TP1 和多个独立的单卡副本，需要当前 CUDA 构建提供对应的 PyTorch 算子。启动时先加载原权重再转换，释放的空间可用于 KV 池。健康接口 `/health` 返回生效模式和每个副本下投影转换前后的字节数。

单张 RTX 3090 的首轮实验中，批量 IPC 将八并发吞吐从 336.66 提高到 366.05 输出 tokens/s。INT4 节省下投影存储最多，八并发吞吐为 284.24 tokens/s；INT8 为 326.52。对 1,536 个仓库代码位置做教师强制对照，INT4 和 INT8 与 BF16 首选 token 的一致率分别为 93.9% 和 96.5%。结果来自固定短请求，存储数字只覆盖下投影。[实验与逐轮数据](INFERENCE_EXPERIMENTS.md)

正式版复测使用同一张 RTX 3090，每轮 8 条短提示，每条生成 32 tokens，取三轮中位数。八并发吞吐由 336.73 升至 341.92 tokens/s（+1.5%），首 token 延迟 P95 从 385.18 降至 378.12 ms。逐请求对比两种传输模式的完整 token ID 序列，串行 24/24 条完全一致，八并发 24/24 条完全一致。两次实验的提升幅度不同。[正式版逐轮指标](examples/serving-ipc.json)

空闲卡上运行 `python -m benchmarks.batch_ipc --gpu 0` 可对比正式版两种传输方式。压测脚本将记录每个请求的生成序列和每轮指标。

## 调度与部署

- `--policy baseline` 使用原始 prefill 优先策略。
- `--policy chunk --chunk 256` 在长短请求争用时限制每轮 prefill 的 token 数。
- `--policy fair --chunk 256` 在此基础上交替给 prefill 和 decode 执行机会。小 chunk 往往缩短生成停顿，也可能提高排队延迟。
- `--groups 6/7` 在两张 GPU 上分别放置一个副本，`--groups 6,7` 在同一对卡上放置一个 TP2 副本。八卡对应 `0/1/2/3/4/5/6/7` 和 `0,1/2,3/4,5/6,7`。
- `--routing tokens` 选择已分配 token 预算最小的副本，预算为在途请求的输入长度与最大输出长度之和，在请求结束时释放。`--routing round-robin` 启用轮询。每个副本独立使用 GPU、通信组和共享内存。
- 单次请求的输入与输出预算合计上限为 4096 tokens。服务默认仅监听 loopback。当前版本适合通过 SSH 使用的可信小团队。

## 验收与压测

```bash
python -m unittest discover -s tests -v
python -m benchmarks.retrieval_eval
./run.sh --groups 0 --benchmark
# 在另一个服务器终端中运行
python -m benchmarks.replay --out results/replay.json
python -m benchmarks.timeline --out results/timeline.json
```

压测接口仅在传入 `--benchmark` 时启用。重放器固定每轮随机种子、请求到达间隔、输入 token 序列及输出长度，使用客户端收到的 token 事件计时。默认每轮 12 个请求，短输入 64、长输入 2048，每请求生成 48 tokens，间隔 90 ms，共三轮。Goodput 计入 TTFT ≤ 2 秒、单请求最大输出间隔 ≤ 150 ms 的请求，再除以整轮时长。先计算各轮 P95，再取三轮中位数。结果保留每个输入长度和每个输出 token 的时间戳。真实代码问答的检索、模板化和文本输出需另测。

空闲两卡时可运行 `python -m benchmarks.compare --devices 6,7 --full`。八卡全部可用时传 `--devices 0,1,2,3,4,5,6,7`。工具逐个启动服务配置，重放同样的负载，结束后关闭本次实例。每个配置需要足够的空闲显存。环境变量、机器拓扑与已经完成的实测结果见 `results/` 和 `REPORT.md`。

## 源码入口

| 文件 | 作用 |
| --- | --- |
| app/retrieval.py | 按固定 Git 提交分块并以 BM25 检索 |
| app/serve.py | 生成提示词、接收问题并输出引用与 token 事件 |
| app/workers.py | 副本进程、负载选择、流式与断连取消 |
| nanovllm/engine/scheduler.py | prefill 预算及 decode 调度 |
| benchmarks/reference.py | 用 Transformers 的教师强制前向验证贪心输出 |
| benchmarks/profile_engine.py | 生成 PyTorch profiler 时间线和 KV block 使用记录 |

引擎来源、原始提交与修改范围见 UPSTREAM，许可证见 LICENSE.nano-vllm。

## 交互延迟优化

单卡启动示例为 `./run.sh --groups 0 --policy interactive --chunk 768 --cuda-graph`。在同一轮 prefill 中，如果队首剩余长度超过阈值，调度器可提前处理一个可分配且不超过 min(256, chunk) tokens 的新请求。每次提前后，下一轮 prefill 按队首顺序执行。decode 继续与 prefill 交替。

`--cuda-graph` 对 decode 使用预捕获图，prefill 继续使用 eager。捕获需要额外的启动时间与显存。当前组合在单卡经过并发输出校验。服务健康端点返回 policy、chunk 和 cuda_graph，可用于确认实际配置。

在空闲卡执行 `python -m benchmarks.compare --interactive --devices 6 --port 8773` 复现同卡消融。启动带 `--benchmark` 的实例后，可执行 `python -m benchmarks.graphcheck --url http://localhost:8773 --out results/graphcheck.json`。报告和原始数据位置见 REPORT.md。
