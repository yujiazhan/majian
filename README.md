# 码间 · 团队代码问答

选择一个 Git 仓库，用自然语言提问，查看流式答案与对应提交的代码片段。默认索引码间自身。支持 Python、C/C++/CUDA、Go、Rust、JavaScript、TypeScript、Markdown 源文件。服务按启动时的提交生成索引，引用页展示路径和行号。达到输出长度上限时回答可能截断。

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

## 多副本路由

运行 `./run.sh --groups 0/1 --chunk 768 --cuda-graph --routing cache-load` 测试缓存与负载联合路由。支持轮询、token 负载、缓存优先和联合策略。[双卡实测与复现](ROUTING.md)
