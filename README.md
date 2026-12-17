# 码间 · Majian-Serve v3

基于 [nano-vLLM](UPSTREAM) 的 Qwen3 推理引擎与代码问答服务。在 RTX 3090 上研究混合调度、KV 缓存、低比特算子和 PCIe 多卡传输。

[快速启动](#快速启动) · [实验报告](BENCHMARK_V3.md) · [实测数据](examples/v3/) · [稳定版](https://github.com/yujiazhan/majian/tree/main)

### 两路生成中途插入 980 个输入 token，会发生什么？

![真实混合步回放，紫色为 eager，绿色为动态分段图和一步预执行](examples/mixed-replay.gif)

**单卡 RTX 3090 · Qwen3-4B · FA2 · 8 倍慢放**。上方是 eager 混合步，下方开启动态分段图及一步预执行。A、B 各占一个解码位置，每个满步剩下 62 个位置处理新请求，最后一步处理 50 个。小刻度表示 A、B 各自新增的输出 token。

同一组输入，两次运行从新请求加入时对齐。第 16 步结束时，新请求拿到首个 token，混合阶段累计耗时分别为 **739.4 ms 和 286.3 ms**。三条请求完整生成的 101 个 token ID 全部一致。[逐步计时](examples/v3/pipeline-flash2.json)来自 seed 1 的引擎实测，条内动画为插值，完成步数由记录决定。这里没有测量 HTTP 排队或网络传输。

### 8B 的速度收益来自哪里？

单张 RTX 3090，B=8，每条输入 128、输出 64。每组同形状预热一次，三轮中位数。整轮覆盖输入 ID 到全部输出 ID，稳态只统计首 token 后的 63 步。

| 权重与 KV | 首步 ms ↓ | 稳态 tok/s ↑ | 整轮 tok/s ↑ |
|---|---:|---:|---:|
| [BF16 + FA2](examples/v3/final-none-off.json) | 175.45 | 381.68 | 342.03 |
| [Triton W4 + INT8 KV](examples/v3/final-w4a16-off.json) | 281.44 | 461.69 | 372.77 |
| [CUDA W4 + INT8 KV](examples/v3/final-w4a16-sm86-off.json) | 203.84 | **881.53** | **660.15** |
| [CUDA W4 + INT8 KV + 一步预执行](examples/v3/final-w4a16-sm86-on.json) | 204.81 | 871.84 | 653.97 |

同样的 W4 权重格式和 INT8 KV 精度下，换用 [SM86 内核](nanovllm/kernels/w4_sm86.cu)及其[形状分派](nanovllm/kernels/w4_cuda.py)，整轮吞吐达到 Triton 版本的 **1.77 倍**。一步预执行在这组负载上没有额外收益。

- **质量**　[BF16 + FA2](examples/v3/he-bf.score.json) 与 [CUDA W4 + INT8 KV](examples/v3/he-final.score.json) 的 HumanEval 单样本通过数分别是 115/164 和 109/164。默认保留 BF16。
- **在线延迟**　4B 泊松混流中，[对照](examples/v3/http-control.json)和[动态分段图加预执行](examples/v3/http-dynamic.json)的 TTFT P95 分别为 289.06 和 307.56 ms。固定形状的单步加速不能直接外推到服务。
- **多卡一致性**　1P3D 动态批的 6 条首分歧都能通过[逐步回放历史批形状](examples/v3/pd_timed.replay.json)复现。固定 8 行后[并发对照](examples/v3/pd_fixed.json)为 24/24。

## 快速启动

Linux、Python 3.12、CUDA 开发环境和兼容的 PyTorch、Triton、FlashAttention 2。SM86 原生路径需要 nvcc。按可用显存和空闲 GPU 调整参数。

```bash
git clone --branch v3-infra --single-branch https://github.com/yujiazhan/majian.git
cd majian
python -m pip install -r requirements.txt
hf download Qwen/Qwen3-4B --local-dir models/Qwen3-4B
./run.sh --groups 0 --model models/Qwen3-4B --policy unified --cuda-graph
```

打开 http://127.0.0.1:8765 体验代码问答。可通过 `--repo` 选择已提交的 Git 快照。

```bash
# 无需 GPU 即可从归档计时重建 README 动图
python -m pip install Pillow
python benchmarks/render_replay.py

# 在 GPU 环境测试控制面和真实推理
mkdir -p results/verify
python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.check_pipeline

# 8B 模型需单独下载
hf download Qwen/Qwen3-8B --local-dir models/Qwen3-8B
./run.sh --model models/Qwen3-8B --groups 0 --policy unified --cuda-graph \
  --max-model-len 4096 --max-num-seqs 8 --memory 0.88 \
  --quantization w4a16-sm86 --attn-backend triton-int8kv --block-size 16
```

## 实现边界

详见 [实测与复现实验](BENCHMARK_V3.md)。[历史 v2 记录](BENCHMARK_V2.md) 保留原始数字并标注了测量局限。

| 模块 | 使用范围 |
| --- | --- |
| 调度 | Unified 合批，活跃解码时按总 token 预算轮转，空启动单独设上限。按阶段累计 token，混合步时长不更新单阶段估计。 |
| 缓存 | RadixCache 锁定整条待回迁前缀，CPU 换页限定 TP=1。INT8 页带独立 scale。 |
| 解码流水 | `--cuda-graph --overlap-decode` 在单卡贪心解码时尝试提前一步，遇到请求变化、页边界或非贪心采样回退。 |
| 混合图 | `--piecewise-graph` 针对稳定形状，`--dynamic-mixed` 复用满块的密集算子图，允许每步改变注意力批形状。两者互斥，均需单卡副本和 CUDA Graph。 |
| 低比特 | 默认 BF16。`--quantization w4a16` 使用 Triton。`--quantization w4a16-sm86` 在 SM86 BF16 对齐层上使用 CUDA C++，首次编译需要 nvcc。 |
| PD | 独立 1P 多 D 离线实验，提供有效 KV 校验、固定批对照和逐步形状回放。 |

## 代码导览

| 入口 | 阅读重点 |
|---|---|
| [Scheduler](nanovllm/engine/scheduler.py) · [ModelRunner](nanovllm/engine/model_runner.py) | 预算、切块与选择性 LM Head |
| [Pipeline](nanovllm/engine/pipeline.py) | 一步预执行、失效处理和两种图边界 |
| [RadixCache](nanovllm/engine/radix_cache.py) · [回归测试](tests/test_regressions.py) | L2 源页保护、并发前缀去重和异常回滚 |
| [Paged Attention](nanovllm/kernels/paged_attention.py) | GQA、INT8 KV 和 Split-K 归并 |
| [PD](app/disaggregated.py) · [分歧定位](benchmarks/replay_pd.py) | 逐层 NCCL 发送、接收和历史批重放 |
| [网关](app/serve.py) · [路由](app/routing.py) | OpenAI 兼容流式接口、指标和副本选择 |

保留 [nano-vLLM 的 MIT 许可](LICENSE.nano-vllm)。本分支与主分支分别维护，部分旧版实验选项仅在主分支提供。
