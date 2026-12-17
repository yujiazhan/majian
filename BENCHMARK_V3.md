# 码间 v2 修复和 v3 实测

2026-12-17，yjz05，基线 `5e2a056`，分支 `v2-infra`。测试在共享 RTX 3090 上进行，未锁频。下文区分单算子、离线引擎、HTTP 和 PD 四种边界。[公开样本和分轮结果](examples/v3/)随分支发布。模型权重、数据和隔离环境不进入源码。

这是实验机基线和分阶段测量的记录。公开分支名为 `v3-infra`，记录中的哈希指向实验机的开发历史。公开版保留了复算需要的数值，省略部分长输出 ID、数据文件路径与机器日志。动图对应的原始 JSON 未删减。

## 先选运行方式

质量优先时保持默认 BF16。8B 单卡吞吐优先时，可显式启用 SM86 路径。首次启动从本仓库的 CUDA C++ 源文件调用 nvcc，图回放无需再次编译。非 SM86、非 BF16 或维度不对齐的投影回退到 Triton 或原精度。下面的 GPU 编号须替换为当时空闲的卡。

```bash
./run.sh --groups 0 --model models/Qwen3-8B --cuda-graph --policy unified \
  --quantization w4a16-sm86 --attn-backend triton-int8kv --block-size 16 \
  --max-model-len 4096 --max-num-seqs 8 --memory 0.88

./run.sh --groups 0 --model models/Qwen3-4B --cuda-graph --policy unified \
  --chunk 768 --overlap-decode --dynamic-mixed
```

## 8B 端到端和质量

每种 batch 用一轮同形状预热，三轮独立随机 token，每条输入 128、固定输出 64。比较中位数。稳态 decode 仅统计首 token 后的 63 步。整轮从提交 token ID 到拿到全部输出 ID，含 prefill 与首 token，排除分词、文本解码和 HTTP。码间断言前缀命中为零，vLLM 关闭前缀复用。两者均使用单卡、贪心、4096 上下文上限、8 条序列及 0.88 显存利用率。

| 引擎 | B1 稳态 tok/s | B1 整轮 tok/s | B8 首步 ms | B8 稳态 tok/s | B8 整轮 tok/s |
|---|---:|---:|---:|---:|---:|
| 码间 BF16 + FA2 | 48.25 | 47.37 | 175.45 | 381.68 | 342.03 |
| 码间 Triton W4 + INT8 KV | 88.46 | 82.99 | 281.44 | 461.69 | 372.77 |
| 码间 CUDA W4 + INT8 KV | 123.94 | 112.42 | 203.84 | 881.53 | 660.15 |
| 上一行加一步预执行 | 123.75 | 112.01 | 204.81 | 871.84 | 653.97 |
| vLLM 0.35.0 BF16 | — | 48.98 | — | — | 340.08 |

- 码间最终四组对照在 GPU 1，见 `final-*.json`。vLLM 在同机 GPU 6 的隔离环境，Torch 2.14.0+cu130，见 `vllm-tokens.json`。码间使用 Torch 2.13.0a0，FA2 2.7.4.post1 和 Triton 3.7.1。vLLM 使用其默认调度和采样后端。BF16 的 B8 差距不到 1%，不足以支持性能排名。
- 仅切换 W4 实现，B8 稳态约 1.91 倍，整轮约 1.77 倍。提前一步的六组输出与关闭时完全一致，在这个负载上没有额外吞吐收益。旧测试的 B8 负加速未在统一预热后重现，旧脚本不能单独定位原因。
- 144 个线性投影由 13.892 GB 压至 3.690 GB。BF16、Triton W4、CUDA W4 的共享池总槽位分别为 33536、200240、195104。原生路径预留工作区有成本。每条请求仍受 4096 上限约束。

### 单独拆分权重和 KV

早期同卡 GPU 6 的六组对照，见 `base-*.json`。下表每格为 B8 稳态 tok/s 与困惑度。WikiText-2 raw test 按双换行拼接，前 32768 个 token，512 长度独立上下文，右移一个 token 算交叉熵，共 32767 个目标。代码计算所有位置的 prefill logits，不能用这列单独推断长生成期间 INT8 KV 的误差。

| 投影 | FA2 BF16 | Triton BF16 | Triton INT8 KV |
|---|---:|---:|---:|
| BF16 | 389.51 / 12.885 | 390.96 / 12.894 | 392.24 / 12.841 |
| Triton W4 | 478.64 / 13.757 | 478.20 / 13.750 | 481.32 / 13.740 |

最终 CUDA W4 + INT8 KV 的困惑度为 13.751。保留了 token 序列 SHA-256。这个子集上主要精度差距来自权重量化。

HumanEval 使用原始 Python 补全、贪心、每批 8 条、上限 256、固定结束标记。BF16 + FA2 通过 115/164（70.12%），最终 CUDA W4 + INT8 KV 通过 109/164（66.46%），低 3.66 个百分点。早期内核为 107/164。单样本 pass@1 只适用于本地协议，无法单独归因于 W4 或 KV。生成与评测分开，Linux 受限子进程禁用文件打开和网络，限制 CPU 时间和内存。164 条标准解全部通过。受限环境可能拒绝额外依赖。见 he-bf.score.json 和 he-final.score.json。

## SM86 算子

- 加载时重排为每个 warp 的 16 × 32 × 32 数据布局，lane 读 uint4。每个 int32 的两个半字分别放偶数和奇数位置的 nibble。lop3 构造 BF16 的 128+q，再减去 128 并计算 q × scale + min。用 mma.sync 对 BF16 输入做 FP32 累加，分片写独立工作区后按固定顺序合并。M 为 33 到 128 时对四个 M tile 复用解包结果。
- M 大于 128 时用共享内存做解包转置，临时还原当前投影的 BF16 权重交给 cuBLAS。只保存一种长期权重布局。M=512 的 gate_up 从 1849.57 降到 1511.10 µs，仍慢于原生 BF16 的 1253.91 µs。
- `w4_final.json` 覆盖四个 8B 投影和 11 个 M，含非整 tile 的 33 和 97。每次 50 次 CUDA Graph replay，取五轮 CUDA Event 中位数。小中 M 的各 split 对逐元素反量化后 BF16 矩阵乘的最大相对 L2 为 0.002682。大 M 单独断言所有解包后的 BF16 权重相等。
- gate_up M=8 的 dispatch 为 70.86 µs，Triton 217.76 µs。用 (0.53125KN + 2M(K+N)) / 时间估算有效载荷带宽约 761 GB/s。这个公式含量化参数和输入输出，未含工作区流量。M=1 的最佳扫描点约 804 GB/s，实际 dispatch 测得 76.31 µs，约 702 GB/s。不要将扫描最优值写成稳定实测 DRAM 带宽。
- `ncu.log` 记录了 ERR_NVGPUCTRPERM，未更改驱动权限。Nsight Systems 的混合路径轨迹为 `mixed.nsys-rep`。该次采集含加载、基础版和优化版，API 汇总不能直接当作优化版分解。仍存在等待当前 token 的事件同步。
- 单流 GQA INT8 KV 页长 16，2048 起选择 32 splits 的独立图。8192 长度从 64.72 到 41.47 µs，FA2 52.76 µs，余弦 0.99995。独立全序列写入约 79.32 µs。短序列保留 16 splits。见 `attention.json`。

## 调度、缓存与网关

提前一步只在单卡贪心、图可用、下一步仍在同一私有尾页时执行。页表留在 GPU，原地递增 position、context length 和 slot，GPU 生成的 ID 直接供下一步使用。两个 pinned 缓冲和事件交替回收当前结果。调度器核对序列 ID、长度、物理尾页和顺序。EOS、取消、抢占或新到达导致不匹配时丢弃预执行结果，未确认的 token 不发布到前缀树。普通采样保留同步返回。

`--piecewise-graph` 对反复出现的一个满块形状每六层分一段，首次捕获有成本。`--dynamic-mixed` 在启动时捕获 37 个密集算子区段，attention 留在图外，同样的总 token 数可改变 decode 行数与 prefill 划分。两种策略均在未覆盖形状回退 eager。两种后端、四个种子、每个种子三条请求，逐 token 与关闭加速的引擎对比。每组丢弃第一个种子计时后，汇总剩余 step 的中位数如下，单位 ms。

| 4B 后端 | 混合步 eager | 固定分段 | 动态分段 | 普通 decode | 预执行 decode |
|---|---:|---:|---:|---:|---:|
| FA2 | 46.13 | 13.92 | 14.71 | 12.00 | 11.71 |
| Triton INT8 KV | 53.02 | 15.94 | 20.43 | 11.79 | 11.61 |

### 4B HTTP 开环

每轮 24 条，2048/64 长短混流，输出 64，泊松目标 6 req/s，chunk=768，三轮取中位。固定形状在 GPU 0 上命中 6/104 个混合步，输出 311.34 → 312.27 tok/s，TTFT P95 295.53 → 305.85 ms。动态分段在 GPU 1 的另一组实验中命中 59/103 个混合步，输出 309.08 → 310.65 tok/s，TTFT P95 289.06 → 307.56 ms，Max ITL P95 88.33 → 94.26 ms。命中统计包含预热。两组都没有显示稳定的服务收益。吞吐受请求到达率限制，建议把两种策略保持为显式选项。

v2 修订包括 L2 先锁定全部命中源页再申请 GPU 页，异常回滚和非法槽检查，并发重复前缀转为引用同一不可变页。禁止 TP 大于 1 和 CPU 换页的未实现组合。真实单槽和四槽的标记均读回 KV=1、scale=1.5。4B 压力回填 H2D 124 页，4/4 输出一致。Unified 有活跃解码时限制总步预算并轮转，冷启动上限为 min(max_num_batched_tokens, max(chunk_tokens, 2048))。混合时长不再全部归给 prefill。Qwen ByteLevel 流式解码改为增量 UTF-8 状态机，其他分词器使用兼容窗口。采样过滤按批处理。健康接口将索引 revision 和运行引擎源码摘要分开。

## PD 对照

GPU 0 到 1、2、3，预热全部链路。每轮 24 请求，交替 2048/256，输出 64，间隔 60 ms。静态 1P3D 使用 BF16 KV。发送端在同卡记录前向返回和 NCCL join 两个事件，接收端等待 scatter 完成。这里的首 token 界限是 D 端 KV 就绪且收到首 token，未计入 HTTP。

| 动态批 | 发送端剩余等待中位 ms | TTFT P95 ms | 最大 ITL P95 ms | 输出 tok/s |
|---|---:|---:|---:|---:|
| 阻塞 | 22.06 | 1678.62 | 24.45 | 401.72 |
| 逐层 | 0.17 | 1481.17 | 23.82 | 423.28 |

发送尾部不涵盖整个 PCIe 传输时间。动态到达逐 token 一致 18/24。对六条分歧固定 token 历史并复现每一步的实际 batch 大小，六处首分歧均重现，最大 logit 偏差 0.125 至 0.28125，top-2 间隔 0 或 0.125。只改变最后一步形状只能复现两处。此前各步写入的 KV 也受数值路径影响。固定 decode 和 LM Head 为 8 行后并发对照 24/24，串行 B=1 单独逐层核对有效 KV 的 SHA-256 也通过 24/24。仅校验轮使用散列，不取该轮吞吐。证据见 `pd_timed.json`、`pd_timed.replay.json`、`pd_fixed.json` 和 `pd_verify.json`。

## 复现

从项目根目录运行。下列命令以实验机的环境目录为例，其他环境请改用实际 Python 路径。PPL 和 HumanEval 需要自行准备数据和 pyarrow，vLLM 需要独立环境。下列单卡命令前先确认该卡空闲。PD 示例会自行选择 0 至 3 号卡。评测脚本会写入指定的结果目录，复跑前保留历史结果。HumanEval 生成使用排他创建，须选新文件名。

```bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export PATH="$PWD/.conda/bin:/usr/local/cuda/bin:$PATH"
export CPATH=/usr/local/cuda/include TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
d=results/verify
mkdir -p "$d"
python -m unittest discover -s tests -v
export CUDA_VISIBLE_DEVICES=0
python benchmarks/check_l2_gpu.py
python benchmarks/bench_end2end_v2.py --only l2 --out "$d/l2.json"
python benchmarks/attention_sweep.py
python benchmarks/w4_sweep.py
python benchmarks/empirical_roof.py
for a in flash2 triton-int8kv; do ATTN=$a python benchmarks/check_pipeline.py; done
for q in none w4a16; do
  for a in flash2 triton triton-int8kv; do
    python benchmarks/controlled.py --quant "$q" --attn "$a" --corpus "$d/wiki.txt" --out "$d/base-$q-$a.json"
  done
done
python benchmarks/controlled.py --quant w4a16-sm86 --attn triton-int8kv --out "$d/final-w4a16-sm86-off.json"
python benchmarks/controlled.py --quant w4a16-sm86 --attn triton-int8kv --overlap --corpus "$d/wiki.txt" --out "$d/final-w4a16-sm86-on.json"
VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn "$d/vllm-env/bin/python" benchmarks/controlled.py --quant vllm --out "$d/vllm-tokens.json"
python benchmarks/humaneval_generate.py "$d/humaneval.parquet" "$d/bf-repeat.jsonl"
python benchmarks/humaneval_generate.py "$d/humaneval.parquet" "$d/w4-repeat.jsonl" --quant w4a16-sm86 --attn triton-int8kv
python benchmarks/humaneval_score.py "$d/humaneval.parquet" "$d/bf-repeat.jsonl" "$d/w4-repeat.jsonl"
ncu --kernel-name regex:w4_tile --launch-count 1 --metrics dram__bytes_read.sum,dram__bytes_write.sum,sm__warps_active.avg.pct_of_peak_sustained_active python benchmarks/w4_sweep.py
nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=graph -o "$d/mixed-repeat" python benchmarks/check_pipeline.py
unset CUDA_VISIBLE_DEVICES
python benchmarks/bench_pd_disagg.py --verify --out "$d/pd_verify.json"
python benchmarks/bench_pd_disagg.py --out "$d/pd_timed.json"
CUDA_VISIBLE_DEVICES=0 python benchmarks/replay_pd.py "$d/pd_timed.json"
python benchmarks/bench_pd_disagg.py --fixed-decode-batch 8 --out "$d/pd_fixed.json"
for f in control dynamic; do
  extra=""
  if [ "$f" = dynamic ]; then extra="--overlap-decode --dynamic-mixed"; fi
  python benchmarks/bench_serving.py --launch --groups 1 --policy unified --chunk 768 --port 18957 --cuda-graph --extra-args="$extra" --mode poisson --qps 6 --workload long_short --num-requests 24 --output-tokens 64 --repeats 3 --out "$d/http-$f.json"
done
```

数据文件留在服务器。WikiText-2 来自本机 Salesforce/wikitext 的 wikitext-2-raw-v1 测试集。HumanEval 来自 openai/openai_humaneval 测试集。按文件顺序对应以下 SHA-256。

```text
696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83  wiki.txt
2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6  humaneval.parquet
```

隔离的 vLLM 环境位于 results/verify/vllm-env，约 8.8 GiB。实测运行时按阶段逐步加入补丁，旧 JSON 的 git 字段只反映基线，diff_sha256 不覆盖未跟踪新文件。公开分支的版本请以 GitHub commit 为准。补充脚本 empirical_roof.py 提供大块 D2D 拷贝和独立 BF16 GEMM 的参考上界，需空闲卡单独测量。
