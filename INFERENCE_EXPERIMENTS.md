# 单卡推理实验

在同一张 RTX 3090 上运行 Qwen3-4B，BF16，交替调度，768-token prefill 和 decode CUDA Graph。每组预热后运行三轮相同的 8 道问题，每题强制输出 32 tokens。串行场景逐题发送，突发场景同时发送 8 个请求。吞吐为客户端收到的输出 tokens 除以整组耗时，首字指标为每轮 8 个请求的 nearest-rank P95，再取三轮中位数。该小样本包括代码、简答和重复文本。结果对到达时间、batch 形状和机器负载敏感。

| 配置 | 串行输出 tokens/s | 8 并发输出 tokens/s | 8 并发首字 P95 ms |
|---|---:|---:|---:|
| BF16 | 65.14 | 336.66 | 384.05 |
| 下投影 W4A16 | 68.18 | 284.24 | 565.71 |
| 下投影 W8A8 | 63.10 | 326.52 | 400.74 |
| 下投影 SVD，秩 512 | 71.47 | 351.03 | 399.20 |
| 空闲时等待 3 ms 拼批 | 62.62 | 291.16 | 497.40 |
| 同一模型步合并 IPC 输出 | 66.55 | 366.05 | 325.12 |
| 最多 4 个 n-gram 候选 | 61.43 | 327.04 | 401.41 |

## 压缩实现与质量

仅替换每层 MLP 的 down projection，模型启动后执行转换。注意力、KV 和其余权重保持 BF16。INT4 按 128 个权重分组，直接执行打包矩阵乘。INT8 按输出通道量化权重、按 token 动态量化激活，使用 INT32 累加后缩放回 BF16。低秩采用固定种子的随机截断 SVD，用两个 BF16 矩阵乘代替原投影。压缩与投机验证目前要求每个副本 TP1。INT4/INT8 算子依赖当前 PyTorch CUDA 构建支持。

| 方案 | 全部 down projection 存储（十进制 GB，含尺度） | 源代码教师强制 top-1 与 BF16 一致 | 目标 token 平均 NLL |
|---|---:|---:|---:|
| BF16 | 1.793 | 1536/1536 | 1.564 |
| W4A16 | 0.476 | 1442/1536 | 1.619 |
| W8A8 | 0.897 | 1482/1536 | 1.563 |
| SVD-512 | 0.453 | 12/1536 | 11.901 |

质量测试使用仓库四个源文件的固定切片，另有 35 个短续写目标位置。表中存储范围为被替换的权重和附属张量；服务会将释放的空间用于 KV 池，表内数字不能直接换算为进程峰值显存降幅。SVD-512 的质量退化严重。INT4 对这些层节省约 73.4% 存储，但本次八并发吞吐下降。

## 批处理和投机验证

空闲微批仅在副本没有活跃请求时等待，达到期限或队列上限即运行。批量 IPC 把同一模型步多个请求的 token 事件通过一次进程间发送传回，HTTP 侧仍按请求逐 token 流式返回。本次批量 IPC 的八并发端到端吞吐提高约 8.7%，固定等待窗口则出现退化。

投机解码在单序列贪心 decode 中从已有 token 查找三元组后继，用目标模型一次 causal forward 验证候选。只在当前已分配尾页和剩余输出额度内提议，按通过的前缀提交 KV，拒绝位置提交目标 token，EOS 后立即结束。多序列 decode 使用普通批处理。三轮共提议 138 个候选，接受 69 个。串行 24 条生成中有 18 条与 BF16 普通 decode 完全一致，突发场景为 23/24。不同验证路径存在序列差异，具体原因仍待定位；未达到严格逐 token 等价与加速的发布条件。八项回归测试覆盖接受与拒绝、EOS、页边界回收、量化矩阵乘及既有调度功能。

## 复现

```bash
./run.sh --groups 0 --chunk 768 --cuda-graph --compression int4
# 其他独立选项：--compression int8，--compression svd --rank 512，
# --batch-ipc，--batch-wait-ms 3，--spec-tokens 4
python -m unittest discover -s tests -v
python -m benchmarks.inference_experiments --gpu 0
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compression_quality
python -m benchmarks.summarize_inference
```

先关闭占用测试卡的演示实例，再运行基准。质量测试和单测使用与 run.sh 相同的 CUDA 工具链环境。逐轮测量、与密集模型的整段输出一致计数以及质量摘要见 [实验数据](examples/inference-experiments.json)。
