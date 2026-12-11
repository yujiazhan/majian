# 多副本缓存路由对照

两张 RTX 3090 各运行一个 Qwen3-4B BF16 副本，分块 768、decode CUDA Graph。每种策略按同一顺序运行 3 轮，每轮每场景先发 4 个预热请求，再测 12 个 1600-token 输入，强制生成 32 tokens。普通流量间隔 90 ms，突发流量按每组 6 请求、组间 140 ms 到达。独立输入没有共享前缀，另两组分别共享四种或一种 1536-token 前缀。SLO 为首字 ≤ 2 秒且最大输出间隔 ≤ 150 ms。

| 路由 | 场景 | 实际复用 token | 实际 prefill token | 首字 P95 ms | 停顿 P95 ms | 达标请求/s |
|---|---|---:|---:|---:|---:|---:|
| round-robin | independent | 0 | 19200 | 481.3 | 94.8 | 6.36 |
| round-robin | shared | 18432 | 768 | 139.6 | 90.8 | 8.18 |
| round-robin | burst | 18432 | 768 | 335.4 | 154.9 | 10.80 |
| tokens | independent | 0 | 19200 | 482.5 | 95.3 | 6.36 |
| tokens | shared | 18432 | 768 | 138.2 | 92.6 | 8.18 |
| tokens | burst | 18432 | 768 | 335.6 | 155.2 | 10.94 |
| cache | independent | 0 | 19200 | 490.1 | 96.8 | 6.35 |
| cache | shared | 18432 | 768 | 139.6 | 95.3 | 8.19 |
| cache | burst | 18432 | 768 | 330.0 | 151.5 | 10.49 |
| cache-load | independent | 0 | 19200 | 655.2 | 101.9 | 5.81 |
| cache-load | shared | 16896 | 2304 | 228.2 | 92.3 | 8.13 |
| cache-load | burst | 16896 | 2304 | 332.8 | 150.9 | 12.125 |

每个指标是三轮的中位数。热点突发下，纯缓存策略复用更多 token，联合策略却完成了更多达标请求。无共享前缀和均匀共享前缀下，token 路由表现更好。本次均匀流量的四个前缀与轮询顺序对齐，轮询本身就能稳定命中。本次样本支持将联合策略保留为可选项。

路由器按副本维护完整块的链式哈希，只接收实际写完的块和淘汰事件。工作进程负责最终命中核对。联合策略使用未缓存及在途 prefill token、剩余输出预算与在线观测的分阶段耗时估算负载，输出长度采用请求上限，实际排队时间会有偏差。

另以 12 道人工编写的真实仓库代码问题经过 BM25 与聊天模板计算共享上限。历史缓存无限且此前问题均可供复用时，6400 / 21459 个输入 token 可复用（29.8%）。该比例衡量工作负载的上限。逐题结果和三轮对照见 examples/。

四种策略在 108 组相同输入中有 89 组逐 token 输出完全相同。不同批形状会改变浮点计算路径，该值只描述本次回放。

```bash
mkdir -p results
for p in round-robin tokens cache cache-load; do
  python -m benchmarks.cache_routing --groups 0/1 --policy "$p" --out "results/routing-$p.json"
done
python -m benchmarks.question_overlap --out results/question-overlap.json
```
