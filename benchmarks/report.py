"""Summarize saved runs and point readers to auditable token-level evidence."""
import json
from pathlib import Path

ROOT=Path('results')
def load(name):
    return json.loads((ROOT/f'{name}.json').read_text())


def interactive_results():
    def load_summary(name):
        return load(name)['summary']
    if not all((ROOT / f'{stem}.json').exists() for stem in ('1gpu-fair256','1gpu-fair768','1gpu-interactive768','1gpu-fair768-graph','1gpu-interactive768-graph','interactive-heldout-fair','interactive-heldout-graph')):
        return []
    measures = ['short_ttft_ms','long_ttft_ms','stall_ms','goodput','output_tps']
    rows = [
        ('交替，256，eager','1gpu-fair256'),
        ('交替，768，eager','1gpu-fair768'),
        ('短请求有限优先，768，eager','1gpu-interactive768'),
        ('交替，768，Graph','1gpu-fair768-graph'),
        ('短请求有限优先，768，Graph','1gpu-interactive768-graph'),
    ]
    report = ['## 单卡交互延迟优化','',
              '6 号 RTX 3090，Qwen3-4B BF16，三轮重放，输入与输出长度、到达序列和 SLO 同上。各指标先算每轮再取中位数。','',
              '| 调度、分块 token 数、decode 执行方式 | 短 TTFT P95 (ms) | 长 TTFT P95 (ms) | 输出停顿 P95 (ms) | 达标请求/s | 输出 tokens/s |',
              '|---|---:|---:|---:|---:|---:|']
    for name,stem in rows:
        m=load_summary(stem)
        report.append('| '+name+' | '+' | '.join(f'{m[k]:.2f}' for k in measures)+' |')
    old=load_summary('interactive-heldout-fair')
    new=load_summary('interactive-heldout-graph')
    report+=['','另外在 7 号卡复测了 18 请求、180 ms 到达间隔、64 输出 tokens 的负载，比较原 256 方案和 768 + 短请求有限优先 + Graph。'
        f'短请求 TTFT P95 为 {old["short_ttft_ms"]:.0f} → {new["short_ttft_ms"]:.0f} ms，输出停顿 P95 为 {old["stall_ms"]:.0f} → {new["stall_ms"]:.0f} ms，达标吞吐为 {old["goodput"]:.2f} → {new["goodput"]:.2f} 请求/s。','',
        'Graph 和大分块可以独立启用。分块大小影响排队与停顿，短请求绕过队首会改变服务顺序。应根据表里的独立消融选择组合。18 条并发贪心输出序列（共 108 个 token）与已保存的 Transformers 参考输出一致。这里的请求长度和内容为可复现的合成负载。','',
        '原始结果为 results/1gpu-*.json、results/interactive-heldout-*.json 和 results/interactive-reference.json。']
    return report

if __name__=='__main__':
    configs=[('6 号单卡 · 原调度','2gpu-baseline'),('6 号单卡 · 仅分块','2gpu-chunk'),
             ('6 号单卡 · 分块交替','2gpu-fair'),('6、7 号卡 · 双副本 / token 路由','2gpu-replicas'),
             ('6、7 号卡 · 双副本 / 轮询','2gpu-roundrobin'),('6、7 号卡 · TP2','2gpu-tp2'),
             ('7 号单卡 · vLLM 0.28.0 eager','vllm')]
    lines=['# 码间 · RTX 3090 实验报告','',
           'Qwen3-4B，BF16，RTX 3090。各配置预热后重放三轮，每轮 12 个请求。客户端按 90 ms 间隔开环送入固定 token 序列，短输入 64、长输入 2048，强制输出 48。短长比例 2:1。此处测量引擎与流式服务路径，代码问答的检索质量另行评估。','',
           '| 配置 | 短请求首字 P95 (ms) | 长请求首字 P95 (ms) | 最大输出间隔 P95 (ms) | 达标请求/s | 输出 tokens/s |',
           '|---|---:|---:|---:|---:|---:|']
    for label,key in configs:
        m=load(key)['summary']
        lines.append('| '+label+' | '+' | '.join(f'{m[k]:.2f}' for k in ('short_ttft_ms','long_ttft_ms','stall_ms','goodput','output_tps'))+' |')
    b=load('2gpu-baseline')['summary']
    f=load('2gpu-fair')['summary']
    r=load('2gpu-replicas')['summary']
    t=load('2gpu-tp2')['summary']
    lines+=['','同一轮中，首字 ≤ 2 秒且最大 token 间隔 ≤ 150 ms 的请求计入 goodput。表中取各轮指标的中位数，P95 使用 nearest-rank。共享服务器上三轮小样本适合复现机制，数字随其他负载、请求长度与 SLO 改变。vLLM 采用同一预生成输入和 HTTP 客户端计时，服务协议及执行实现有差异。','',
            f'单卡分块交替将生成停顿 P95 从 {b["stall_ms"]:.0f} ms 降至 {f["stall_ms"]:.0f} ms；短请求首字 P95 从 {b["short_ttft_ms"]:.0f} ms 变为 {f["short_ttft_ms"]:.0f} ms。交替执行给活跃生成请求提供了执行机会，较小的 prefill 预算拉长了新请求的等待。','',
            f'相同两张卡上，双副本 token 路由的达标吞吐为 {r["goodput"]:.2f} 请求/s，TP2 为 {t["goodput"]:.2f}。在这个装得进单卡的模型及当前并发下，优先选择独立副本。通信在因果上的占比需要独立的多卡 trace 才能量化。','',
            '## 验证材料','',
            '- results/*-timeline.svg 标出长请求 B 插入后 A 的每个 token 到达时刻。对应 JSON 保留原始时间戳。',
            '- results/trace.json.gz 可用 Perfetto 打开，含 CPU/CUDA 与 majian/prefill、majian/decode 区段。results/profile.json 记录每步的 KV block 数及 PyTorch 分配显存峰值。',
            '- results/reference.json 对照 Transformers 独立前向，输入长度 31、255、256、257、513，各验证 6 个输出 token。按服务实际输出做教师强制，保存每步 argmax 与前两名分差。',
            '- results/retrieval.json 保存维护者编写的 20 道检索题与源提交。hit@3 统计前三片段是否包含预期文件，未做团队用户盲评。',
            '- results/demo.html 离线重放真实问答的到达时间、输出文本与引用片段。模型偶尔会给出不精确的行段引用，可以展开原文核对。',
            '- results/runtime.txt、hardware.csv、topology.txt 记录环境。模型位置与运行命令见 README.md。',
            '- 0–3 号 GPU 测试期间被其他作业大量占用。8×TP1 与 4×TP2 的整机配置已提供，八卡性能需要在这些卡可用后重新测量。','']
    lines.extend(interactive_results())
    Path('REPORT.md').write_text('\n'.join(lines))
