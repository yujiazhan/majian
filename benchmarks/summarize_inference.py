"""Export only the numeric measurements from the inference experiments."""
import json
from pathlib import Path

from benchmarks.inference_experiments import CONFIGS


def main():
    root=Path('results')
    dense=json.loads((root/'inference-dense.json').read_text())['runs']
    report=dict(quality=json.loads((root/'compression-quality.json').read_text()),modes={})
    for mode in CONFIGS:
        data=json.loads((root/f'inference-{mode}.json').read_text())
        runs=data.pop('runs')
        data['rounds']=[{key:r[key] for key in ('single_tps','burst_tps','burst_ttft_ms')} for r in runs]
        data['exact_sequences_vs_dense']={
            name:sum(a==b for r,t in zip(dense,runs,strict=True)
                     for a,b in zip(r[name],t[name],strict=True)) for name in ('single','burst')}
        data['sequences_per_scenario']=sum(len(r['single']) for r in runs)
        report['modes'][mode]=data
    Path('examples/inference-experiments.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main()
