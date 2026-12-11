"""Run ablations sequentially on the same GPU IDs and tear down each replica group."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--devices',default='6,7')
    p.add_argument('--port',type=int,default=8771)
    p.add_argument('--full',action='store_true')
    p.add_argument('--interactive',action='store_true',help='同卡对照分块、短请求调度及 CUDA Graph')
    args=p.parse_args()
    devices=args.devices.split(',')
    url=f'http://127.0.0.1:{args.port}'
    layouts=[('replicas','/'.join(devices),'fair','tokens'),('roundrobin','/'.join(devices),'fair','round-robin'),
             ('tp2','/'.join(','.join(devices[i:i+2]) for i in range(0,len(devices),2)),'fair','tokens')]
    if not args.interactive and len(devices)%2:
        p.error('使用偶数张 GPU 进行对照')
    if args.full:
        layouts.extend((s,devices[0],s,'tokens') for s in ('baseline','chunk','fair'))
    runs=[(label,groups,policy,routing,[]) for label,groups,policy,routing in layouts]
    if args.interactive:
        if len(devices)!=1:
            p.error('交互优化对照需要一张 GPU')
        runs=[
            (label,devices[0],policy,'tokens',flags)
            for label,policy,flags in [
                ('fair256','fair',[]),
                ('fair768','fair',['--chunk','768']),
                ('interactive768','interactive',['--chunk','768']),
                ('interactive768-graph','interactive',['--chunk','768','--cuda-graph']),
                ('fair768-graph','fair',['--chunk','768','--cuda-graph']),
            ]
        ]
    for label,groups,policy,routing,flags in runs:
        label=f'{len(devices)}gpu-{label}'
        with open(f'results/{label}.log','w') as log:
            proc=subprocess.Popen(['./run.sh','--groups',groups,'--policy',policy,'--routing',routing,
                                   '--port',str(args.port),'--benchmark',*flags],stdout=log,stderr=subprocess.STDOUT)
            try:
                for _ in range(180):
                    if proc.poll() is not None:
                        raise RuntimeError(f'{label} server exited')
                    try:
                        with urlopen(url+'/health',timeout=2) as r:
                            status=json.load(r)
                    except OSError:
                        time.sleep(2)
                        continue
                    if not all(status['alive']):
                        raise RuntimeError(f'{label} worker exited')
                    if len(status['ready'])==len(groups.split('/')):
                        break
                    time.sleep(2)
                else:
                    raise TimeoutError(label)
                print(label,flush=True)
                subprocess.run([sys.executable,'-m','benchmarks.replay','--url',url,
                                '--out',f'results/{label}.json'],check=True)
            finally:
                proc.terminate()
                proc.wait(timeout=120)

if __name__=='__main__':
    main()
