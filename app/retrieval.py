"""Index a Git snapshot. Citations always resolve to the indexed blob."""
import math
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ALLOWED = {'.py', '.md', '.c', '.cc', '.cpp', '.h', '.cu', '.go', '.rs', '.ts', '.js'}
ALIASES = {
    '调度': 'scheduler schedule', '排队': 'waiting running', '首字': 'prefill',
    '缓存': 'cache block', '启动': 'main serve', '采样': 'sampler sampling',
    '路由': 'route replica', '检索': 'search retrieval', '分词': 'tokenizer',
    '权重': 'load_model weight', '并行': 'parallel', '注意力': 'attention',
}


def terms(s):
    words = re.findall(r'[a-zA-Z0-9_]+|[\u4e00-\u9fff]+', s.lower())
    out = []
    for word in words:
        if ord(word[0]) >= 0x4e00:
            out.extend(word[i:i+2] for i in range(max(1, len(word)-1)))
        else:
            out.append(word)
            if '_' in word:
                out.extend(word.split('_'))
    return out


@dataclass
class Passage:
    path: str
    start: int
    end: int
    body: str
    counts: Counter


class Index:
    def __init__(self, root):
        def git(*args):
            return subprocess.check_output(['git','-C',str(root),*args])
        self.rev = git('rev-parse','HEAD').decode().strip()
        self.passages = []
        self.df = Counter()
        for record in git('ls-tree','-rlz',self.rev).split(b'\0'):
            if not record:
                continue
            meta, name = record.split(b'\t',1)
            mode, typ, oid, size = meta.split()
            path = name.decode(errors='replace')
            if mode not in (b'100644',b'100755') or Path(path).suffix not in ALLOWED or int(size)>250_000:
                continue
            lines = git('cat-file','blob',oid.decode()).decode(errors='replace').splitlines()
            for i in range(0,len(lines),32):
                body = '\n'.join(lines[i:i+40])
                counts = Counter(terms(body) + terms(path)*4)
                if not counts:
                    continue
                self.df.update(counts.keys())
                self.passages.append(Passage(path,i+1,min(i+40,len(lines)),body,counts))
        self.avg = sum(sum(p.counts.values()) for p in self.passages)/max(1,len(self.passages))

    def search(self, question, limit=3):
        expansion = ' '.join(v for k,v in ALIASES.items() if k in question)
        query = set(terms(question+' '+expansion))
        def score(p):
            norm = 0.25 + 0.75*p.counts.total()/self.avg
            return sum(math.log1p((len(self.passages)-self.df[t]+0.5)/(self.df[t]+0.5))
                       * p.counts[t]*2.2/(p.counts[t]+1.2*norm) for t in query if t in p.counts)
        ranked = sorted(((score(p),i) for i,p in enumerate(self.passages)),reverse=True)
        return [i for value,i in ranked if value>0][:limit]
