"""Restricted Linux evaluation. Only start the interpreter with -I -S and a clean env.
Validate all canonical solutions first. Non-standard imports can fail closed.
"""
import json
import subprocess
import sys
from pathlib import Path


def child():
    import os
    import ctypes as c
    import resource
    # Preload the stdlib subset used by these tasks before closing filesystem access.
    import typing, math, itertools, collections, re, fractions, functools, operator
    import string, heapq, bisect, random, statistics, copy, decimal, hashlib
    import array, cmath, datetime, time, builtins, contextlib, io, traceback
    os.chdir("/")
    if os.geteuid() == 0:
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
    if os.geteuid() == 0:
        raise RuntimeError("privilege drop failed")
    resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    lib = c.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = c.c_void_p
    ctx = c.c_void_p(lib.seccomp_init(0x00050001))  # default EPERM
    if not ctx:
        raise RuntimeError("seccomp init failed")
    allow = 0x7fff0000
    for name in ("read","write","close","brk","mmap","munmap","mremap","mprotect",
                 "madvise","clock_gettime","futex","rt_sigreturn","exit_group","exit"):
        nr = lib.seccomp_syscall_resolve_name(name.encode())
        if nr < 0 or lib.seccomp_rule_add(ctx,allow,nr,0):
            raise RuntimeError("seccomp rule failed")
    if lib.seccomp_load(ctx):
        raise RuntimeError("seccomp load failed")
    try:
        os.open("/dev/null", os.O_RDONLY)
    except PermissionError:
        pass
    else:
        os._exit(90)
    source = sys.stdin.read()
    sys.stdout = sys.stderr = io.StringIO()
    finish = os._exit
    try:
        exec(compile(source, "<sample>", "exec"), {})
    except AssertionError:
        finish(11)
    except SyntaxError:
        finish(12)
    except BaseException:
        finish(13)
    finish(42)


def run(task, body):
    code = task["prompt"]+body+"\n"+task["test"]+"\ncheck("+task["entry_point"]+")\n"
    try:
        rc = subprocess.run(["/usr/bin/python3","-I","-S",str(Path(__file__).resolve()),"--child"],
                            env={},input=code.encode(),stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,timeout=4,close_fds=True).returncode
    except subprocess.TimeoutExpired:
        return "timeout"
    return {42:"pass",11:"wrong",12:"syntax",13:"exception",-9:"limit"}.get(rc,f"child_{rc}")


def main():
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    import pyarrow.parquet as pq
    tasks = {q["task_id"]:q for q in pq.read_table(sys.argv[1]).to_pylist()}
    assert len(tasks)==164
    for f in [None]+sys.argv[2:]:
        bodies = ({k:t["canonical_solution"] for k,t in tasks.items()} if f is None else
                  {row["task_id"]:row["completion"] for row in map(json.loads,Path(f).read_text().splitlines())})
        assert tasks.keys()==bodies.keys()
        with ThreadPoolExecutor(4) as pool:
            outcomes = dict(zip(tasks, pool.map(lambda k:run(tasks[k],bodies[k]),tasks)))
        print(f,Counter(outcomes.values()), flush=True)
        if f is None:
            assert all(v=="pass" for v in outcomes.values()), {k:v for k,v in outcomes.items() if v!="pass"}
        else:
            Path(f).with_suffix(".score.json").write_text(json.dumps(outcomes,indent=2))


if __name__=="__main__":
    if sys.argv[1]=="--child":
        child()
    else:
        main()
