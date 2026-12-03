"""DFH-20261202-02 公共部分：路径、只读复用目录、维度适配、运行目录。

只读复用（不改动其中任何文件）：
- gnn_compression/m2（env2 信道、zf2 ZF/MRT）、m3（cand3 编解码与打分、exp3 账本/盲测、ledger3/fast3/proto3/parse3、codec3、se3）、
  m4（score4 的 PRG 局部打分）；
- 仓库根目录 oran/compression（经 codec3 调用的真实编解码）。
这些目录只加入 sys.path。ws/ 不导入：4 RU 回归只读其保存的局部表。

维度适配（任务书“固定维度必须有明确适配”）：
- cand3 在模块级写死 M, K, U = 16, 4, 4 与 N_RU = M // K；exp3 在调用时读取 C.M、C.K、C.U、C.N_RU。
- set_dims(M) 在本进程内把 cand3.M、cand3.N_RU 改为目标值（K = U = 4 不变，断言检查）。
  一个进程只用一种维度；4 RU 与 8 RU 的形状检查及 4 RU 与 WS-01 保存表的逐位回归见 accept_dfh.py。
- 其余被调用的 m3 函数（ledger3、fast3、proto3、parse3、codec3、se3、zf2、env2）不含 M/N_RU 常量。
  m4/lib4、lib50 与 ws/core_ws 的 M = 16 常量不使用：D05、RU 子集与激活库在 model_dfh.py 中按 N 动态生成。
"""

import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
TOPIC_DIR = SRC_DIR.parents[1]
GC_DIR = TOPIC_DIR / 'gnn_compression'
GC_RESULTS = GC_DIR / 'results'
REPO_DIR = TOPIC_DIR.parents[1]
RESULTS_DIR = TOPIC_DIR / 'results'
for _p in (GC_DIR / 'm4', GC_DIR / 'm2', GC_DIR / 'm3', REPO_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# 布局（plan.md DFH-20261202-02）：信道根种子 20261129（env2.ROOT），M = 32 时种子末尾追加 M。
LAYOUTS = dict(pilot=[4200, 4201, 4202], cal=list(range(4220, 4236)), test=list(range(4300, 4332)))
NOISES = (-90, -70, -50)
# Codex 在 plan.md 给出的独立 D05 门限（SVD 伪逆，255 个 RU 子集，显式 MRT），用于验收对照。
CODEX_T = {4200: (34.88189274, 17.90633370, 1.51361536), 4201: (31.49359956, 9.59762129, 0.27103891),
           4202: (45.52461355, 30.27431096, 8.25021247)}
CODEX_ZF_UB = {(4202, -70): 25.16862058, (4202, -50): 3.64960909}


def single_thread():
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:                                            # noqa: BLE001
        pass


def set_dims(M):
    """本进程的天线总数 M（K = 4 天线/RU，U = 4 UE）。返回实际生效的维度。"""
    import cand3 as C
    assert C.K == 4 and C.U == 4, 'K、U 须为 4'
    assert M % C.K == 0
    C.M = int(M)
    C.N_RU = int(M) // C.K
    return dict(M=C.M, K=C.K, U=C.U, N_RU=C.N_RU)


def dims():
    import cand3 as C
    return dict(M=C.M, K=C.K, U=C.U, N_RU=C.N_RU)


def git_info():
    out = {}
    for k, cmd in (('commit', ['git', 'rev-parse', 'HEAD']), ('status', ['git', 'status', '--short', '--', str(TOPIC_DIR)])):
        try:
            out[k] = subprocess.run(cmd, cwd=REPO_DIR, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as e:                                   # noqa: BLE001
            out[k] = f'error: {e}'
    return out


def sha256_file(p):
    h = hashlib.sha256()
    h.update(Path(p).read_bytes())
    return h.hexdigest()


def env_info():
    import torch
    return dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__, platform=platform.platform(),
                cpu_count=os.cpu_count(), threads={k: os.environ.get(k) for k in
                                                   ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
                torch_threads=torch.get_num_threads(), executable=sys.executable)


def dep_manifest():
    """本进程已导入、位于仓库内（不含 .venv）的 Python 源文件：相对路径与 sha256。"""
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if not f or not os.path.isabs(f):                        # 例：torch 内部模块的相对 __file__（'_ops.py'）
            continue
        p = Path(f).resolve()
        if p.suffix != '.py' or '.venv' in p.parts or not p.is_file():
            continue
        try:
            rel = p.relative_to(REPO_DIR)
        except ValueError:
            continue
        out[str(rel)] = sha256_file(p)
    return dict(sorted(out.items()))


class Run:
    """结果目录 results/<名称>_YYYYMMDD[_tag]/：必须新建（非空即拒绝覆盖）。
    写 metadata.json（命令、参数、种子、环境、git）、src/ 快照（本目录 *.py 与已导入的仓库内依赖文件及 sha256 清单）、
    log.txt、status（running → done/failed）与 exit_info.json。"""

    def __init__(self, name, params, tag=None):
        date = dt.date.today().strftime('%Y%m%d')
        self.dir = RESULTS_DIR / (f'{name}_{date}' + (f'_{tag}' if tag else ''))
        if self.dir.exists() and any(self.dir.iterdir()):
            raise FileExistsError(f'{self.dir} 已存在且非空，拒绝覆盖；请给新的 --tag')
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / 'src' / 'dfh_tradeoff').mkdir(parents=True)
        for f in SRC_DIR.glob('*.py'):
            shutil.copy2(f, self.dir / 'src' / 'dfh_tradeoff' / f.name)
        self.meta = dict(name=name, started=dt.datetime.now().isoformat(timespec='seconds'), command=' '.join(sys.argv),
                         cwd=os.getcwd(), pid=os.getpid(), env=env_info(), git=git_info(), params=params, dims=dims())
        self._write_meta()
        (self.dir / 'status').write_text('running\n')
        self._log = open(self.dir / 'log.txt', 'a', encoding='utf-8')

    def _write_meta(self):
        (self.dir / 'metadata.json').write_text(json.dumps(self.meta, indent=2, ensure_ascii=False, default=jd) + '\n')

    def log(self, *msg):
        line = f'[{dt.datetime.now().strftime("%H:%M:%S")}] ' + ' '.join(str(m) for m in msg)
        print(line, flush=True)
        self._log.write(line + '\n')
        self._log.flush()

    def save_json(self, name, obj):
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=jd) + '\n')

    def snapshot_deps(self):
        man = dep_manifest()
        dst = self.dir / 'src' / 'deps'
        for rel in man:
            if rel.startswith(str(SRC_DIR.relative_to(REPO_DIR))):
                continue
            q = dst / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_DIR / rel, q)
        (self.dir / 'src' / 'deps_sha256.json').write_text(json.dumps(man, indent=1, ensure_ascii=False) + '\n')
        return man

    def finish(self, ok=True, err=None, extra=None):
        self.snapshot_deps()
        (self.dir / 'status').write_text(('done' if ok else 'failed') + '\n')
        self.meta.update(finished=dt.datetime.now().isoformat(timespec='seconds'), ok=ok)
        if extra:
            self.meta.update(extra)
        self._write_meta()
        (self.dir / 'exit_info.json').write_text(json.dumps(dict(ok=ok, error=err, python_exit_code=0 if ok else 1,
                                                               finished=self.meta['finished']), indent=1,
                                                          ensure_ascii=False) + '\n')
        self._log.close()


def main_guard(run, fn):
    """运行 fn(run)，异常时写 failed、回溯与退出码 1。"""
    try:
        ok = bool(fn(run))
    except Exception:                                            # noqa: BLE001
        tb = traceback.format_exc()
        run.log('异常', tb)
        run.finish(False, tb)
        sys.exit(1)
    run.finish(ok, None if ok else 'fn returned False')
    sys.exit(0 if ok else 1)


def jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, (bytes, bytearray)):
        return o.hex()
    if isinstance(o, Path):
        return str(o)
    return str(o)
