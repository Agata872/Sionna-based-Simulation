"""M1 的运行目录、元数据、源码快照、状态文件和布局聚类 bootstrap。"""

import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

M1_DIR = Path(__file__).resolve().parent
STUDY_DIR = M1_DIR.parent
REPO_DIR = STUDY_DIR.parents[2]
RESULTS_DIR = STUDY_DIR / 'results'


def git_info():
    def run(*a):
        try:
            return subprocess.run(['git', *a], cwd=REPO_DIR, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as e:                                   # noqa: BLE001
            return f'error: {e}'
    return dict(commit=run('rev-parse', 'HEAD'), status_short=run('status', '--short', '--', str(STUDY_DIR)))


class Run:
    """一个结果目录：results/<name>_<YYYYMMDD>[_<tag>]/，含 metadata.json、src/、log.txt、status。

    目录必须是新的：已存在且非空（含旧的 metadata.json 或 src/）时拒绝运行，绝不覆盖历史快照与结果。
    同一天再次运行同名实验时，须显式给出新的 tag（各脚本的 --tag），从而得到新的目录。"""

    def __init__(self, name, params, date=None, tag=None):
        date = date or dt.date.today().strftime('%Y%m%d')
        self.dir = RESULTS_DIR / (f'{name}_{date}' + (f'_{tag}' if tag else ''))
        if self.dir.exists() and any(self.dir.iterdir()):
            raise FileExistsError(f'{self.dir} 已存在且非空（旧的 metadata.json/src 等），拒绝覆盖；'
                                  f'同一天再次运行请显式给出新的 tag')
        self.dir.mkdir(parents=True, exist_ok=True)
        src = self.dir / 'src'
        src.mkdir()
        for f in M1_DIR.glob('*.py'):
            shutil.copy2(f, src / f.name)
        meta = dict(name=name, started=dt.datetime.now().isoformat(timespec='seconds'), command=' '.join(sys.argv),
                    cwd=os.getcwd(), python=sys.version.split()[0], numpy=np.__version__, git=git_info(),
                    params=params)
        try:
            import torch
            meta['torch'] = torch.__version__
        except Exception:                                        # noqa: BLE001
            pass
        (self.dir / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
        self.status('running')
        self._log = open(self.dir / 'log.txt', 'a', encoding='utf-8')

    def log(self, *msg):
        line = f'[{dt.datetime.now().strftime("%H:%M:%S")}] ' + ' '.join(str(m) for m in msg)
        print(line, flush=True)
        self._log.write(line + '\n')
        self._log.flush()

    def status(self, s):
        (self.dir / 'status').write_text(s + '\n')

    def save_json(self, name, obj):
        (self.dir / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default))

    def finish(self, ok=True):
        self.status('done' if ok else 'failed')
        meta = json.loads((self.dir / 'metadata.json').read_text())
        meta['finished'] = dt.datetime.now().isoformat(timespec='seconds')
        meta['ok'] = ok
        (self.dir / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
        self._log.close()


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def single_thread():
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'


def bootstrap_ci(per_layout, n_boot=2000, seed=0, stat=np.mean, alpha=0.05):
    """布局聚类 bootstrap：per_layout [L] 或 [L, k]（每布局的值，k 个状态先在布局内平均）。返回 (点估计, 下界, 上界)。"""
    x = np.asarray(per_layout, float)
    if x.ndim > 1:
        x = x.mean(axis=tuple(range(1, x.ndim)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = stat(x[idx], axis=1)
    return float(stat(x)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))
