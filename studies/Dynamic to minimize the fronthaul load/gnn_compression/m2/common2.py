"""M2 的运行目录与统计工具（改自 m1/common.py：快照 m2/*.py；目录必须新建，拒绝覆盖）。"""

import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

M2_DIR = Path(__file__).resolve().parent
STUDY_DIR = M2_DIR.parent
REPO_DIR = STUDY_DIR.parents[2]
RESULTS_DIR = STUDY_DIR / 'results'


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO_DIR, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:                                       # noqa: BLE001
        return f'error: {e}'


class Run:
    def __init__(self, name, params, tag=None):
        date = dt.date.today().strftime('%Y%m%d')
        self.dir = RESULTS_DIR / (f'{name}_{date}' + (f'_{tag}' if tag else ''))
        if self.dir.exists() and any(self.dir.iterdir()):
            raise FileExistsError(f'{self.dir} 已存在且非空，拒绝覆盖；请给新的 --tag')
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / 'src').mkdir()
        for f in M2_DIR.glob('*.py'):
            shutil.copy2(f, self.dir / 'src' / f.name)
        meta = dict(name=name, started=dt.datetime.now().isoformat(timespec='seconds'), command=' '.join(sys.argv),
                    cwd=os.getcwd(), python=sys.version.split()[0], numpy=np.__version__, git=git_commit(),
                    params=params)
        (self.dir / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
        (self.dir / 'status').write_text('running\n')
        self._log = open(self.dir / 'log.txt', 'a', encoding='utf-8')

    def log(self, *msg):
        line = f'[{dt.datetime.now().strftime("%H:%M:%S")}] ' + ' '.join(str(m) for m in msg)
        print(line, flush=True)
        self._log.write(line + '\n')
        self._log.flush()

    def save_json(self, name, obj):
        (self.dir / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_jd))

    def finish(self, ok=True):
        (self.dir / 'status').write_text(('done' if ok else 'failed') + '\n')
        meta = json.loads((self.dir / 'metadata.json').read_text())
        meta.update(finished=dt.datetime.now().isoformat(timespec='seconds'), ok=ok)
        (self.dir / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
        self._log.close()


def _jd(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def single_thread():
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'


def boot(x, n_boot=2000, seed=0, stat=np.mean):
    """布局聚类 bootstrap：x [L] 或 [L, ...]（布局内先平均，忽略 nan）。返回 (点估计, 下界, 上界, 有效布局数)。"""
    x = np.asarray(x, float)
    if x.ndim > 1:
        x = np.nanmean(x.reshape(len(x), -1), axis=1)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan, 0)
    rng = np.random.default_rng(seed)
    b = stat(x[rng.integers(0, len(x), size=(n_boot, len(x)))], axis=1)
    return (float(stat(x)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), int(len(x)))
