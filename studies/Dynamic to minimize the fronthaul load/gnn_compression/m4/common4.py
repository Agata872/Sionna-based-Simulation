"""M4 的运行目录与公共路径（改自 m3/common3.py）。

- 只读复用 m3/（编解码、打分、账本、盲测）与 m2/（信道、ZF/MRT、贪心链）：两目录加入 sys.path，不改动其中任何文件。
- 结果目录 results/<名称>_YYYYMMDD[_tag]/ 必须新建，非空即拒绝覆盖。
- 源码快照：src/m4/*.py，以及被导入的 src/m3/*.py、src/m2/*.py（复用代码的当时版本）。
"""

import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

M4_DIR = Path(__file__).resolve().parent
STUDY_DIR = M4_DIR.parent
REPO_DIR = STUDY_DIR.parents[2]
RESULTS_DIR = STUDY_DIR / 'results'
for _p in (STUDY_DIR / 'm2', STUDY_DIR / 'm3', REPO_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

LAYOUTS = dict(pilot=list(range(800, 804)), cal=list(range(820, 852)), test=list(range(900, 964)),
               test_reduced=list(range(900, 932)))
USED_BEFORE = dict(m2_m3_train=(0, 299), m2_m3_val=(300, 499), m2_m3_test=(500, 699), m2_train_extra=(10000, 10699),
                   m2_accept=(9300, 9900))
NOISES = (-90, -70, -50)


def single_thread():
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'


def torch_single():
    import torch
    torch.set_num_threads(1)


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
        for sub in ('m4', 'm3', 'm2'):
            (self.dir / 'src' / sub).mkdir(parents=True)
            for f in (STUDY_DIR / sub).glob('*.py'):
                shutil.copy2(f, self.dir / 'src' / sub / f.name)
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
        (self.dir / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=jd))

    def finish(self, ok=True):
        (self.dir / 'status').write_text(('done' if ok else 'failed') + '\n')
        meta = json.loads((self.dir / 'metadata.json').read_text())
        meta.update(finished=dt.datetime.now().isoformat(timespec='seconds'), ok=ok)
        (self.dir / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
        self._log.close()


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
    return str(o)
