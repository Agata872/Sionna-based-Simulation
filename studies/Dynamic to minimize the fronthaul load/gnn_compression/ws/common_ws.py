"""位宽折中实验 WS（2026-12-01，用户指令）的运行目录与公共路径（改自 m4/common4.py）。

- 只读复用 m4/（50 PRB 局部打分、RU 图样账单）、m3/（编解码、打分、账本、盲测）与 m2/（信道、ZF）：
  四个目录加入 sys.path，不改动其中任何文件。
- 结果目录 results/<名称>_YYYYMMDD[_tag]/ 必须新建，非空即拒绝覆盖。
- 源码快照：src/ws/*.py，以及被导入的 src/m4、src/m3、src/m2 的 *.py。
"""

import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

WS_DIR = Path(__file__).resolve().parent
STUDY_DIR = WS_DIR.parent
REPO_DIR = STUDY_DIR.parents[2]
RESULTS_DIR = STUDY_DIR / 'results'
for _p in (STUDY_DIR / 'm4', STUDY_DIR / 'm2', STUDY_DIR / 'm3', REPO_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# 新布局：env2 此前用过 0–699、800–807、820–851、860–875、900–963、970–1001、9300–9900、10000–10699；
# M1 的 sim10 用过 0–2499（另一套种子）。WS 用 3000 以上，避免任何重叠。
LAYOUTS = dict(accept=[3200, 3201, 3202], cal=list(range(3000, 3064)), test=list(range(3100, 3200)))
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
        for sub in ('ws', 'm4', 'm3', 'm2'):
            (self.dir / 'src' / sub).mkdir(parents=True)
            for f in (STUDY_DIR / sub).glob('*.py'):
                shutil.copy2(f, self.dir / 'src' / sub / f.name)
        meta = dict(name=name, started=dt.datetime.now().isoformat(timespec='seconds'), command=' '.join(sys.argv),
                    cwd=os.getcwd(), python=sys.version.split()[0], numpy=np.__version__, git=git_commit(),
                    params=params)
        (self.dir / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=jd))
        (self.dir / 'status').write_text('running\n')
        self._log = open(self.dir / 'log.txt', 'a', encoding='utf-8')

    def log(self, *msg):
        line = f'[{dt.datetime.now().strftime("%H:%M:%S")}] ' + ' '.join(str(m) for m in msg)
        print(line, flush=True)
        self._log.write(line + '\n')
        self._log.flush()

    def save_json(self, name, obj):
        (self.dir / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=jd) + '\n')

    def finish(self, ok=True):
        (self.dir / 'status').write_text(('done' if ok else 'failed') + '\n')
        meta = json.loads((self.dir / 'metadata.json').read_text())
        meta.update(finished=dt.datetime.now().isoformat(timespec='seconds'), ok=ok)
        (self.dir / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=jd))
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
