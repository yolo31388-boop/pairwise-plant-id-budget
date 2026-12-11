"""pytest 引导：把仓库根目录与（若存在的）bench 目录加入 sys.path。

业务测试只依赖 ``mobile.pipeline``；这里同时兼容历史探针套件
（``tests/test_objectives.py`` + ``bench/probe.py``）被外部核验临时放回时
的导入约定。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
BENCH = ROOT / "bench"
if BENCH.is_dir():
    sys.path.insert(0, str(BENCH))
