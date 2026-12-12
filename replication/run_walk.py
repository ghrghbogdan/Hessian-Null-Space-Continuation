"""Run one walk with the authors' scripts/run_walk.py, using less GPU memory.

    uv run python replication/run_walk.py <config> --anchor 0 --seed 0 --out runs/fig2/a0_undirected_k0.pt

The undirected walks assemble the full 4,611 x 4,611 Hessian by applying it to blocks of 256
basis vectors at once (hnc.curvature.dense), which needs more than the 10 GB of an RTX 3080.
This wrapper only lowers that block size, set by the environment variable HNC_DENSE_CHUNK
(default 64), and then runs the authors' script unchanged. The Hessian it builds is the same;
only the number of blocks changes.
"""
import os
import runpy
import sys
from pathlib import Path

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

AUTHORS = Path(__file__).resolve().parents[1] / 'external' / 'hnc-authors'
sys.path.insert(0, str(AUTHORS))
import hnc.curvature as curvature  # noqa: E402

CHUNK = int(os.environ.get('HNC_DENSE_CHUNK', '64'))
_dense = curvature.dense


def dense(op, n, dtype, device, chunk=CHUNK):
    return _dense(op, n, dtype, device, chunk=min(chunk, CHUNK))


curvature.dense = dense          # null_space looks dense up in this module at call time

script = AUTHORS / 'scripts' / 'run_walk.py'
sys.argv[0] = str(script)
runpy.run_path(str(script), run_name='__main__')
