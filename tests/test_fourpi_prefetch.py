"""Scene prefetch (simcode.detector.prefetch) on the 4Pi detection trainer (Sim4Pi)."""
import functools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_fourpi_ddp as F
from test_v1net_prefetch import same

from simcode.detector import prefetch as PF

pytestmark = F.pytestmark
SMALL_A = {k: v for k, v in F.SMALL_A.items() if k != 'bg_frames'}


def _compare(source, local, start, stop, n=2):
    ref = list(local)
    assert [s for s, _ in ref] == list(range(start, stop))
    with PF.Prefetch(source, start, stop, n=n) as pf:
        for s, b in ref:
            same(pf.get(s), b, f'step {s}')


def test_stream_train6_fourpi(tmp_path):
    from simcode.detector import train as M
    cfg = dict(live=F._live(tmp_path), batch=2, size=32, halo=0, label_min=150, photon_label='detected', stage='base',
               model={k: v for k, v in SMALL_A.items() if k != 'bg_frames'})
    S = M.make_sim(cfg, 20261128, cfg['batch'])
    assert type(S).__name__ == 'Sim4Pi'
    start, stop = 3, 7
    local = ((step, S.make(sc)) for step, sc in enumerate(S.training_scenes(stop - start, start), start))
    _compare(functools.partial(M.prefetch_source, cfg, 20261128, cfg['batch']), local, start, stop)
