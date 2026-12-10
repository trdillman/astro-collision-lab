import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'extension'))
from astro_collision_lab.galaxy_models import _bin_groups

rng = np.random.default_rng(20261210)
result = {'python': platform.python_version(), 'numpy': np.__version__, 'workloads': []}
for count in (64, 256, 300):
    bins = rng.integers(0, count, size=600000)
    def baseline(bins=bins):
        return [(k, np.flatnonzero(bins == k)) for k in np.unique(bins)]
    def candidate(bins=bins, count=count):
        return list(_bin_groups(bins, count, np))
    a, b = baseline(), candidate()
    assert len(a) == len(b) and all(x[0] == y[0] and np.array_equal(x[1], y[1]) for x, y in zip(a, b))
    times = {'baseline': [], 'candidate': []}
    for iteration in range(8):
        for name, fn in ((('baseline', baseline), ('candidate', candidate)) if iteration % 2 == 0 else
                         (('candidate', candidate), ('baseline', baseline))):
            start = time.perf_counter(); fn(); times[name].append((time.perf_counter() - start) * 1000)
    result['workloads'].append({'particles': len(bins), 'bins': count, 'timings_ms': times,
                                'median_speedup': statistics.median(times['baseline']) / statistics.median(times['candidate'])})
print(json.dumps(result, indent=2))

