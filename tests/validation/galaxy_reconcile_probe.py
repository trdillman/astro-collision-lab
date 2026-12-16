"""Bounded CUDA correctness gate for the reconciled Galaxy adapters."""
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "extension"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    import bpy
    import numpy as np
    import warp as wp
    from astro_collision_lab._vendor.astro_warp.product.runtime_foundation import DeviceContext
    from astro_collision_lab._vendor.astro_warp.product.sampling import BodySet
    from astro_collision_lab._vendor.astro_warp.product.tree import BarnesHutConfig, BarnesHutRuntime
    from astro_collision_lab.compact_tree import CompactBarnesHutRuntime
    from astro_collision_lab.galaxy_tree import GalaxyTreeRuntime
    from compact_tree_probe import run_compact_tree_probe

    context = DeviceContext()
    context.initialize()
    report = {"blender": bpy.app.version_string, "warp": wp.__version__,
              "device": str(context.device), "cases": []}
    try:
        for count, inactive in ((1, 0), (31, 0), (32, 0), (33, 0), (65, 7), (513, 513), (4097, 1)):
            rng = np.random.default_rng(491)
            positions = rng.normal(size=(count, 3)).astype(np.float32)
            positions[::7] = positions[0]
            active = np.ones(count, np.int32)
            active[:inactive] = 0
            bodies = BodySet(positions=positions, velocities=np.zeros_like(positions),
                masses=np.full(count, 1/count, np.float32), radii=np.zeros(count, np.float32),
                active=active, stable_ids=np.arange(count, dtype=np.int64))
            config = BarnesHutConfig(capacity=count, count=count, dt=.0001,
                                    gravitational_constant=1., softening=.03)
            runtimes = [cls(context, config) for cls in
                        (BarnesHutRuntime, GalaxyTreeRuntime, CompactBarnesHutRuntime)]
            try:
                for runtime in runtimes:
                    runtime.load_bodies(bodies)
                for step in range(3):
                    reference = runtimes[0]._arrays["accelerations"].numpy()
                    for runtime in runtimes[1:]:
                        actual = runtime._arrays["accelerations"].numpy()
                        np.testing.assert_allclose(actual, reference, rtol=8e-5, atol=3e-5)
                        diagnostics = runtime.diagnostics()
                        assert not diagnostics.overflow and not diagnostics.capacity_overflow
                    for runtime in runtimes:
                        runtime.step()
                report["cases"].append({"count": count, "inactive": inactive, "steps": 3})
            finally:
                for runtime in runtimes:
                    runtime.close()
        report["compact"] = run_compact_tree_probe(context)
        print("GALAXY_RECONCILE_PASS", json.dumps(report))
    finally:
        context.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
