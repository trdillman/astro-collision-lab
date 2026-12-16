# Astro Collision Lab solver dependency

The dependency under `astro_warp/` is pinned to the user's private repository
`trdillman/astro-warp-blender` commit `e5ebdc970a3633bc61cfe8909e28923f97ca2cfc`.
Copy `src/astro_warp/` from that exact commit into this directory, preserving all package
relative imports. Do not copy the original Blender extension, installed settings, cache,
or user working tree. No absolute `astro_warp` imports were found in the product closure.

The independent add-on imports it only as `astro_collision_lab._vendor.astro_warp`.
No old add-on UI, object roles, registration identity, saved graphs, guided Moon runtime,
product checkpoints or CPU history transport is used by `simulation.py`.

Apply `standalone_core.patch` from the new project root. It adds:

- `product/sph.py`, `hydro.py`, `selfgravity.py`, `solids.py`, `sph_runtime.py`, recovered
  from the pre-removal commit `4b1f2b4100abd39f16ec42ec95eceb7da82f8495`.
- `product/planetary_sampling.py`, the historical sphere lattice sampler isolated from
  legacy stage handoffs.
- `product/planetary_sph_runtime.py`, an independent array-driven publication bridge.
- A narrow change to `spacesim_impact_runtime.py`: optional tree angle and world-unit
  gravitational softening pass into the existing engine settings. `None` preserves the
  pinned dependency defaults. The Lab passes its explicit normalized controls.

The recovered SPH adapter also keeps authored zero specific energy for condensed bodies
instead of deriving gas virial energy, and uses a distinct checkpoint backend identity.
No original product registry/model/factory/scheduler/Blender files are changed.

Attribution: the underlying solver implementation is the user's Astro Warp project.
This record identifies source provenance. Both projects have the same owner; the vendored code
is distributed under the extension's GPL-3.0-or-later license (see `LICENSE`).
Existing source notices are retained. The SpaceSim-inspired IISPH/bond equations and their
limitations remain documented in the vendored source. FLUIDS source was not copied.

The material constants created by the Lab adapter are explicitly normalized synthetic
fixtures. They are not a sourced Earth/iron/ANEOS material library. The unguided
compressible option has no published giant-impact validation or measured 100k viewport
performance yet. The default collisionless and IISPH modes also require the new add-on's
own 100k active-particle live-viewport acceptance measurements.

## Warp 1.18.0 pin update (2026-10-31)

Astro Warp was not re-vendored. Only the vendored Warp version constants were updated to the
1.18.0 target: `phase0/constants.py` (`WARP_VERSION`, wheel filename, SHA-256, PyPI URL) and
`product/model.py` (`DeviceDescriptor.required_warp_version`). The existing runtime version
checks (`warp_version_compatible`) are already a same-major, minor-floor comparison and were
left unchanged.

## Galaxy adapter changes

The feature integration also changes `product/tree.py`: it caches monotonic stable-ID
eligibility, accepts the Galaxy walk block size, and splits queued CUDA submission
from synchronized validation. The Galaxy/compact adapters use these hooks; force
comparison probes remain regression checks rather than scientific qualification.
The additional diff from the 0.3.0 tree is recorded in `galaxy-tree-delta.patch`.
