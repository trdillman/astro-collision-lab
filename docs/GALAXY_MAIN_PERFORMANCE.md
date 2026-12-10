# Galaxy Lifecycle performance measurements

These results are scoped to the authored Galaxy Lifecycle scene, with two galaxy
roots of 300,000 particles each, compact tree storage and depth 16. They are not
viewport FPS or end-to-end application measurements.

On Blender 5.2.2 LTS, Warp 1.18.0, CUDA Tesla T4 (Linux, Blender Gate), paired
warm sampling with identical arrays took a median 0.992 seconds with main's
original bin grouping and 0.699 seconds with stable grouping, a 1.42x speedup.
The test alternated order, with three measured warm runs per variant. The first
run is excluded because it can include cache initialization.

A separate paired test compared the synchronized compact-tree solver against
revision `95fffec`. Across eight alternating frames, median step time was
229.171 ms before and 65.871 ms with the CUDA warp walk, a 3.48x speedup.
All 600,000 positions matched exactly at every measured frame. The benchmark
includes complete solver steps and excludes startup, drawing, and viewport FPS.

The CUDA walk also matched the original tree's positions, velocities, and
accelerations for 1, 31, 32, 33, and 513 particles at theta 0.3 and 0.8, over
three steps on the same T4. The CPU fallback is unchanged. This is finite test
coverage, not a guarantee for every scene or GPU architecture. The requested
4x improvement across end-to-end usage is not established by these results.
