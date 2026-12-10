# Galaxy-Lifecycle performance evidence

The following measurements compare goal baseline `99a6b3c099e8d176fb498216df0ecf5176f2fa19`
with candidate `878414bc7844ff2e33f0610b977deb0ead4e4a0e`. They do **not** establish
an end-to-end speedup: neither comparison measures Blender viewport playback.

## Authored-scene solver steps

The actual `Galaxy-Lifecycle.blend` (SHA-256
`283339784f6ca2e0585ae8ab97ba1f904c90d02f11e2ce1ab8e0e5ecea4effba`) was loaded in
Blender 5.2.2 LTS with Warp 1.18.0 on a dedicated Tesla T4 worker. Both galaxy roots
were set to 300,000 particles, for 600,000 total; tree depth was 16 and storage was
COMPACT. Both versions used the same authored input, and eight synchronized full solver
steps were timed in alternating order. The maximum position RMS difference over those
steps was 6.15e-9; all checked positions were finite.

| Step | Baseline ms | Candidate ms |
| --- | ---: | ---: |
| 1 | 2771.908 | 57.318 |
| 2 | 250.480 | 48.849 |
| 3 | 246.989 | 49.327 |
| 4 | 250.524 | 48.713 |
| 5 | 244.717 | 48.447 |
| 6 | 247.418 | 48.133 |
| 7 | 247.579 | 49.790 |
| 8 | 250.943 | 48.535 |

The baseline compiled a kernel during step 1. Excluding the first paired step from
both versions, the medians are 247.579 ms and 48.713 ms respectively, or 5.08x solver
step throughput on this worker. This excludes startup, drawing, UI scheduling and the
user's Windows GPU. The benchmark used an exclusive, dedicated worker; its source
comparison was a frozen `git archive` of the baseline and the installed candidate.
The candidate's `galaxy_walk.py` SHA-256 was
`e60df58b94ee99b33885c08ce8c3cdd2b6d60f92d72c07170eb8560b96761799`.

## Initial-condition sampling

On a Windows workstation with an AMD Ryzen 9 3900X and NumPy 2.3.5, four alternating
Python sampling pairs used the one-million-particle configuration derived from the
same scene. Cold curve caches were cleared before each sample. Baseline times were
1027.578, 1049.421, 1044.653 and 1081.345 ms; candidate times were 277.211, 277.438,
270.576 and 282.408 ms. Medians were 1047.037 and 277.325 ms, a 3.78x sampling
throughput ratio. The maximum absolute float64 array difference was 6.67e-16; the
compared float32 arrays were identical. This was host Python, not Blender startup.

## Remaining qualification

Live Blender 5.2 viewport playback, end-to-end speedup and behavior on the user's
GPU remain unverified for this candidate. The automatically routed remote worker
reported a software OpenGL UI and could not match its graphics context to CUDA.
Do not treat solver or sampling timings as viewport FPS or as proof of the requested
300% end-to-end improvement.
