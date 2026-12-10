"""Float32 CUDA force walk for galaxy playback.

Derived from astro_warp/product/tree.py at e5ebdc970a3633bc61cfe8909e28923f97ca2cfc.
SPDX-License-Identifier: LicenseRef-Private-Internal

Cell packing precomputes the exact rounded opening boundary. Once an interaction is selected,
evaluate its inverse distance with the single-precision CUDA reciprocal square root.
"""
import warp as wp

wp.set_module_options({"block_dim": 128, "enable_backward": False})

scalar = wp.float32
vector = wp.vec3
quad = wp.vec4


@wp.func_native("""
#ifdef __CUDA_ARCH__
return rsqrtf(x);
#else
return 1.0f / sqrtf(x);
#endif
""")
def inverse_root(x: float) -> float:
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
return (int)__activemask();
#else
return 0;
#endif
""")
def live_lanes() -> int:
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
return __reduce_min_sync((unsigned)mask, entry);
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
unsigned remaining = (unsigned)mask;
int result = entry;
while (remaining) {
    int lane = __ffs(remaining) - 1;
    result = min(result, __shfl_sync((unsigned)mask, entry, lane));
    remaining &= remaining - 1;
}
return result;
#else
return entry;
#endif
#endif
""")
def earliest_entry(mask: int, entry: int) -> int:
    ...


@wp.func_native('''
// Nonnegative IEEE floats have the same ordering as their integer bits.
// Locate the largest squared distance rejected by the original rounded test.
int inf_bits = 0x7f800000;
float inf;
memcpy(&inf, &inf_bits, sizeof(float));
if (!(theta > 0.0f) || !(reach >= 0.0f) || reach == inf) return inf;
float radius = reach / theta;
float estimate = radius * radius;
int guess;
memcpy(&guess, &estimate, sizeof(int));
int lo = guess > 8 ? guess - 8 : 0;
int hi = guess < inf_bits - 8 ? guess + 8 : inf_bits;
float d2;
memcpy(&d2, &lo, sizeof(float));
if (lo && reach / sqrtf(d2) < theta) lo = 0;
memcpy(&d2, &hi, sizeof(float));
if (!(reach / sqrtf(d2) < theta)) hi = inf_bits;
while (hi - lo > 1) {
    int mid = lo + (hi - lo) / 2;
    memcpy(&d2, &mid, sizeof(float));
    if (reach / sqrtf(d2) < theta) hi = mid;
    else lo = mid;
}
memcpy(&d2, &lo, sizeof(float));
return d2;
''')
def opening_cutoff(reach: float, theta: float) -> float:
    ...



@wp.func_native('''
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
return __any_sync((unsigned)mask, descends);
#else
return descends;
#endif
''')
def any_descends(mask: int, descends: bool) -> bool:
    ...

# All four-component walk arrays have aligned 16-byte fields. A vector load
# fetches the whole field together and respects the compact layout stride.
@wp.func_native('''
#ifdef __CUDA_ARCH__
const int4 v = __ldg(reinterpret_cast<const int4*>(wp::address(a, i)));
return wp::vec_t<4, int>(v.x, v.y, v.z, v.w);
#else
return *wp::address(a, i);
#endif
''')
def read_int4(a: wp.array(dtype=wp.vec4i), i: int) -> wp.vec4i:
    ...


@wp.func_native('''
#ifdef __CUDA_ARCH__
const float4 v = __ldg(reinterpret_cast<const float4*>(wp::address(a, i)));
return wp::vec_t<4, float>(v.x, v.y, v.z, v.w);
#else
return *wp::address(a, i);
#endif
''')
def read_float4(a: wp.array(dtype=quad), i: int) -> quad:
    ...


@wp.kernel
def tree_acceleration_walk(
    sorted_indices: wp.array(dtype=wp.int32),
    count: int,
    gravitational_constant: scalar,
    softening: scalar,
    theta: scalar,
    max_depth: int,
    leaf_capacity: int,
    walk_capacity: int,
    use_quadrupoles: int,
    walk_bodies: wp.array(dtype=quad),
    walk_offsets: wp.array(dtype=wp.int32),
    walk_links: wp.array(dtype=wp.vec4i),
    walk_cells: wp.array(dtype=quad),
    walk_mass_diagonal: wp.array(dtype=quad),
    walk_off_diagonal: wp.array(dtype=vector),
    accelerations: wp.array(dtype=vector),
    diag: wp.array(dtype=wp.int64),
):
    slot = wp.tid()
    if slot >= count:
        return
    i = sorted_indices[slot]
    if i < 0:
        return
    total = wp.min(walk_offsets[count], walk_capacity)
    body = walk_bodies[slot]
    p = vector(body[0], body[1], body[2])
    a = vector()
    interactions = wp.int32(0)
    overflow = wp.int32(0)
    entry = wp.int32(0)
    # Neighboring Morton slots usually visit the same cells. Schedule the
    # earliest outstanding cell together, preserving each target's own skip
    # decisions, force terms and summation order. Completed lanes participate
    # in the vote until every live lane is done, including partial final warps.
    # Preorder links let a vote select the next child or skip the subtree;
    # each lane still evaluates its own entries in the original order.
    mask = live_lanes()
    shared_entry = wp.int32(0)
    while shared_entry < total:
        link = read_int4(walk_links, shared_entry)
        start = link[0]
        end = link[1]
        skip = link[2]
        packed = link[3]
        if packed < 0:
            if entry == shared_entry:
                overflow = 1
                entry = total
            shared_entry = earliest_entry(mask, entry)
            continue
        count_node = packed & 16777215
        level = packed >> 24
        if count_node == 0:
            if entry == shared_entry:
                entry = skip
            shared_entry = skip
            continue
        if level == max_depth or count_node <= leaf_capacity:
            # Every slot in a node's range holds a sorted body, so the self test is
            # the slot; an inactive source was stored with zero mass.
            if entry == shared_entry:
                cursor = start
                while cursor <= end:
                    if cursor != slot:
                        source = read_float4(walk_bodies, cursor)
                        delta = vector(source[0], source[1], source[2]) - p
                        dist2 = wp.dot(delta, delta) + softening * softening
                        inv = inverse_root(dist2)
                        a += delta * (gravitational_constant * source[3] * inv * inv * inv)
                        interactions += 1
                    cursor += 1
                entry = skip
            shared_entry = skip
            continue
        if entry == shared_entry:
            cell = read_float4(walk_cells, entry)
            r = vector(cell[0], cell[1], cell[2]) - p
            d2 = wp.dot(r, r) + softening * softening
            contains_target = slot >= start and slot <= end
            if (not contains_target) and d2 > cell[3]:
                moments = read_float4(walk_mass_diagonal, entry)
                mass = moments[0]
                inv = inverse_root(d2)
                a += r * (gravitational_constant * mass * inv * inv * inv)
                if use_quadrupoles != 0:
                    oq = walk_off_diagonal[entry]
                    qx = moments[1] * r[0] + oq[0] * r[1] + oq[1] * r[2]
                    qy = oq[0] * r[0] + moments[2] * r[1] + oq[2] * r[2]
                    qz = oq[1] * r[0] + oq[2] * r[1] + moments[3] * r[2]
                    r_q_r = r[0] * qx + r[1] * qy + r[2] * qz
                    inv2 = inv * inv
                    inv5 = inv2 * inv2 * inv
                    inv7 = inv5 * inv2
                    a += vector(qx, qy, qz) * (-gravitational_constant * inv5)
                    a += r * (gravitational_constant * scalar(2.5) * r_q_r * inv7)
                interactions += 1
                entry = skip
            else:
                entry += 1
        if any_descends(mask, entry == shared_entry + 1):
            shared_entry += 1
        else:
            shared_entry = skip

    if overflow != 0:
        accelerations[i] = vector()
        wp.atomic_max(diag, 3, wp.int64(1))
    else:
        accelerations[i] = a
    wp.atomic_add(diag, 4, wp.int64(interactions))
