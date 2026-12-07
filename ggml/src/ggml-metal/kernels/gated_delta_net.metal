#include "common.h"

constant short FC_gated_delta_net_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30 [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K    [[function_constant(FC_GATED_DELTA_NET + 2)]];

#if 1
template<short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30
#define K   FC_gated_delta_net_K

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    const uint i20 = tgpig.x*NSG + ty; // row within S_v

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    // input state layout [S_v, S_v, H, n_seqs] (s0 only): per-seq stride is H*D.
    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_in_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;
    device const float * s_ptr = (device const float *) (s) + state_in_base;

    float ls[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        ls[j] = s_ptr[is];
    }

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K, only slots 0..n_tokens-1 are written; older slots are caller-owned.

    // output state base offset: after attention scores
    const uint attn_size = args.ne22 * args.ne21 * S_v * args.ne23;
    // output state per-slot size: S_v * S_v * H * n_seqs
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    // per-(seq,head) offset within a slot
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + attn_size;
    const uint slot_stride = fused ? (uint)args.nb_out : state_size_per_snap;

    for (short t = 0; t < args.ne22; t++) {
        float s_k = 0.0f;

        if (G == 1) {
            const float g_exp = exp(g_ptr[0]);

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= g_exp;

                s_k += ls[j]*k_ptr[is];
            }
        } else {
            // KDA
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= exp(g_ptr[is]);

                s_k += ls[j]*k_ptr[is];
            }
        }

        s_k = simd_sum(s_k);

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        float y = 0.0f;

        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            ls[j] += k_ptr[is]*d;

            y += ls[j]*q_ptr[is];
        }

        y = simd_sum(y);

        if (tx == 0) {
            dst_attn[t*args.ne21*S_v] = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        if (K > 1) {
            const int target_slot = (int)args.ne22 - 1 - (int)t;
            if (target_slot >= 0 && target_slot < (int)K) {
                device float * dst_state = (device float *)state_out + (uint)target_slot * slot_stride + state_out_base;
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    dst_state[is] = ls[j];
                }
            }
        }
    }

    if (K == 1) {
        device float * dst_state = (device float *)state_out + state_out_base;
        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            dst_state[is] = ls[j];
        }
    }

#undef S_v
#undef G
#undef K
}

typedef decltype(kernel_gated_delta_net_impl<4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4>;

#else
// a simplified version of the above
// no performance improvement, so keep the above version for now

template<typename T, short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B
    const uint i21 = tgpig.y; // H
    const uint i20 = tgpig.x*NSG + ty;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    device const float * s_ptr = (device const float *) (s) + (i23*args.ne21 + i21)*S_v*S_v + i20;

    float lsf[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        lsf[j] = s_ptr[is*S_v];
    }

    thread T * ls = (thread T *) (lsf);

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr  = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr  = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    for (short t = 0; t < args.ne22; t++) {
        device const T * qt_ptr = (device const T *) (q_ptr);
        device const T * kt_ptr = (device const T *) (k_ptr);
        device const T * gt_ptr = (device const T *) (g_ptr);

        if (G == 1) {
            *ls *= exp(g_ptr[0]);
        } else {
            // KDA
            *ls *= exp(gt_ptr[tx]);
        }

        const float s_k = simd_sum(dot(*ls, kt_ptr[tx]));

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        *ls += kt_ptr[tx]*d;

        const float y = simd_sum(dot(*ls, qt_ptr[tx]));

        if (tx == 0) {
            *dst_attn = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        dst_attn += args.ne21*S_v;
    }

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + args.ne23*args.ne22*args.ne21*S_v;
    const uint slot_stride = fused ? (uint)args.nb_out : S_v*S_v;

    device float * dst_state  = (device float *)state_out + (i23*args.ne21 + i21)*slot_stride + i20;
    device T     * dstt_state = (device T     *) (dst_state);

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        dst_state[is*S_v] = lsf[j];
    }

#undef S_v
#undef G
}

typedef decltype(kernel_gated_delta_net_impl<float4, 4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float4, 4>;
#endif

// appllama (M5): prompt-reading scan of the gated delta rule with the token stream staged in threadgroup memory.
// One threadgroup: 16 rows of one value head's 128 x 128 state (fp32, in registers). A row is shared by 8 lanes, each
// owning 16 key columns, so a dot product over the key dimension is 16 FMAs and 3 shuffle steps (the original kernel:
// 32 lanes x 4 columns, 5 steps). Blocks of AL_GDN_TB tokens of q, k (128 each), v (the group's 16 rows), gate and beta
// are loaded once per threadgroup into threadgroup memory, so the per-token dependent chain reads no device memory
// (the original reads q and k from device memory per token in every one of a head's 128 rows).
// Only the plain case: S_v = 128, scalar gate (G == 1). rem5: with K snapshot slots (args.k_snap > 1), slot s gets the
// state s tokens before the end, like kernel_gated_delta_net_impl.
#define AL_GDN_ROWS 16
#define AL_GDN_TB   16
kernel void kernel_gated_delta_net_appl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sgi   [[simdgroup_index_in_threadgroup]]) {
    constexpr int D = 128;
    threadgroup float tq[AL_GDN_TB][D];
    threadgroup float tk[AL_GDN_TB][D];
    threadgroup float tv[AL_GDN_TB][AL_GDN_ROWS];
    threadgroup float tg[AL_GDN_TB];
    threadgroup float tb[AL_GDN_TB];

    const uint i23 = tgpig.z, i21 = tgpig.y;
    const uint row0 = tgpig.x * AL_GDN_ROWS;
    const uint lrow = sgi * 4 + lane / 8;          // 4 simdgroups x 4 rows
    const uint col0 = (lane % 8) * 16;             // 8 lanes per row x 16 columns
    const uint i20 = row0 + lrow;
    const uint i01 = i21 % args.ne01, i11 = i21 % args.ne11;
    const float scale = 1.0f / sqrt((float) D);

    device const float * s_ptr = (device const float *) s + ((i23*args.ne21 + i21)*D*D + i20*D);
    float ls[16];
    FOR_UNROLL (short j = 0; j < 16; j++) ls[j] = s_ptr[col0 + j];

    device const float * q_base = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_base = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_base = (device const float *) (v + i23*args.nb23 + i21*args.nb21);
    device const float * b_base = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_base = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21);
    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*D + i20;

    const int T = args.ne22;

    const bool fused = args.nb_out > 0;
    const uint attn_size = args.ne22 * args.ne21 * D * args.ne23;
    device float * state_out = fused ? (device float *) dst_fuse : (device float *) dst + attn_size;
    const uint slot_stride = fused ? (uint) args.nb_out : (uint) (D * D * args.ne21 * args.ne23);
    const uint state_base = (i23*args.ne21 + i21)*D*D + i20*D;

    for (int t0 = 0; t0 < T; t0 += AL_GDN_TB) {
        const int n = min(AL_GDN_TB, T - t0);
        // stage the block (128 threads)
        for (int e = tid; e < n * D; e += 128) {
            const int t = e / D, c = e % D;
            tq[t][c] = q_base[(t0 + t)*args.ns02 + c];
            tk[t][c] = k_base[(t0 + t)*args.ns12 + c];
        }
        for (int e = tid; e < n * AL_GDN_ROWS; e += 128) {
            const int t = e / AL_GDN_ROWS, r = e % AL_GDN_ROWS;
            tv[t][r] = v_base[(t0 + t)*args.ns22 + row0 + r];
        }
        if (tid < n) { tg[tid] = exp(g_base[(t0 + tid)*args.ne21]); tb[tid] = b_base[(t0 + tid)*args.ne21]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int t = 0; t < n; t++) {
            const float ge = tg[t];
            float sk = 0.0f;
            FOR_UNROLL (short j = 0; j < 16; j++) { ls[j] *= ge; sk += ls[j] * tk[t][col0 + j]; }
            sk += simd_shuffle_xor(sk, 4); sk += simd_shuffle_xor(sk, 2); sk += simd_shuffle_xor(sk, 1);
            const float d = (tv[t][lrow] - sk) * tb[t];
            float y = 0.0f;
            FOR_UNROLL (short j = 0; j < 16; j++) { ls[j] += tk[t][col0 + j] * d; y += ls[j] * tq[t][col0 + j]; }
            y += simd_shuffle_xor(y, 4); y += simd_shuffle_xor(y, 2); y += simd_shuffle_xor(y, 1);
            if ((lane % 8) == 0) dst_attn[(t0 + t)*args.ne21*D] = y * scale;
            const int slot = T - 1 - (t0 + t);
            if (slot > 0 && slot < args.k_snap) {
                device float * ds = state_out + (uint) slot * slot_stride + state_base;
                FOR_UNROLL (short j = 0; j < 16; j++) ds[col0 + j] = ls[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float * dst_state = state_out + state_base;
    FOR_UNROLL (short j = 0; j < 16; j++) dst_state[col0 + j] = ls[j];
}
