#include "common.h"

#ifdef GGML_METAL_HAS_TENSOR

constant bool FC_flash_attn_ext_tensor_has_mask  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 0)]];
constant bool FC_flash_attn_ext_tensor_has_sinks [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 1)]];
constant bool FC_flash_attn_ext_tensor_has_bias  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 2)]];
constant bool FC_flash_attn_ext_tensor_has_scap  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 3)]];

// ref: https://arxiv.org/pdf/2307.08691.pdf
template<
    typename T,                                 // Q, K, V and P types
    typename T4,
    short DK,                                   // K head size
    short DV,                                   // V head size
    short Q   = OP_FLASH_ATTN_EXT_TENSOR_NQPSG, // queries per threadgroup
    short C   = OP_FLASH_ATTN_EXT_TENSOR_NCPSG, // cache items per threadgroup
    short NSG = OP_FLASH_ATTN_EXT_TENSOR_NSG>   // number of simd groups
kernel void kernel_flash_attn_ext_tensor(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * blk,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NT = NW*NSG;
    constexpr short NQ = Q/NSG;
    constexpr short NC = C/NW; // columns per thread

    static_assert(DK % 4 == 0,  "DK must be divisible by 4");
    static_assert(Q % NSG == 0, "Q must be divisible by NSG");
    static_assert(C % NW == 0,  "C must be divisible by NW");

    const int iq3 = tgpig[2];
    const int iq2 = tgpig[1];
    const int iq1 = tgpig[0]*Q;

    const short tiitg = sgitg*NW + tiisg;

    threadgroup T     * sq = (threadgroup T     *) shmem;       // [Q, DK] queries
    threadgroup float * ss = (threadgroup float *) (sq + Q*DK); // [Q, C]  scores
    threadgroup T     * sp = (threadgroup T     *) (ss + Q*C);  // [Q, C]  probabilities
    threadgroup float * sr = (threadgroup float *) (sp + Q*C);  // [Q]     per-row scale of O
    threadgroup int   * sf = (threadgroup int   *) (sr + Q);    // [1]     last iteration (ic0 + 1) that rescaled O

    q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

    {
        const int ikv2 = iq2/(args.ne02/args.ne_12_2);
        const int ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }

    // with softcap the scale is small (scale/softcap), so it is applied to the scores to keep the precision of Q
    const float qscale = FC_flash_attn_ext_tensor_has_scap ? 1.0f : args.scale;

    // load the queries, with the scale folded in
    for (int i = tiitg; i < Q*DK/4; i += NT) {
        const int j = i/(DK/4);

        float4 q4 = 0.0f;
        if (iq1 + j < args.ne01) {
            q4 = ((device const float4 *) (q + j*args.nb01))[i%(DK/4)];
        }

        ((threadgroup T4 *) sq)[i] = (T4) (q4*qscale);
    }

    device const half * pm[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        pm[jj] = (device const half *) (mask + (iq1 + j)*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);
    }

    {
        const int nblk1 = (args.ne01 + Q - 1)/Q;
        const int nblk0 = (args.ne11 + C - 1)/C;

        blk += (((iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*nblk1 + iq1/Q)*nblk0;
    }

    float M[NQ];
    float S[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        M[jj] = -FLT_MAX/2;
        S[jj] = 0.0f;
    }

    float slope = 1.0f;

    // ALiBi
    if (FC_flash_attn_ext_tensor_has_bias) {
        const short h = iq2;

        const float base = h < args.n_head_log2 ? args.m0 : args.m1;
        const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

        slope = pow(base, exph);
    }

    const int sk = args.ns10;
    const int sv = args.ns20;

    auto tq = tensor(sq, dextents<int32_t, 2>(DK, Q));
    auto ts = tensor(ss, dextents<int32_t, 2>(C,  Q));
    auto tp = tensor(sp, dextents<int32_t, 2>(C,  Q));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, C, DK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, DV, C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    auto tv0 = tensor((device T *) v, dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));

    // the O matrix from the paper
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] = 0.0f;
        }
    }

    if (tiitg == 0) {
        sf[0] = 0;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the host guarantees ne11 % C == 0
    for (int ic0 = 0, ic = 0; ic < args.ne11; ++ic0, ic += C) {
        char blk_cur = 1;

        if (FC_flash_attn_ext_tensor_has_mask) {
            blk_cur = blk[ic0];

            if (blk_cur == 0) {
                continue;
            }
        }

        // Q*K^T
        {
            auto tk = tensor((device T *) (k + (uint64_t) ic*args.nb11), dextents<int32_t, 2>(DK, C), array<int, 2>({1, sk}));

            mm_qk.run(tq, tk, ts);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax
        FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
            const short j = jj*NSG + sgitg;

            float s[NC];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                s[ii] = ss[j*C + ii*NW + tiisg];
            }

            if (FC_flash_attn_ext_tensor_has_scap) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    s[ii] = args.logit_softcap*precise::tanh(s[ii]*args.scale);
                }
            }

            if (FC_flash_attn_ext_tensor_has_mask && blk_cur != 2 && iq1 + j < args.ne31) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    s[ii] += slope*(float) pm[jj][ic + ii*NW + tiisg];
                }
            }

            float m = M[jj];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                m = max(m, s[ii]);
            }

            m = simd_max(m);

            // lazy rescaling: move the running max only when it grows by more than 8 (e^8 fits in half)
            float ms = 1.0f;

            if (m > M[jj] + 8.0f) {
                ms    = exp(M[jj] - m);
                M[jj] = m;

                if (tiisg == 0) {
                    sf[0] = ic0 + 1;
                }
            }

            float sum = 0.0f;

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                // the sum uses the same rounded values as P*V
                const T p = (T) exp(s[ii] - M[jj]);

                sp[j*C + ii*NW + tiisg] = p;

                sum += (float) p;
            }

            S[jj] = S[jj]*ms + simd_sum(sum);

            if (tiisg == 0) {
                sr[j] = ms;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms)*O + P*V
        if (sf[0] == ic0 + 1) {
            FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }

        {
            auto tv = tensor((device T *) (v + (uint64_t) ic*args.nb21), dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));

            mm_pv.run(tp, tv, co);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        // the sink only adds to the denominator - its rescale of O is folded into the final scale
        float ms = 1.0f;

        if (FC_flash_attn_ext_tensor_has_sinks) {
            const float s = ((device const float *) sinks)[iq2];
            const float m = max(M[jj], s);

            ms = exp(M[jj] - m);

            S[jj] = S[jj]*ms + exp(s - m);
        }

        if (tiisg == 0) {
            sr[j] = S[jj] == 0.0f ? 0.0f : ms/S[jj];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
    }

    // store to global memory - rows past ne01 are clipped by the tensor extents
    device float * pdst = (device float *) dst + ((uint64_t) iq3*args.ne2*args.ne1 + iq2 + (uint64_t) iq1*args.ne1)*DV;

    auto td = tensor(pdst, dextents<int32_t, 2>(DV, args.ne01 - iq1), array<int, 2>({1, args.ne1*DV}));

    co.store(td);
}

// rem5: attention with the G query heads that share a KV head in one threadgroup (GQA), so each K/V block is read once
// for them (the tensor kernel above reads it once per query head). The queries come pre-scaled as half from
// kernel_rem5_fa_qh in the order the threadgroups read them, and the matrix units read them from device memory, so the
// threadgroup holds only scores and probabilities: Q = QB*G rows, 64 rows at QB 32 x G 2 = 24 KB of the 32 KB limit.
// Saluki prompt reading, head 256, 4 KV heads x 6: see the rem5 FA notes in ggml-metal-ops.cpp.
kernel void kernel_rem5_fa_qh(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device       half * qh,
        constant     int4 & g4,                 // DK, QB, G, number of query blocks
        uint gid [[thread_position_in_grid]]) {
    const int DK = g4.x, QB = g4.y, G = g4.z, NB = g4.w;
    const int ngrp = args.ne02 / G;
    // one thread per 4 values: index over [i3][grp][blk][hh][jq][DK/4]
    const int d4 = gid % (DK/4); int r = gid / (DK/4);
    const int jq = r % QB; r /= QB; const int hh = r % G; r /= G; const int b = r % NB; r /= NB; const int grp = r % ngrp; const int i3 = r / ngrp;
    if (i3 >= args.ne03) return;
    const int t = b*QB + jq, h = grp*G + hh;
    float4 v = 0.0f;
    if (t < args.ne01) v = ((device const float4 *)(q + (uint64_t) t*args.nb01 + (uint64_t) h*args.nb02 + (uint64_t) i3*args.nb03))[d4];
    const float qscale = FC_flash_attn_ext_tensor_has_scap ? 1.0f : args.scale;
    ((device half4 *) qh)[gid] = half4(v*qscale);
}

template<typename T, typename T4, short DK, short DV, short QB, short G, short C, short NSG>
kernel void kernel_rem5_fa_tensor_g(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * qh,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * blk,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short Q  = QB*G;
    constexpr short NQ = Q/NSG;
    constexpr short NC = C/NW;
    static_assert(Q % NSG == 0, "Q must be divisible by NSG");

    const int b   = tgpig[0];                 // query block
    const int grp = tgpig[1];                 // group of G query heads (one KV head)
    const int iq3 = tgpig[2];
    const int iq1 = b*QB;
    const int nblk = (args.ne01 + QB - 1)/QB;
    const short tiitg = sgitg*NW + tiisg;

    threadgroup float * ss = (threadgroup float *) shmem;        // [Q, C] scores
    threadgroup T     * sp = (threadgroup T     *) (ss + Q*C);   // [Q, C] probabilities
    threadgroup float * sr = (threadgroup float *) (sp + Q*C);   // [Q]    row scale of O
    threadgroup int   * sf = (threadgroup int   *) (sr + Q);     // [1]    last iteration that rescaled O

    {
        const int ikv2 = (grp*G)/(args.ne02/args.ne_12_2);
        const int ikv3 = iq3/(args.ne03/args.ne_12_3);
        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }
    device const T * qg = (device const T *) qh + ((uint64_t) ((iq3*(args.ne02/G) + grp)*nblk + b)*Q)*DK;

    device const half * pm[NQ];
    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg, jq = j % QB, h = grp*G + j / QB;
        pm[jj] = (device const half *) (mask + (iq1 + jq)*args.nb31 + (h%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);
    }
    {
        const int nblk0 = (args.ne11 + C - 1)/C;
        blk += (((iq3%args.ne33)*args.ne32 + ((grp*G)%args.ne32))*nblk + b)*nblk0;   // the host requires ne32 == 1
    }

    float M[NQ], S[NQ];
    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) { M[jj] = -FLT_MAX/2; S[jj] = 0.0f; }

    const int sk = args.ns10;
    const int sv = args.ns20;

    auto tq = tensor((device T *) qg, dextents<int32_t, 2>(DK, Q));
    auto ts = tensor(ss, dextents<int32_t, 2>(C,  Q));
    auto tp = tensor(sp, dextents<int32_t, 2>(C,  Q));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, C, DK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, DV, C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    auto tv0 = tensor((device T *) v, dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) if (co.is_valid_element(i)) co[i] = 0.0f;
    if (tiitg == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ic0 = 0, ic = 0; ic < args.ne11; ++ic0, ic += C) {
        char blk_cur = 1;
        if (FC_flash_attn_ext_tensor_has_mask) {
            blk_cur = blk[ic0];
            if (blk_cur == 0) continue;
        }
        {
            auto tk = tensor((device T *) (k + (uint64_t) ic*args.nb11), dextents<int32_t, 2>(DK, C), array<int, 2>({1, sk}));
            mm_qk.run(tq, tk, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
            const short j = jj*NSG + sgitg, jq = j % QB;
            float s[NC];
            FOR_UNROLL (short ii = 0; ii < NC; ++ii) s[ii] = ss[j*C + ii*NW + tiisg];
            if (FC_flash_attn_ext_tensor_has_scap) FOR_UNROLL (short ii = 0; ii < NC; ++ii) s[ii] = args.logit_softcap*precise::tanh(s[ii]*args.scale);
            if (FC_flash_attn_ext_tensor_has_mask && blk_cur != 2 && iq1 + jq < args.ne31) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) s[ii] += (float) pm[jj][ic + ii*NW + tiisg];
            }
            float m = M[jj];
            FOR_UNROLL (short ii = 0; ii < NC; ++ii) m = max(m, s[ii]);
            m = simd_max(m);
            float ms = 1.0f;
            if (m > M[jj] + 8.0f) { ms = exp(M[jj] - m); M[jj] = m; if (tiisg == 0) sf[0] = ic0 + 1; }
            float sum = 0.0f;
            FOR_UNROLL (short ii = 0; ii < NC; ++ii) { const T p = (T) exp(s[ii] - M[jj]); sp[j*C + ii*NW + tiisg] = p; sum += (float) p; }
            S[jj] = S[jj]*ms + simd_sum(sum);
            if (tiisg == 0) sr[j] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sf[0] == ic0 + 1) {
            FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
        {
            auto tv = tensor((device T *) (v + (uint64_t) ic*args.nb21), dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));
            mm_pv.run(tp, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;
        float ms = 1.0f;
        if (FC_flash_attn_ext_tensor_has_sinks) {
            const float s = ((device const float *) sinks)[grp*G + j / QB];
            const float m = max(M[jj], s);
            ms = exp(M[jj] - m);
            S[jj] = S[jj]*ms + exp(s - m);
        }
        if (tiisg == 0) sr[j] = S[jj] == 0.0f ? 0.0f : ms/S[jj];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // each row goes to its own head: dst [DV] at (i3*ne2*ne1 + head + token*ne1)*DV
    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (!co.is_valid_element(i)) continue;
        const auto idx = co.get_multidimensional_index(i);
        const int d = idx[0], j = idx[1], jq = j % QB, h = grp*G + j / QB;
        if (iq1 + jq >= args.ne01) continue;
        ((device float *) dst)[((uint64_t) iq3*args.ne2*args.ne1 + h + (uint64_t) (iq1 + jq)*args.ne1)*DV + d] = co[i]*sr[j];
    }
}

typedef decltype(kernel_rem5_fa_tensor_g<half, half4, 256, 256, 32, 2, 64, 16>) rem5_fa_tensor_g_t;
template [[host_name("kernel_rem5_fa_tensor_g_f16_dk256_g2")]] kernel rem5_fa_tensor_g_t kernel_rem5_fa_tensor_g<half, half4, 256, 256, 32, 2, 64, 16>;
template [[host_name("kernel_rem5_fa_tensor_g_f16_dk256_g3")]] kernel rem5_fa_tensor_g_t kernel_rem5_fa_tensor_g<half, half4, 256, 256, 16, 3, 64, 16>;
template [[host_name("kernel_rem5_fa_tensor_g_f16_dk256_g6")]] kernel rem5_fa_tensor_g_t kernel_rem5_fa_tensor_g<half, half4, 256, 256, 8, 6, 64, 16>;
template [[host_name("kernel_rem5_fa_tensor_g_f16_dk256_g2n8")]] kernel rem5_fa_tensor_g_t kernel_rem5_fa_tensor_g<half, half4, 256, 256, 32, 2, 64, 8>;
template [[host_name("kernel_rem5_fa_tensor_g_f16_dk256_g2n32")]] kernel rem5_fa_tensor_g_t kernel_rem5_fa_tensor_g<half, half4, 256, 256, 32, 2, 64, 32>;
template [[host_name("kernel_rem5_fa_tensor_g_f16_dk256_g2q64")]] kernel rem5_fa_tensor_g_t kernel_rem5_fa_tensor_g<half, half4, 256, 256, 64, 2, 32, 32>;
template [[host_name("kernel_rem5_fa_tensor_g_f16_dk256_g2q64n16")]] kernel rem5_fa_tensor_g_t kernel_rem5_fa_tensor_g<half, half4, 256, 256, 64, 2, 32, 16>;

typedef decltype(kernel_flash_attn_ext_tensor<half, half4, 64, 64>) flash_attn_ext_tensor_t;

template [[host_name("kernel_flash_attn_ext_tensor_f16_dk64_dv64"  )]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk128_dv128")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk192_dv128")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk256_dv256")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk512_dv512")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk576_dv512")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 576, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;

template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk64_dv64"  )]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk128_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk192_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk256_dv256")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk512_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk576_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 576, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;

#endif // GGML_METAL_HAS_TENSOR
