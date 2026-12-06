#include "common.h"
#include "dequantize.h"

constant bool FC_mul_mm_bc_inp [[function_constant(FC_MUL_MM + 0)]];
constant bool FC_mul_mm_bc_out [[function_constant(FC_MUL_MM + 1)]];
constant short FC_mul_mm_ne12  [[function_constant(FC_MUL_MM + 2)]];
constant short FC_mul_mm_ne13  [[function_constant(FC_MUL_MM + 3)]];
constant short FC_mul_mm_r2    [[function_constant(FC_MUL_MM + 4)]];
constant short FC_mul_mm_r3    [[function_constant(FC_MUL_MM + 5)]];
constant int32_t FC_mul_mm_id_map0_ne02 [[function_constant(FC_MUL_MM + 7)]];

// each block_q contains 16*nl weights
#ifdef GGML_METAL_HAS_TENSOR
template<
    typename SA, typename SA_4x4, typename SA_8x8,
    typename SB, typename SB_2x4, typename SB_8x8,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread SA_4x4 &),
    typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    (void) sgitg;

    // Matrix dimensions: A(M,K) x B(K,N) -> C(M,N)
    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;

    // Batch dimension handling
    const int im = tgpig.z;
    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    // Batch offsets for srcA and srcB
    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;

    // Tile dimensions
    constexpr int NRB = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X;
    constexpr int NRA = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y;

    // Tile offsets in output matrix
    const int ra = tgpig.y * NRA;
    const int rb = tgpig.x * NRB;

    // Threadgroup memory for dequantized A tile only
    threadgroup SA * sa = (threadgroup SA *)(shmem);

    // Work-item count for A loading
    constexpr int A_WORK_ITEMS = NRA * N_MM_NK;
    constexpr int NUM_THREADS = N_SIMDWIDTH * N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y;

    // tA wraps threadgroup memory
    auto tA = tensor(sa, dextents<int32_t, 2>(N_MM_NK_TOTAL, NRA));

    // tB wraps device memory directly
    device T1 * ptrB = (device T1 *)(srcB + args.nb12*i12 + args.nb13*i13);
    const int strideB = args.nb11 / sizeof(T1);
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, strideB}));

    // Configure matmul operation
    // note: K is dynamic_extent (clamped to the valid range in PHASE 2), since a static
    //       N_MM_NK_TOTAL K tile would read src1 out of bounds when K % N_MM_NK_TOTAL != 0
    // ref: https://github.com/ggml-org/llama.cpp/pull/27064
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    // Accumulate partial results over K dimension
    for (int loop_k = 0; loop_k < K; loop_k += N_MM_NK_TOTAL) {
        // === PHASE 1: Dequantization of A into threadgroup memory ===
        for (int work = tiitg; work < A_WORK_ITEMS; work += NUM_THREADS) {
            const int row = work / N_MM_NK;
            const int k_chunk = work % N_MM_NK;
            const int k_pos = loop_k + k_chunk * 16;
            const short k_base = k_chunk * 16;

            // Bounds check: skip device read if row is out of matrix bounds
            if (ra + row < M) {
                if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
                    // Element-wise reads when K is not aligned (nb01 not aligned for half4x4/float4x4).
                    // MSL spec Table 2.5: half4x4 requires 8-byte alignment. When K is odd,
                    // nb01 = K*2 is not 8-byte aligned, so odd-row pointers are misaligned.
                    // Mirrors the legacy kernel's existing guard.
                    device const T0 * row_ptr = (device const T0 *)(srcA + args.nb01 * (ra + row) + offset0);

                    FOR_UNROLL (short i = 0; i < 16; i++) {
                        sa[row * N_MM_NK_TOTAL + (k_base + i)] = (k_pos + i < K) ? (SA) row_ptr[k_pos + i] : (SA)0;
                    }
                } else {
                    const int block_idx = k_pos / (16 * nl);
                    const short il = (k_pos / 16) % nl;

                    device const block_q * row_ptr = (device const block_q *)(srcA + args.nb01 * (ra + row) + offset0);

                    SA_4x4 temp_a;
                    dequantize_func(row_ptr + block_idx, il, temp_a);

                    if (k_pos + 16 <= K) {
                        // appllama (M5): four aligned 4-wide threadgroup stores instead of 16 scalar ones
                        // (row*N_MM_NK_TOTAL + k_base is a multiple of 16 elements)
                        threadgroup SA * dst = sa + row * N_MM_NK_TOTAL + k_base;
                        FOR_UNROLL (short r = 0; r < 4; r++) {
                            *((threadgroup vec<SA, 4> *)(dst + 4*r)) = (vec<SA, 4>) temp_a[r];
                        }
                    } else {
                        FOR_UNROLL (short i = 0; i < 16; i++) {
                            // Zero-pad A for K positions beyond valid range (handles partial K iterations)
                            sa[row * N_MM_NK_TOTAL + (k_base + i)] = (k_pos + i < K) ? temp_a[i/4][i%4] : (SA)0;
                        }
                    }
                }
            } else {
                // Zero-pad rows beyond matrix bounds
                FOR_UNROLL (short i = 0; i < 16; i++) {
                    sa[row * N_MM_NK_TOTAL + (k_base + i)] = (SA)0;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // === PHASE 2: Tensor matmul ===
        // Clamp the K extent of both operand tensors to the remaining valid K range so
        // the dynamic-K op never reads past the K extent of src1 (or the staged A tile).
        const int kExt = min(N_MM_NK_TOTAL, K - loop_k);

        auto tAv = tensor(sa, dextents<int32_t, 2>(kExt, NRA), array<int, 2>({1, N_MM_NK_TOTAL}));
        auto tBv = tensor(ptrB + loop_k + rb * strideB, dextents<int32_t, 2>(kExt, N - rb), array<int, 2>({1, strideB}));

        mm.run(tBv, tAv, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store result tile to output matrix (with batch offset)
    // a slice is not used because its byte offset is int32 and wraps at 2 GiB
    // ref: https://github.com/ggml-org/llama.cpp/pull/28748
    const int tileM = min(NRA, M - ra);
    const int tileN = min(NRB, N - rb);

    device float * dstTile = (device float *)dst + (uint64_t) im * N * M + (uint64_t) rb * M + ra;

    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

#else

template<
    typename S0, typename S0_4x4, typename S0_8x8,
    typename S1, typename S1_2x4, typename S1_8x8,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &),
    typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + 4096);

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;
    const short    offset1 = il0/nl;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);

    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? (S0) *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // NOTE: this is massively slower.. WTF?
                //sa[64*ib + 8*ly + lx] = temp_a[i/4][i%4];

                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
              //const short lx = (tiitg/NL1)%8;
              //const short ly = i;

                const short ib = 4*sx + sy;

                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

          //const short dx = sx;
          //const short dy = sy;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load matrices from threadgroup memory and conduct outer products
        threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsma += 8*64;
            lsmb += 4*64;
        }
    }

    if (!FC_mul_mm_bc_out || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        // if no bounds checks on the output are needed, we can directly write to device memory
        device float * C = (device float *) dst +
            (r0 + 32*(sgitg &  1)) + \
            (uint64_t) (r1 + 16*(sgitg >> 1))*args.ne0 + (uint64_t) im*args.ne1*args.ne0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + (uint64_t) 8*args.ne0*(i/4), args.ne0, 0, false);
        }
    } else {
        // block is smaller than 64x32, we should avoid writing data outside of the matrix
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += NR1) {
                device float  * D  = (device float  *) dst + r0 + (uint64_t) (r1 + j)*args.ne0 + (uint64_t) im*args.ne1*args.ne0;
                device float4 * D4 = (device float4 *) D;

                threadgroup float  * C  = temp_str + (j*NR0);
                threadgroup float4 * C4 = (threadgroup float4 *) C;

                int i = 0;
                for (; i < nr0/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }

                i *= 4;
                for (; i < nr0; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}

#endif // GGML_METAL_HAS_TENSOR

template<short ne20> // n_expert_used
kernel void kernel_mul_mm_id_map0(
        constant ggml_metal_kargs_mul_mm_id_map0 & args,
        device  const char * src2,
        device        char * htpe,
        device        char * hids,
        threadgroup   char * shmem [[threadgroup(0)]],
        ushort tpitg[[thread_position_in_threadgroup]],
        ushort   ntg[[threads_per_threadgroup]]) {
    const short ide = tpitg; // expert id

    // per expert: entry count (pass 1), replaced by the base offset of the slice (pass 2)
    threadgroup uint32_t * cnt = (threadgroup uint32_t *) (shmem);
    threadgroup uint32_t * bas = cnt + FC_mul_mm_id_map0_ne02;

    // staging of the ids of ntg tokens
    threadgroup uint16_t * sids = (threadgroup uint16_t *) (bas + FC_mul_mm_id_map0_ne02);

    // pass 1: count the entries of this expert - every occurrence of this expert within the
    // ids is an entry (duplicate ids produce multiple entries for the same token)
    uint32_t n_all = 0;

    for (int i21 = 0; i21 < args.ne21; i21 += ntg) { // n_tokens
        if (i21 + tpitg < args.ne21) {
            device const int32_t * src2_i32 = (device const int32_t *) (src2 + (i21 + tpitg)*args.nb21);

            // 0xFFFF marks a skipped slot, it never matches an expert since ne02 fits in a threadgroup
            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                const int32_t id = src2_i32[i20];
                sids[tpitg*ne20 + i20] = id == -1 ? 0xFFFF : (uint16_t) id;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short t = 0; t < ntg; t++) {
            if (i21 + t >= args.ne21) {
                break;
            }

            threadgroup const uint16_t * sids_t = sids + t*ne20;

            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                n_all += sids_t[i20] == ide;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cnt[ide] = n_all;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // exclusive prefix sum over the counts: the entries of this expert start at bas[ide] -
    // every slice is padded by one entry for the uniform dummy store of pass 2 - and emit the
    // entry tile descriptors of kernel_mul_mm_id: (expert, first entry, valid rows) per tile
    if (tpitg == 0) {
        constexpr uint32_t NTILE = 32; // must match NR1 of kernel_mul_mm_id

        uint32_t base = 0;
        uint32_t tile = 0;

        device uint32_t * tpe_u32 = (device uint32_t *) (htpe);

        for (int e = 0; e < FC_mul_mm_id_map0_ne02; ++e) {
            const uint32_t n = cnt[e];

            bas[e] = base;

            for (uint32_t k = 0; k < n; k += NTILE) {
                tpe_u32[1 + 3*tile    ] = e;
                tpe_u32[1 + 3*tile + 1] = base + k;
                tpe_u32[1 + 3*tile + 2] = n - k < NTILE ? n - k : NTILE;

                tile++;
            }

            base += n + 1;
        }

        tpe_u32[0] = tile;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // pass 2: write the entries of this expert into its slice of the compact list
    device int32_t * ids_i32 = (device int32_t *) (hids);

    uint32_t ient = bas[ide];

    for (int i21 = 0; i21 < args.ne21; i21 += ntg) { // n_tokens
        if (i21 + tpitg < args.ne21) {
            device const int32_t * src2_i32 = (device const int32_t *) (src2 + (i21 + tpitg)*args.nb21);

            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                sids[tpitg*ne20 + i20] = src2_i32[i20];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short t = 0; t < ntg; t++) {
            if (i21 + t >= args.ne21) {
                break;
            }

            threadgroup const uint16_t * sids_t = sids + t*ne20;

            short first = -1;
            short n_ents = 0;

            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                const short hit = sids_t[i20] == ide;

                first = hit && first < 0 ? i20 : first;
                n_ents += hit;
            }

            // one store per token for every thread, regardless of the match - conditional
            // stores of the divergent lanes are very slow - the dummy value of the tokens
            // without a match lands on the padding slot of this slice and is never read
            ids_i32[ient] = first >= 0 ? (i21 + t)*ne20 + first : 0;

            if (n_ents > 1) {
                // duplicate ids: the remaining matches of this token
                short j = 1;

                FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                    if (sids_t[i20] == ide && i20 != first) {
                        ids_i32[ient + j] = (i21 + t)*ne20 + i20;
                        j += 1;
                    }
                }
            }

            ient += n_ents;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// kernel_mul_mm_id only writes the rows that an expert owns, so the skipped rows are zeroed here
kernel void kernel_mul_mm_id_zero(
        constant ggml_metal_kargs_mul_mm_id_zero & args,
        device const char * src2,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i20 = tgpig.x; // slot
    const int i21 = tgpig.y; // token

    const int32_t id = ((device const int32_t *) (src2 + i21*args.nb21))[i20];

    if (id != -1) {
        return;
    }

    device float * dst_row = (device float *) (dst + i20*args.nb1 + i21*args.nb2);

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        dst_row[i0] = 0.0f;
    }
}

typedef decltype(kernel_mul_mm_id_map0<1>) kernel_mul_mm_id_map0_t;

template [[host_name("kernel_mul_mm_id_map0_ne20_1" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<1>;
template [[host_name("kernel_mul_mm_id_map0_ne20_2" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<2>;
template [[host_name("kernel_mul_mm_id_map0_ne20_4" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<4>;
template [[host_name("kernel_mul_mm_id_map0_ne20_5" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<5>;
template [[host_name("kernel_mul_mm_id_map0_ne20_6" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<6>;
template [[host_name("kernel_mul_mm_id_map0_ne20_8" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<8>;
template [[host_name("kernel_mul_mm_id_map0_ne20_9" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<9>;
template [[host_name("kernel_mul_mm_id_map0_ne20_10")]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<10>;
template [[host_name("kernel_mul_mm_id_map0_ne20_16")]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<16>;
template [[host_name("kernel_mul_mm_id_map0_ne20_22")]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<22>;

// TODO: refactor into two seperate functions to avoid ifdef branching: with and without tensor support
template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm_id(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + 4096);

#ifdef GGML_METAL_HAS_TENSOR
    threadgroup float * sc = (threadgroup float *)(shmem);
#endif

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int tile = tgpig.x; // entry tile, described by the prepass
    const int r0   = tgpig.y*NR0;

    device const uint32_t * tpe_u32 = (device const uint32_t *) (htpe);
    device const int32_t  * ids_i32 = (device const int32_t  *) (hids);

    // the prepass emits one (expert, first entry, valid rows) descriptor per tile that has
    // work - the grid is sized by a static upper bound, so the tail early exits
    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int im  = tpe_u32[1 + 3*tile];     // expert
    const int idb = tpe_u32[1 + 3*tile + 1]; // first entry of this tile in hids

    // number of entries in this tile, always <= NR1
    const short nr1 = (short) ((tpe_u32[1 + 3*tile + 2] < NR1) ? tpe_u32[1 + 3*tile + 2] : NR1);

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63

    const short il0 = (tiitg % NL0);

    const short i13 = 0;

    const uint64_t offset0 = im*args.nb02 + i13*args.nb03;
    const short    offset1 = il0/nl;

    const short iy = 8*(tiitg % NL1);

    // skip the upper half of the token tile when the expert did not fill it
    constexpr short NR1H = NR1/2;

#ifndef GGML_METAL_HAS_TENSOR
    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];
#else
    auto tA  = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));

    // sb is [NR1][NK] row-major
    auto tB0 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb,             dextents<int32_t, 2>(NK, NR1H));
    auto tB1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb + NR1H*NK,   dextents<int32_t, 2>(NK, NR1H));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR1H, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

#endif

    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    short il = il0;

    const int id = ids_i32[idb + lr1];

    const short i11 = (id % args.ne20) % args.ne11;
    const int   i12 = (id / args.ne20);

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*i11
        + args.nb10*iy);

    const bool has_hi = nr1 > NR1H;

#ifndef GGML_METAL_HAS_TENSOR
    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    // simdgroups 2,3 own rows NR1H..NR1-1
    const bool sg_active = has_hi || sgitg < 2;
#else
    auto cT0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
    auto cT1 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
#endif

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
#ifndef GGML_METAL_HAS_TENSOR
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? (S0) *((device T0 *) x + i) : (S0) 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // NOTE: this is massively slower.. WTF?
                //sa[64*ib + 8*ly + lx] = temp_a[i/4][i%4];

                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
              //const short lx = (tiitg/NL1)%8;
              //const short ly = i;

                const short ib = 4*sx + sy;

                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

          //const short dx = sx;
          //const short dy = sy;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }
#else
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = i%8;
                const short ly = (tiitg/NL0)%8;
                //const short lx = (tiitg/NL0)%8;
                //const short ly = i%8;

                *(sa + NK*(8*sy + ly) + 8*sx + lx) = loop_k + 16*il + i < args.ne00 ? (S0) *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = i%8;
                const short ly = (tiitg/NL0)%8;
                //const short lx = (tiitg/NL0)%8;
                //const short ly = i%8;

                *(sa + NK*(8*sy + ly) + 8*sx + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
                //const short lx = (tiitg/NL1)%8;
                //const short ly = i;

                *(sb + NK*(8*sy + ly) + 8*sx + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

            //const short lx = i;
            const short ly = (tiitg/NL1)%8;
            //const short lx = (tiitg/NL1)%8;
            //const short ly = i;

            *(threadgroup S1_2x4 *)(sb + NK*(8*sy + ly) + 8*sx) = (S1_2x4)(*((device T1_2x4 *) y));
        }
#endif

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

#ifndef GGML_METAL_HAS_TENSOR
        if (sg_active) {
            // load matrices from threadgroup memory and conduct outer products
            threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
            threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

            FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 4; i++) {
                    simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
                }

                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 2; i++) {
                    simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
                }

                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 8; i++){
                    simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
                }

                lsma += 8*64;
                lsmb += 4*64;
            }
        }
#else
        auto sA  = tA.slice(0, 0);
        auto sB0 = tB0.slice(0, 0);

        mm.run(sB0, sA, cT0);

        if (has_hi) {
            auto sB1 = tB1.slice(0, 0);

            mm.run(sB1, sA, cT1);
        }
#endif
    }

    // block is smaller than 64x32, we should avoid writing data outside of the matrix
    threadgroup_barrier(mem_flags::mem_threadgroup);

#ifdef GGML_METAL_HAS_TENSOR
    auto tC0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc,             dextents<int32_t, 2>(NR0, NR1H));
    cT0.store(tC0);

    if (has_hi) {
        auto tC1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + NR1H*NR0, dextents<int32_t, 2>(NR0, NR1H));
        cT1.store(tC1);
    }
#else
    if (sg_active) {
        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }
    }
#endif

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = sgitg; j < nr1; j += 4) {
        const int id = ids_i32[idb + j];

        const short ide = id % args.ne20;
        const int   idt = id / args.ne20;

        device float  * D  = (device float  *) dst + r0 + (uint64_t) ide*args.ne0 + (uint64_t) idt*args.ne1*args.ne0;
        device float4 * D4 = (device float4 *) D;

        threadgroup float  * C  = (threadgroup float  *) shmem + j*NR0;
        threadgroup float4 * C4 = (threadgroup float4 *) C;

        int i = tiisg;
        for (; i < nr0/4; i += 32) {
            *(D4 + i) = *(C4 + i);
        }

        i = (4*(nr0/4)) + tiisg;
        for (; i < nr0; i += 32) {
            *(D + i) = *(C + i);
        }
    }
}

//
// matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_t;

template [[host_name("kernel_mul_mm_f32_f32")]]     kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_f16_f32")]]     kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   float, float2x4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_bf16_f32")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, float,  float2x4>;
template [[host_name("kernel_mul_mm_bf16_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, bfloat, bfloat2x4>;
#endif
template [[host_name("kernel_mul_mm_q1_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q1_0,    8,     dequantize_q1_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q2_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_0,    4,     dequantize_q2_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q4_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q4_1_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q5_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q5_1_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q8_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_mxfp4_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q2_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q3_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q4_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q5_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q6_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_xxs_f32")]] kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_xs_f32")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq3_xxs_f32")]] kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq3_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq1_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq1_m_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq4_nl_f32")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq4_xs_f32")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tq2_0_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_tq2_0,   QK_NL, dequantize_tq2_0,   float,  float4x4,  float, float2x4>;

template [[host_name("kernel_mul_mm_f32_f16")]]     kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_f16_f16")]]     kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   half, half2x4>;
template [[host_name("kernel_mul_mm_q1_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q1_0,    8,     dequantize_q1_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q2_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_0,    4,     dequantize_q2_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q4_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q4_1_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q5_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q5_1_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q8_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_mxfp4_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q2_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q3_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q4_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q5_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q6_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq2_xxs_f16")]] kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq2_xs_f16")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq3_xxs_f16")]] kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq3_s_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq2_s_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq1_s_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq1_m_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq4_nl_f16")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq4_xs_f16")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tq2_0_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_tq2_0,   QK_NL, dequantize_tq2_0,   float,  float4x4,  half, half2x4>;

//
// indirect matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm_id<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_id;

template [[host_name("kernel_mul_mm_id_f32_f32")]]     kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_f16_f32")]]     kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   float, float2x4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_bf16_f32")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, float, float2x4>;
#endif
template [[host_name("kernel_mul_mm_id_q1_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q1_0,    8,     dequantize_q1_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q2_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_0,    4,     dequantize_q2_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q4_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q4_1_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q5_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q5_1_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q8_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_mxfp4_f32")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4>;
#else
template [[host_name("kernel_mul_mm_id_mxfp4_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4>;
#endif
template [[host_name("kernel_mul_mm_id_q2_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q3_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q4_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q5_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q6_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f32")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f32")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq3_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq2_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq1_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq1_m_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tq2_0_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_tq2_0,   QK_NL, dequantize_tq2_0,   float,  float4x4,  float, float2x4>;

template [[host_name("kernel_mul_mm_id_f32_f16")]]     kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_f16_f16")]]     kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   half, half2x4>;
template [[host_name("kernel_mul_mm_id_q1_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q1_0,    8,     dequantize_q1_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q2_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_0,    4,     dequantize_q2_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q4_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q4_1_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q5_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q5_1_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q8_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  half, half2x4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_mxfp4_f16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  half, half2x4>;
#else
template [[host_name("kernel_mul_mm_id_mxfp4_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  half, half2x4>;
#endif
template [[host_name("kernel_mul_mm_id_q2_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q3_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q4_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q5_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q6_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f16")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f16")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq3_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq2_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq1_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq1_m_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tq2_0_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_tq2_0,   QK_NL, dequantize_tq2_0,   float,  float4x4,  half, half2x4>;

// ============================================================================
// appllama (M5): int8 tensor-op matmul for quantized weights x F32 activations.
// Weights: dequantized per tile and requantized to int8 with one scale per row (over all of K, computed by
// kernel_appl_rowscale); activations: int8 with one scale per token (kernel_appl_quant_act). The int8 product is
// summed over all of K in int32 on the matrix units and scaled once at the end, the form that reaches ~26-29 TOPS on
// the 10-core M5 (int8 peak 32.8) where F16 tiles stay at 8-9 TFLOPS.
// ============================================================================
#ifdef GGML_METAL_HAS_TENSOR

#ifndef APPL_DBG
#define APPL_DBG 0
#endif
#ifndef APPL_I8_NODEQ
#define APPL_I8_NODEQ 0
#endif
#ifndef APPL_DIRECT
#define APPL_DIRECT 1
#endif

template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &)>
kernel void kernel_appl_rowscale(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcA,
        device       float * sw,
        constant     int   & nseg,
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort2 ntg2 [[threads_per_threadgroup]],
        ushort sgi  [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    // one threadgroup per (row, K segment): sw[row*nseg + seg]
    threadgroup float part[32];
    const ushort ntg = ntg2.x;
    const int K = args.ne00, row = tg.x, seg = tg.y, L = K / nseg;
    device const block_q * rp = (device const block_q *)(srcA + args.nb01 * row);
    float mx = 0.0f;
    for (int c = seg*L/16 + tid; c < (seg+1)*L/16; c += ntg) {
        float4x4 v;
        dequantize_func(rp + c / nl, c % nl, v);
        for (short r = 0; r < 4; r++) mx = max(mx, max(max(fabs(v[r][0]), fabs(v[r][1])), max(fabs(v[r][2]), fabs(v[r][3]))));
    }
    mx = simd_max(mx);
    if (lane == 0) part[sgi] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0) {
        float v = lane < (ntg + 31) / 32 ? part[lane] : 0.0f;
        v = simd_max(v);
        if (lane == 0) sw[row*nseg + seg] = v > 0.0f ? v / 127.0f : 1.0f;
    }
}

// one threadgroup per (padded token row, K segment): int8 codes and sb[n*nseg + seg]
kernel void kernel_appl_quant_act(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcB,
        device     int8_t * bq,
        device      float * sb,
        constant      int & nseg,
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort2 ntg2 [[threads_per_threadgroup]],
        ushort sgi  [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    threadgroup float shared_scale;
    const ushort ntg = ntg2.x;
    const int K = args.ne00, N = args.ne1, n = tg.x, seg = tg.y, L = K / nseg, k0 = seg*L;
    device int8_t * out = bq + (size_t) n * K;
    if (n >= N) {
        for (int k = k0 + tid*4; k < k0 + L; k += ntg*4) *((device char4 *)(out + k)) = char4(0);
        if (tid == 0) sb[n*nseg + seg] = 0.0f;
        return;
    }
    device const float * x = (device const float *)(srcB + args.nb11 * n);
    float mx = 0.0f;
    for (int k = k0 + tid*4; k < k0 + L; k += ntg*4) { float4 v = *((device const float4 *)(x + k)); mx = max(mx, max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)))); }
    mx = simd_max(mx);
    if (lane == 0) part[sgi] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float v = 0.0f;
        for (short i = 0; i < (ntg + 31) / 32; i++) v = max(v, part[i]);
        shared_scale = v > 0.0f ? v / 127.0f : 1.0f;
        sb[n*nseg + seg] = shared_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = 1.0f / shared_scale;
    for (int k = k0 + tid*4; k < k0 + L; k += ntg*4) {
        float4 v = *((device const float4 *)(x + k)) * inv;
        *((device char4 *)(out + k)) = char4(clamp(rint(v), -127.0f, 127.0f));
    }
}

// tile: NRB=128 tokens x NRA=64 weight rows, K stepped by KS; K split into nseg segments, each summed in int32 on the
// matrix units and added in float with its own weight-row and token scales
template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &)>
kernel void kernel_appl_mul_mm_i8(
        constant ggml_metal_kargs_mul_mm & args,
        device const char  * srcA,
        device const int8_t * bq,
        device const float * sw,
        device const float * sb,
        device       char  * dst,
        constant       int & nseg,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int NRB = 128, NRA = 64, KS = 128, NSG = 4;
    const int K = args.ne00, M = args.ne0, N = args.ne1, L = K / nseg;
    const int Npad = (N + NRB - 1) / NRB * NRB;
    const int ra = tgpig.y * NRA, rb = tgpig.x * NRB;
    threadgroup int8_t * sa  = (threadgroup int8_t *) shmem;            // [NRA][KS]
    threadgroup float  * isw = (threadgroup float *)(shmem + NRA*KS);   // [NRA] inverse row scales of the segment
    threadgroup float  * tsw = isw + NRA;                               // [NRA] row scales of the segment
    threadgroup float  * tsb = tsw + NRA;                               // [NRB] token scales of the segment

    auto tA = tensor(sa, dextents<int32_t, 2>(KS, NRA));
    auto tB = tensor((device int8_t *) bq, dextents<int32_t, 2>(K, Npad));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(NRB, NRA, KS, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<NSG>> mm;
    auto sB0 = tB.slice<KS, NRB>(0, rb);
    auto cT  = mm.get_destination_cooperative_tensor<decltype(sB0), decltype(tA), int32_t>();
    // float sums per element of cT, in this thread's registers (a float cooperative tensor need not share cT's layout)
    constexpr int CAP = 256;
    float acc[CAP];
    for (int e = 0; e < CAP; e++) acc[e] = 0.0f;

    for (int seg = 0; seg < nseg; seg++) {
        if (tiitg < NRA) { const float w = sw[(ra + tiitg)*nseg + seg]; tsw[tiitg] = w; isw[tiitg] = 1.0f / w; }
        for (int t = tiitg; t < NRB; t += NSG*32) tsb[t] = sb[(rb + t)*nseg + seg];
        for (ushort e = 0; e < cT.get_capacity(); e++) if (cT.is_valid_element(e)) cT[e] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k0 = seg*L; k0 < (seg+1)*L; k0 += KS) {
            for (int w = tiitg; w < NRA * (KS/16); w += NSG*32) {
                const int row = w / (KS/16), kc = w % (KS/16);
                const int kpos = k0 + kc*16;
                device const block_q * rp = (device const block_q *)(srcA + args.nb01 * (ra + row));
                float4x4 v = float4x4(0.5f);
                if (APPL_I8_NODEQ == 0) dequantize_func(rp + kpos / (16*nl), (kpos/16) % nl, v);
                const float s = isw[row];
                threadgroup char4 * d4 = (threadgroup char4 *)(sa + row*KS + kc*16);
                FOR_UNROLL (short r = 0; r < 4; r++) d4[r] = char4(clamp(rint(v[r] * s), -127.0f, 127.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sB = tB.slice<KS, NRB>(k0, rb);
            mm.run(sB, tA, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (ushort e = 0; e < cT.get_capacity() && e < CAP; e++) {
            if (!cT.is_valid_element(e)) continue;
            auto i = cT.get_multidimensional_index(e);
            acc[e] += (float) cT[e] * tsw[i[0]] * tsb[i[1]];
            if (APPL_DBG == 1) acc[e] = (float) cT[e];
            if (APPL_DBG == 2) acc[e] = tsw[i[0]] * 1000.0f;
            if (APPL_DBG == 3) acc[e] = tsb[i[1]] * 1000.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float * D = (device float *) dst;
    for (ushort e = 0; e < cT.get_capacity() && e < CAP; e++) {
        if (!cT.is_valid_element(e)) continue;
        auto i = cT.get_multidimensional_index(e);
        const int m = ra + i[0], n = rb + i[1];
        if (n < N && m < M) D[(size_t) n * M + m] = APPL_DIRECT && nseg == 1 ? (float) cT[e] * sw[m] * sb[n] : acc[e];
    }

}

#define APPL_I8(T, BLOCK, NL, DEQ) \
template [[host_name("kernel_appl_rowscale_" #T)]] kernel void kernel_appl_rowscale<BLOCK, NL, DEQ>( \
    constant ggml_metal_kargs_mul_mm &, device const char *, device float *, constant int &, uint2, ushort, ushort2, ushort, ushort); \
template [[host_name("kernel_appl_mul_mm_i8_" #T)]] kernel void kernel_appl_mul_mm_i8<BLOCK, NL, DEQ>( \
    constant ggml_metal_kargs_mul_mm &, device const char *, device const int8_t *, device const float *, device const float *, device char *, constant int &, threadgroup char *, uint3, ushort);

APPL_I8(iq2_xxs, block_iq2_xxs, QK_NL, dequantize_iq2_xxs)
APPL_I8(iq2_xs,  block_iq2_xs,  QK_NL, dequantize_iq2_xs)
APPL_I8(iq2_s,   block_iq2_s,   QK_NL, dequantize_iq2_s)
APPL_I8(iq3_xxs, block_iq3_xxs, QK_NL, dequantize_iq3_xxs)
APPL_I8(iq3_s,   block_iq3_s,   QK_NL, dequantize_iq3_s)
APPL_I8(iq1_s,   block_iq1_s,   QK_NL, dequantize_iq1_s)
APPL_I8(iq1_m,   block_iq1_m,   QK_NL, dequantize_iq1_m)
APPL_I8(iq4_xs,  block_iq4_xs,  QK_NL, dequantize_iq4_xs)
APPL_I8(q2_K,    block_q2_K,    QK_NL, dequantize_q2_K)
APPL_I8(q4_K,    block_q4_K,    QK_NL, dequantize_q4_K)
APPL_I8(q8_0,    block_q8_0,    2,     dequantize_q8_0)


// APPL_TH_DEQ begin (generated by appllama/tools/gen_dequant_as.py)
static inline uchar2 get_scale_min_k4_just2_th(int j, int k, thread const uchar * q) {
    return j < 4 ? uchar2{uchar(q[j+0+k] & 63), uchar(q[j+4+k] & 63)}
                 : uchar2{uchar((q[j+4+k] & 0xF) | ((q[j-4+k] & 0xc0) >> 2)), uchar((q[j+4+k] >> 4) | ((q[j-0+k] & 0xc0) >> 2))};
}

template <typename type4x4>
void dequantize_q8_0_th(thread const block_q8_0 *xb, short il, thread type4x4 & reg) {
    thread const int8_t * qs = xb->qs + 16*il;
    const float d = xb->d;

    float4x4 reg_f;

    for (int i = 0; i < 4; ++i) {
        reg_f[i] = float4(qs[4*i], qs[4*i + 1], qs[4*i + 2], qs[4*i + 3]) * d;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_q2_K_th(thread const block_q2_K *xb, short il, thread type4x4 & reg) {
    const float d = xb->d;
    const float min = xb->dmin;
    thread const uint8_t * q = (thread const uint8_t *)xb->qs;
    float dl, ml;
    uint8_t sc = xb->scales[il];

    q = q + 32*(il/8) + 16*(il&1);
    il = (il/2)%4;

    half  coef = il>1 ? (il>2 ? 1/64.h : 1/16.h) : (il>0 ? 1/4.h : 1.h);
    uchar mask = il>1 ? (il>2 ? 192    : 48)     : (il>0 ? 12    : 3);
    dl = d * (sc & 0xF) * coef, ml = min * (sc >> 4);
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = dl * (q[i] & mask) - ml;
    }
}

template <typename type4x4>
void dequantize_q3_K_th(thread const block_q3_K *xb, short il, thread type4x4 & reg) {
    const half d_all = xb->d;
    thread const uint8_t * q = (thread const uint8_t *)xb->qs;
    thread const uint8_t * h = (thread const uint8_t *)xb->hmask;
    thread const int8_t * scales = (thread const int8_t *)xb->scales;

    q = q + 32 * (il/8) + 16 * (il&1);
    h = h + 16 * (il&1);
    uint8_t m = 1 << (il/2);
    uint16_t kmask1 = (il/4)>1 ? ((il/4)>2 ? 192 : 48) : \
                                 ((il/4)>0 ? 12  : 3);
    uint16_t kmask2 = il/8 ? 0xF0 : 0x0F;
    uint16_t scale_2 = scales[il%8], scale_1 = scales[8 + il%4];
    int16_t  dl_int = (il/4)&1 ? (scale_2&kmask2) | ((scale_1&kmask1) << 2)
                               : (scale_2&kmask2) | ((scale_1&kmask1) << 4);
    float dl = il<8 ? d_all * (dl_int - 32.f) : d_all * (dl_int / 16.f - 32.f);
    const float ml = 4.f * dl;

    il = (il/2) & 3;
    const half    coef = il>1 ? (il>2 ? 1/64.h : 1/16.h) : (il>0 ? 1/4.h : 1.h);
    const uint8_t mask = il>1 ? (il>2 ? 192    : 48)     : (il>0 ? 12    : 3);
    dl *= coef;

    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = dl * (q[i] & mask) - (h[i] & m ? 0 : ml);
    }
}

template <typename type4x4>
void dequantize_q4_K_th(thread const block_q4_K * xb, short il, thread type4x4 & reg) {
    thread const uchar * q = xb->qs;

    short is = (il/4) * 2;
    q = q + (il/4) * 32 + 16 * (il&1);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2_th(is, il/2, xb->scales);
    const float d   = il < 2 ? xb->d : xb->d / 16.h;
    const float min = xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];

    const ushort mask = il < 2 ? 0x0F : 0xF0;
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = dl * (q[i] & mask) - ml;
    }
}

template <typename type4x4>
void dequantize_q5_K_th(thread const block_q5_K *xb, short il, thread type4x4 & reg) {
    thread const uint8_t * q  = xb->qs;
    thread const uint8_t * qh = xb->qh;

    short is = (il/4) * 2;
    q  = q + 32 * (il/4) + 16 * (il&1);
    qh = qh + 16 * (il&1);
    uint8_t ul = 1 << (il/2);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2_th(is, il/2, xb->scales);
    const float d = il < 2 ? xb->d : xb->d / 16.f;
    const float min = xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];

    const ushort mask  = il<2 ? 0x0F : 0xF0;
    const float qh_val = il<2 ? 16.f : 256.f;
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = dl * ((q[i] & mask) + (qh[i] & ul ? qh_val : 0)) - ml;
    }
}

template <typename type4x4>
void dequantize_q6_K_th(thread const block_q6_K *xb, short il, thread type4x4 & reg) {
    const half d_all = xb->d;
    thread const uint16_t * ql = (thread const uint16_t *)xb->ql;
    thread const uint16_t * qh = (thread const uint16_t *)xb->qh;
    thread const int8_t * scales = (thread const int8_t *)xb->scales;

    ql = ql + 32*(il/8) + 16*((il/2)&1) + 8*(il&1);
    qh = qh + 16*(il/8) + 8*(il&1);
    float sc = scales[(il%2) + 2 * ((il/2))];
    il = (il/2) & 3;

    const uint32_t kmask1 = il>1 ? (il>2 ? 0xC0C0C0C0 : 0x30303030) : (il>0 ? 0x0C0C0C0C : 0x03030303);
    const uint32_t kmask2 = il>1 ? 0xF0F0F0F0                       : 0x0F0F0F0F;
    const float ml = d_all * sc * 32.f;
    const float dl0 = d_all * sc;
    const float dl1 = dl0 / 256.f;
    const float dl2 = dl0 / (256.f * 256.f);
    const float dl3 = dl0 / (256.f * 256.f * 256.f);
    const uint8_t shr_h = il>2 ? 2 : 0;
    const uint8_t shl_h = il>1 ? 0 : (il>0 ? 2 : 4);
    const uint8_t shr_l = il>1 ? 4 : 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t  low = (ql[2*i] | (uint32_t)(ql[2*i+1] << 16)) & kmask2;
        const uint32_t high = (qh[2*i] | (uint32_t)(qh[2*i+1] << 16)) & kmask1;
        const uint32_t q = ((high << shl_h) >> shr_h) | (low >> shr_l);
        reg[i][0] = dl0 *  ((half)(q & 0xFF))       - ml;
        reg[i][1] = dl1 * ((float)(q & 0xFF00))     - ml;
        reg[i][2] = dl2 * ((float)(q & 0xFF0000))   - ml;
        reg[i][3] = dl3 * ((float)(q & 0xFF000000)) - ml;
    }
}

template <typename type4x4>
void dequantize_iq2_xxs_th(thread const block_iq2_xxs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    // each block of 32 needs 2 uint32_t's for the quants & scale, so 4 uint16_t's.
    thread const uint16_t * q2 = xb->qs + 4*ib32;
    const uint32_t aux32_g = q2[0] | (q2[1] << 16);
    const uint32_t aux32_s = q2[2] | (q2[3] << 16);
    thread const uint8_t * aux8 = (thread const uint8_t *)&aux32_g;
    const float dl = d * (0.5f + (aux32_s >> 28)) * 0.25f;
    constant uint8_t * grid = (constant uint8_t *)(iq2xxs_grid + aux8[2*il+0]);
    uint8_t signs = ksigns_iq2xs[(aux32_s >> 14*il) & 127];
    for (int i = 0; i < 8; ++i) {
        reg[i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
    }
    grid = (constant uint8_t *)(iq2xxs_grid + aux8[2*il+1]);
    signs = ksigns_iq2xs[(aux32_s >> (14*il+7)) & 127];
    for (int i = 0; i < 8; ++i) {
        reg[2+i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
    }
}

template <typename type4x4>
void dequantize_iq2_xs_th(thread const block_iq2_xs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    thread const uint16_t * q2 = xb->qs + 4*ib32;
    const float dl = d * (0.5f + ((xb->scales[ib32] >> 4*il) & 0xf)) * 0.25f;
    constant uint8_t * grid = (constant uint8_t *)(iq2xs_grid + (q2[2*il+0] & 511));
    uint8_t signs = ksigns_iq2xs[q2[2*il+0] >> 9];
    for (int i = 0; i < 8; ++i) {
        reg[i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
    }
    grid = (constant uint8_t *)(iq2xs_grid + (q2[2*il+1] & 511));
    signs = ksigns_iq2xs[q2[2*il+1] >> 9];
    for (int i = 0; i < 8; ++i) {
        reg[2+i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
    }
}

template <typename type4x4>
void dequantize_iq3_xxs_th(thread const block_iq3_xxs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    thread const uint8_t * q3 = xb->qs + 8*ib32;
    thread const uint16_t * gas = (thread const uint16_t *)(xb->qs + QK_K/4) + 2*ib32;
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float dl = d * (0.5f + (aux32 >> 28)) * 0.5f;
    constant uint8_t * grid1 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+0]);
    constant uint8_t * grid2 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+1]);
    uint8_t signs = ksigns_iq2xs[(aux32 >> 14*il) & 127];
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = dl * grid1[i] * (signs & kmask_iq2xs[i+0] ? -1.f : 1.f);
        reg[1][i] = dl * grid2[i] * (signs & kmask_iq2xs[i+4] ? -1.f : 1.f);
    }
    grid1 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+2]);
    grid2 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+3]);
    signs = ksigns_iq2xs[(aux32 >> (14*il+7)) & 127];
    for (int i = 0; i < 4; ++i) {
        reg[2][i] = dl * grid1[i] * (signs & kmask_iq2xs[i+0] ? -1.f : 1.f);
        reg[3][i] = dl * grid2[i] * (signs & kmask_iq2xs[i+4] ? -1.f : 1.f);
    }
}

template <typename type4x4>
void dequantize_iq3_s_th(thread const block_iq3_s * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    thread const uint8_t * qs = xb->qs + 8*ib32;
    thread const uint8_t * signs = xb->signs + 4*ib32 + 2*il;
    const uint8_t qh = xb->qh[ib32] >> 4*il;
    const float dl = d * (1 + 2*((xb->scales[ib32/2] >> 4*(ib32%2)) & 0xf));
    constant uint8_t * grid1 = (constant uint8_t *)(iq3s_grid + (qs[4*il+0] | ((qh << 8) & 256)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq3s_grid + (qs[4*il+1] | ((qh << 7) & 256)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = dl * grid1[i] * select(1, -1, signs[0] & kmask_iq2xs[i+0]);
        reg[1][i] = dl * grid2[i] * select(1, -1, signs[0] & kmask_iq2xs[i+4]);
    }
    grid1 = (constant uint8_t *)(iq3s_grid + (qs[4*il+2] | ((qh << 6) & 256)));
    grid2 = (constant uint8_t *)(iq3s_grid + (qs[4*il+3] | ((qh << 5) & 256)));
    for (int i = 0; i < 4; ++i) {
        reg[2][i] = dl * grid1[i] * select(1, -1, signs[1] & kmask_iq2xs[i+0]);
        reg[3][i] = dl * grid2[i] * select(1, -1, signs[1] & kmask_iq2xs[i+4]);
    }
}

template <typename type4x4>
void dequantize_iq2_s_th(thread const block_iq2_s * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    thread const uint8_t * qs = xb->qs + 4*ib32 + 2*il;
    thread const uint8_t * signs = qs + QK_K/8;
    const uint8_t qh = xb->qh[ib32] >> 4*il;
    const float dl = d * (0.5f + ((xb->scales[ib32] >> 4*il) & 0xf)) * 0.25f;
    constant uint8_t * grid1 = (constant uint8_t *)(iq2s_grid + (qs[0] | ((qh << 8) & 0x300)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq2s_grid + (qs[1] | ((qh << 6) & 0x300)));
    for (int i = 0; i < 8; ++i) {
        reg[i/4+0][i%4] = dl * grid1[i] * select(1, -1, signs[0] & kmask_iq2xs[i]);
        reg[i/4+2][i%4] = dl * grid2[i] * select(1, -1, signs[1] & kmask_iq2xs[i]);
    }
}

template <typename type4x4>
void dequantize_iq1_s_th(thread const block_iq1_s * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    const float d = xb->d;
    thread const uint8_t  * qs = xb->qs + 4*ib32 + 2*il;
    thread const uint16_t * qh = xb->qh;
    const float dl = d * (2*((qh[ib32] >> 12) & 7) + 1);
    const float ml = dl * (qh[ib32] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA);
    const uint16_t h = qh[ib32] >> 6*il;
    constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((h << 8) & 0x700)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((h << 5) & 0x700)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = dl * (grid1[i] & 0xf) + ml;
        reg[1][i] = dl * (grid1[i] >>  4) + ml;
        reg[2][i] = dl * (grid2[i] & 0xf) + ml;
        reg[3][i] = dl * (grid2[i] >>  4) + ml;
    }
}

template <typename type4x4>
void dequantize_iq1_m_th(thread const block_iq1_m * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    thread const uint16_t * sc = (thread const uint16_t *)xb->scales;

    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = scale.f16;

    thread const uint8_t * qs = xb->qs + 4*ib32 + 2*il;
    thread const uint8_t * qh = xb->qh + 2*ib32 + il;

    const float dl  = d * (2*((sc[ib32/2] >> (6*(ib32%2)+3*il)) & 7) + 1);
    const float ml1 = dl * (qh[0] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
    const float ml2 = dl * (qh[0] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
    constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 4) & 0x700)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = dl * (grid1[i] & 0xf) + ml1;
        reg[1][i] = dl * (grid1[i] >>  4) + ml1;
        reg[2][i] = dl * (grid2[i] & 0xf) + ml2;
        reg[3][i] = dl * (grid2[i] >>  4) + ml2;
    }
}

template <typename type4x4>
void dequantize_iq4_xs_th(thread const block_iq4_xs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    thread const uint32_t * q4 = (thread const uint32_t *)xb->qs + 4*ib32;
    const int ls = ((xb->scales_l[ib32/2] >> 4*(ib32%2)) & 0xf) | (((xb->scales_h >> 2*ib32) & 3) << 4);
    const float d = (float)xb->d * (ls - 32);
    uint32_t aux32;
    thread const uint8_t * q8 = (thread const uint8_t *)&aux32;
    for (int i = 0; i < 4; ++i) {
        aux32 = (q4[i] >> 4*il) & 0x0f0f0f0f;
        reg[i][0] = d * kvalues_iq4nl_f[q8[0]];
        reg[i][1] = d * kvalues_iq4nl_f[q8[1]];
        reg[i][2] = d * kvalues_iq4nl_f[q8[2]];
        reg[i][3] = d * kvalues_iq4nl_f[q8[3]];
    }
}
// APPL_TH_DEQ end

#ifndef APPL_SG16_LD
#define APPL_SG16_LD 32
#endif
// the tokens of a few-token product as half [16][K], rows past N zero (the matrix units take half at full rate, f32 at a quarter)
kernel void kernel_appl_act16(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcB,
        device       half * xh,
        uint2 tg  [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int K = args.ne00, N = args.ne1, n = tg.y;
    const int k = (tg.x*256 + tid)*4;
    if (k >= K) return;
    half4 v = half4(0.0h);
    if (n < N) v = half4(*((device const float4 *)(srcB + args.nb11 * n + k*sizeof(float))));
    *((device half4 *)(xh + (size_t) n*K + k)) = v;
}

// appllama (M5) few-token product, v2: every simdgroup works alone on 32 weight rows (no threadgroup barrier). Per
// 32-input step, lane l dequantizes row l's 32 weights into the simdgroup's stage (two alternating stages), and the
// simdgroup runs a 16-token matmul2d on the matrix units with the tokens read straight from src1 (f32).
template<int NSG, int NR, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &)>
kernel void kernel_appl_sg16(
        constant ggml_metal_kargs_mul_mm & args,
        device const char  * srcA,
        device const half  * xh,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int R = 16*NR, C = 32, KS = 32, LD = APPL_SG16_LD;   // R tokens (16 per NR)   // LD: stage row stride (halves), off the 64-byte bank period
    const int K = args.ne00, M = args.ne0, N = args.ne1;
    // NSG simdgroups share the 32 rows and split K; their sums meet in threadgroup memory at the end
    const int c0 = tgpig.x*C;
    threadgroup half * st = (threadgroup half *) shmem + sgitg*2*C*LD;

    auto in = tensor((device half *) xh, dextents<int32_t, 2>(K, R), array<int32_t, 2>({1, K}));   // [16][K], zero rows past N
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> s0(st,          dextents<int32_t, 2>(KS, C), array<int32_t, 2>({1, LD}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> s1(st + C*LD,   dextents<int32_t, 2>(KS, C), array<int32_t, 2>({1, LD}));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(R, C, KS, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = in.template slice<KS, R>(0, 0);
    auto b0 = s0.template slice<KS, C>(0, 0);
    auto b1 = s1.template slice<KS, C>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (ushort e = 0; e < acc.get_capacity(); e++) acc[e] = 0.0f;

    device const block_q * rp = (device const block_q *)(srcA + args.nb01 * min(c0 + (int) lane, M - 1));
    const int nsteps = K / KS;
    for (int s = sgitg*nsteps/NSG; s < (sgitg + 1)*nsteps/NSG; s++) {
        threadgroup half * buf = st + (s & 1)*C*LD + lane*LD;
        float4x4 v;
        dequantize_func(rp + (2*s)/nl, (2*s) % nl, v);
        FOR_UNROLL (short r = 0; r < 4; r++) ((threadgroup half4 *) buf)[r] = half4(v[r]);
        dequantize_func(rp + (2*s + 1)/nl, (2*s + 1) % nl, v);
        FOR_UNROLL (short r = 0; r < 4; r++) ((threadgroup half4 *) buf)[4 + r] = half4(v[r]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto a = in.template slice<KS, R>(s*KS, 0);
        if (s & 1) op.run(a, b1, acc); else op.run(a, b0, acc);
    }

    threadgroup float * red = (threadgroup float *) shmem;
    constexpr int CAPN = 16*NR;   // elements per lane of an R x 32 float destination
    if (NSG > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) for (ushort e = 0; e < acc.get_capacity() && e < CAPN; e++) red[((sgitg - 1)*CAPN + e)*32 + lane] = acc[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) return;
        for (int g = 0; g < NSG - 1; g++) for (ushort e = 0; e < acc.get_capacity() && e < CAPN; e++) acc[e] += red[(g*CAPN + e)*32 + lane];
    }
    device float * D = (device float *) dst;
    for (ushort e = 0; e < acc.get_capacity(); e++) {
        if (!acc.is_valid_element(e)) continue;
        auto i = acc.get_multidimensional_index(e);
        const int m = c0 + i[0], n = i[1];
        if (n < N && m < M) D[(size_t) n * M + m] = acc[e];
    }
}

template<int NSG, int NR, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &)>
kernel void kernel_appl_sx16(
        constant ggml_metal_kargs_mul_mm & args,
        device const char  * srcA,
        device const half  * xh,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int R = 16*NR, C = 32, KS = 32, LD = APPL_SG16_LD;   // R tokens (16 per NR)   // LD: stage row stride (halves), off the 64-byte bank period
    const int K = args.ne00, M = args.ne0, N = args.ne1;
    // NSG simdgroups share the 32 rows and split K; their sums meet in threadgroup memory at the end
    const int c0 = tgpig.x*C;
    threadgroup half * st = (threadgroup half *) shmem + sgitg*2*C*LD;

    auto in = tensor((device half *) xh, dextents<int32_t, 2>(K, R), array<int32_t, 2>({1, K}));   // [16][K], zero rows past N
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> s0(st,          dextents<int32_t, 2>(KS, C), array<int32_t, 2>({1, LD}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> s1(st + C*LD,   dextents<int32_t, 2>(KS, C), array<int32_t, 2>({1, LD}));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(R, C, KS, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = in.template slice<KS, R>(0, 0);
    auto b0 = s0.template slice<KS, C>(0, 0);
    auto b1 = s1.template slice<KS, C>(0, 0);
    // as kernel_appl_t32mx: the destination per step (mode multiply), the sum in registers (no stack in the K loop)
    auto ct = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    constexpr int CAPN = 16*NR;
    float acc[CAPN];
    FOR_UNROLL (short e = 0; e < CAPN; e++) acc[e] = 0.0f;

    device const block_q * rp = (device const block_q *)(srcA + args.nb01 * min(c0 + (int) lane, M - 1));
    const int nsteps = K / KS;
    for (int s = sgitg*nsteps/NSG; s < (sgitg + 1)*nsteps/NSG; s++) {
        threadgroup half * buf = st + (s & 1)*C*LD + lane*LD;
        float4x4 v;
        dequantize_func(rp + (2*s)/nl, (2*s) % nl, v);
        FOR_UNROLL (short r = 0; r < 4; r++) ((threadgroup half4 *) buf)[r] = half4(v[r]);
        dequantize_func(rp + (2*s + 1)/nl, (2*s + 1) % nl, v);
        FOR_UNROLL (short r = 0; r < 4; r++) ((threadgroup half4 *) buf)[4 + r] = half4(v[r]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto a = in.template slice<KS, R>(s*KS, 0);
        if (s & 1) op.run(a, b1, ct); else op.run(a, b0, ct);
        FOR_UNROLL (short e = 0; e < CAPN; e++) if (e < ct.get_capacity()) acc[e] += ct[e];
    }

    threadgroup float * red = (threadgroup float *) shmem;
    if (NSG > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) FOR_UNROLL (short e = 0; e < CAPN; e++) red[((sgitg - 1)*CAPN + e)*32 + lane] = acc[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) return;
        for (int g = 0; g < NSG - 1; g++) FOR_UNROLL (short e = 0; e < CAPN; e++) acc[e] += red[(g*CAPN + e)*32 + lane];
    }
    device float * D = (device float *) dst;
    FOR_UNROLL (short e = 0; e < CAPN; e++) {
        if (e >= ct.get_capacity() || !ct.is_valid_element(e)) continue;
        auto i = ct.get_multidimensional_index(e);
        const int m = c0 + i[0], n = i[1];
        if (n < N && m < M) D[(size_t) n * M + m] = acc[e];
    }
}

#define APPL_SG16_V(T, NSG, NR, BLOCK, NL, DEQ) \
template [[host_name("kernel_appl_sg16_" #T "_" #NSG "_r" #NR)]] kernel void kernel_appl_sg16<NSG, NR, BLOCK, NL, DEQ>( \
    constant ggml_metal_kargs_mul_mm &, device const char *, device const half *, device char *, threadgroup char *, uint3, ushort, ushort);
#define APPL_SX16_V(T, NSG, NR, BLOCK, NL, DEQ) \
template [[host_name("kernel_appl_sx16_" #T "_" #NSG "_r" #NR)]] kernel void kernel_appl_sx16<NSG, NR, BLOCK, NL, DEQ>( \
    constant ggml_metal_kargs_mul_mm &, device const char *, device const half *, device char *, threadgroup char *, uint3, ushort, ushort);
#define APPL_SG16(T, BLOCK, NL, DEQ) APPL_SG16_V(T, 4, 1, BLOCK, NL, DEQ) APPL_SG16_V(T, 4, 2, BLOCK, NL, DEQ) APPL_SG16_V(T, 4, 4, BLOCK, NL, DEQ) \
    APPL_SX16_V(T, 4, 1, BLOCK, NL, DEQ) APPL_SX16_V(T, 4, 2, BLOCK, NL, DEQ) APPL_SX16_V(T, 4, 4, BLOCK, NL, DEQ)

APPL_SG16(iq2_xxs, block_iq2_xxs, QK_NL, dequantize_iq2_xxs)
APPL_SG16(iq2_xs,  block_iq2_xs,  QK_NL, dequantize_iq2_xs)
APPL_SG16(iq2_s,   block_iq2_s,   QK_NL, dequantize_iq2_s)
APPL_SG16(iq3_xxs, block_iq3_xxs, QK_NL, dequantize_iq3_xxs)
APPL_SG16(iq3_s,   block_iq3_s,   QK_NL, dequantize_iq3_s)
APPL_SG16(iq1_s,   block_iq1_s,   QK_NL, dequantize_iq1_s)
APPL_SG16(iq1_m,   block_iq1_m,   QK_NL, dequantize_iq1_m)
APPL_SG16(iq4_xs,  block_iq4_xs,  QK_NL, dequantize_iq4_xs)
APPL_SG16(q2_K,    block_q2_K,    QK_NL, dequantize_q2_K)
APPL_SG16(q3_K,    block_q3_K,    QK_NL, dequantize_q3_K)
APPL_SG16(q4_K,    block_q4_K,    QK_NL, dequantize_q4_K)
APPL_SG16(q5_K,    block_q5_K,    QK_NL, dequantize_q5_K)
APPL_SG16(q6_K,    block_q6_K,    QK_NL, dequantize_q6_K)
APPL_SG16(q8_0,    block_q8_0,    2,     dequantize_q8_0)


// v2 for iq2_xxs with its grid and sign tables in threadgroup memory: lane l decodes row l's 32 weights of a step (four
// 8-weight grid entries) - the constant-memory tables serialize when the 32 lanes index them at 32 places
template<int NSG>
kernel void kernel_appl_sg16_iq2_xxs_tab(
        constant ggml_metal_kargs_mul_mm & args,
        device const char  * srcA,
        device const half  * xh,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int R = 16, C = 32, KS = 32, LD = APPL_SG16_LD;   // LD: stage row stride (halves), off the 64-byte bank period
    const int K = args.ne00, M = args.ne0, N = args.ne1;
    const int c0 = tgpig.x*C;
    threadgroup uint64_t * sgr = (threadgroup uint64_t *) shmem;            // 256 grid entries
    threadgroup uint8_t  * ssg = (threadgroup uint8_t *)(sgr + 256);         // 128 sign patterns
    threadgroup half     * st  = (threadgroup half *)(shmem + 256*8 + 128) + sgitg*2*C*LD;
    for (int i = sgitg*32 + lane; i < 256; i += NSG*32) sgr[i] = iq2xxs_grid[i];
    for (int i = sgitg*32 + lane; i < 128; i += NSG*32) ssg[i] = ksigns_iq2xs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto in = tensor((device half *) xh, dextents<int32_t, 2>(K, R), array<int32_t, 2>({1, K}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> s0(st,        dextents<int32_t, 2>(KS, C), array<int32_t, 2>({1, LD}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> s1(st + C*LD, dextents<int32_t, 2>(KS, C), array<int32_t, 2>({1, LD}));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(R, C, KS, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = in.template slice<KS, R>(0, 0);
    auto b0 = s0.template slice<KS, C>(0, 0);
    auto b1 = s1.template slice<KS, C>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (ushort e = 0; e < acc.get_capacity(); e++) acc[e] = 0.0f;

    device const block_iq2_xxs * rb = (device const block_iq2_xxs *)(srcA + args.nb01 * min(c0 + (int) lane, M - 1));
    const int nsteps = K / KS;
    for (int s = sgitg*nsteps/NSG; s < (sgitg + 1)*nsteps/NSG; s++) {
        threadgroup half4 * buf = (threadgroup half4 *)(st + (s & 1)*C*LD + lane*LD);
        device const block_iq2_xxs * xb = rb + s/8;
        device const ushort * q2 = xb->qs + 4*(s % 8);                       // 4 grid indices, then signs and scale (2-byte aligned)
        const uint2 q = uint2(q2[0] | ((uint) q2[1] << 16), q2[2] | ((uint) q2[3] << 16));
        const float d = (float) xb->d * (0.5f + (q.y >> 28)) * 0.25f;
        FOR_UNROLL (short l = 0; l < 4; l++) {
            const uint64_t g = sgr[(q.x >> 8*l) & 0xFF];
            const uint8_t sg = ssg[(q.y >> 7*l) & 127];
            const uchar4 g0 = as_type<uchar4>((uint) g), g1 = as_type<uchar4>((uint)(g >> 32));
            const half4 s0v = select(half4(1.0h), half4(-1.0h), bool4(sg & 1, sg & 2, sg & 4, sg & 8));
            const half4 s1v = select(half4(1.0h), half4(-1.0h), bool4(sg & 16, sg & 32, sg & 64, sg & 128));
            buf[2*l + 0] = (half4)(d * float4(g0)) * s0v;
            buf[2*l + 1] = (half4)(d * float4(g1)) * s1v;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto a = in.template slice<KS, R>(s*KS, 0);
        if (s & 1) op.run(a, b1, acc); else op.run(a, b0, acc);
    }

    threadgroup float * red = (threadgroup float *)(shmem + 256*8 + 128);
    constexpr int CAPN = 16;
    if (NSG > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) for (ushort e = 0; e < acc.get_capacity() && e < CAPN; e++) red[((sgitg - 1)*CAPN + e)*32 + lane] = acc[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) return;
        for (int g = 0; g < NSG - 1; g++) for (ushort e = 0; e < acc.get_capacity() && e < CAPN; e++) acc[e] += red[(g*CAPN + e)*32 + lane];
    }
    device float * D = (device float *) dst;
    for (ushort e = 0; e < acc.get_capacity(); e++) {
        if (!acc.is_valid_element(e)) continue;
        auto i = acc.get_multidimensional_index(e);
        const int m = c0 + i[0], n = i[1];
        if (n < N && m < M) D[(size_t) n * M + m] = acc[e];
    }
}
#define APPL_SG16T(NSG) template [[host_name("kernel_appl_sg16t_iq2_xxs_" #NSG)]] kernel void kernel_appl_sg16_iq2_xxs_tab<NSG>( \
    constant ggml_metal_kargs_mul_mm &, device const char *, device const half *, device char *, threadgroup char *, uint3, ushort, ushort);
APPL_SG16T(2) APPL_SG16T(4) APPL_SG16T(8)


// iq2_xxs few-token product with prefetch: each simdgroup loads the next step's payload (grid indices, signs, scale)
// into registers before it decodes and multiplies this step, so the device-load latency hides behind the matmul (the
// row-strided loads, not the decode arithmetic, were the cost: 273 of 277 us in an isolated ffn_down at 8 tokens).
// NR = 0: an 8-token tile (the matrix units take the same time for 8 and 16 rows, so this only saves the padding);
// 3..8 tokens. ffn_down K=17408 M=5120, 8 tokens: 462 us (mul_mv_mma, simdgroup 8x8 f32) -> 395 us; 16: 460 -> 413.
template<int NSG, int KB, int NR>
kernel void kernel_appl_pf16_iq2_xxs(
        constant ggml_metal_kargs_mul_mm & args,
        device const char  * srcA,
        device const half  * xh,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int R = NR == 0 ? 8 : 16*NR, C = 32, KS = 32, CH = KB/32, RG = 32/CH;
    const int K = args.ne00, M = args.ne0, N = args.ne1;
    const int c0 = tgpig.x*C;
    threadgroup uint64_t * sgr = (threadgroup uint64_t *) shmem;
    threadgroup uint8_t  * ssg = (threadgroup uint8_t *)(sgr + 256);
    threadgroup half     * st  = (threadgroup half *)(shmem + 256*8 + 128) + sgitg*C*KB;
    for (int i = sgitg*32 + lane; i < 256; i += NSG*32) sgr[i] = iq2xxs_grid[i];
    for (int i = sgitg*32 + lane; i < 128; i += NSG*32) ssg[i] = ksigns_iq2xs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto in = tensor((device half *) xh, dextents<int32_t, 2>(K, R), array<int32_t, 2>({1, K}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> sT(st, dextents<int32_t, 2>(KB, C), array<int32_t, 2>({1, KB}));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(R, C, KS, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = in.template slice<KS, R>(0, 0);
    auto b0 = sT.template slice<KS, C>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (ushort e = 0; e < acc.get_capacity(); e++) acc[e] = 0.0f;

    const short ch = lane % CH, rg = lane / CH;
    const int nsteps = K / KB;
    const int sA = sgitg*nsteps/NSG, sB = (sgitg + 1)*nsteps/NSG;
    device const block_iq2_xxs * rows[CH];
    FOR_UNROLL (short i = 0; i < CH; i++) rows[i] = (device const block_iq2_xxs *)(srcA + args.nb01 * min(c0 + rg + RG*i, M - 1));
    uint2 qn[CH]; half dn[CH];
    FOR_UNROLL (short i = 0; i < CH; i++) {
        const int ib32 = sA*CH + ch;
        device const ushort * q2 = rows[i][ib32/8].qs + 4*(ib32 % 8);
        qn[i] = uint2(q2[0] | ((uint) q2[1] << 16), q2[2] | ((uint) q2[3] << 16)); dn[i] = rows[i][ib32/8].d;
    }
    for (int s = sA; s < sB; s++) {
        uint2 qc[CH]; half dc[CH];
        FOR_UNROLL (short i = 0; i < CH; i++) { qc[i] = qn[i]; dc[i] = dn[i]; }
        if (s + 1 < sB) {
            const int ib32 = (s + 1)*CH + ch;
            FOR_UNROLL (short i = 0; i < CH; i++) {
                device const ushort * q2 = rows[i][ib32/8].qs + 4*(ib32 % 8);
                qn[i] = uint2(q2[0] | ((uint) q2[1] << 16), q2[2] | ((uint) q2[3] << 16)); dn[i] = rows[i][ib32/8].d;
            }
        }
        FOR_UNROLL (short i = 0; i < CH; i++) {
            const int row = rg + RG*i;
            const uint2 q = qc[i];
            const float d = (float) dc[i] * (0.5f + (q.y >> 28)) * 0.25f;
            threadgroup half4 * buf = (threadgroup half4 *)(st + row*KB + ch*32);
            FOR_UNROLL (short l = 0; l < 4; l++) {
                const uint64_t g = sgr[(q.x >> 8*l) & 0xFF];
                const uint8_t sg = ssg[(q.y >> 7*l) & 127];
                const uchar4 g0 = as_type<uchar4>((uint) g), g1 = as_type<uchar4>((uint)(g >> 32));
                const half4 s0v = select(half4(1.0h), half4(-1.0h), bool4(sg & 1, sg & 2, sg & 4, sg & 8));
                const half4 s1v = select(half4(1.0h), half4(-1.0h), bool4(sg & 16, sg & 32, sg & 64, sg & 128));
                buf[2*l + 0] = (half4)(d * float4(g0)) * s0v;
                buf[2*l + 1] = (half4)(d * float4(g1)) * s1v;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short j = 0; j < CH; j++) {
            auto a = in.template slice<KS, R>(s*KB + j*KS, 0);
            auto b = sT.template slice<KS, C>(j*KS, 0);
            op.run(a, b, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * red = (threadgroup float *)(shmem + 256*8 + 128);
    constexpr int CAPN = NR == 0 ? 16 : 16*NR;
    if (NSG > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) for (ushort e = 0; e < acc.get_capacity() && e < CAPN; e++) red[((sgitg - 1)*CAPN + e)*32 + lane] = acc[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) return;
        for (int g = 0; g < NSG - 1; g++) for (ushort e = 0; e < acc.get_capacity() && e < CAPN; e++) acc[e] += red[(g*CAPN + e)*32 + lane];
    }
    device float * D = (device float *) dst;
    for (ushort e = 0; e < acc.get_capacity(); e++) {
        if (!acc.is_valid_element(e)) continue;
        auto i = acc.get_multidimensional_index(e);
        const int m = c0 + i[0], n = i[1];
        if (n < N && m < M) D[(size_t) n * M + m] = acc[e];
    }
}
#define APPL_PF16(NSG, KB, NR) template [[host_name("kernel_appl_pf16_iq2_xxs_" #NSG "_" #KB "_r" #NR)]] kernel void kernel_appl_pf16_iq2_xxs<NSG, KB, NR>( \
    constant ggml_metal_kargs_mul_mm &, device const char *, device const half *, device char *, threadgroup char *, uint3, ushort, ushort);
APPL_PF16(4, 32, 0) APPL_PF16(4, 32, 1) APPL_PF16(4, 32, 2) APPL_PF16(4, 32, 4)

// ---------------------------------------------------------------------------------------------------------------------
// appllama T32: iq2_xxs weights rewritten in place into tiles of 32 rows (ggml_metal_kargs_appl_t32), so that lane l of
// a simdgroup reading row l's 32-weight sub-block reads 256 consecutive bytes (isolated ffn_down, 8 tokens: 395 -> 353 us)

// original -> T32, one thread per (row, block); src and dst are different buffers
kernel void kernel_appl_t32_pack_iq2_xxs(
        constant int2 & a,                                // rows, blocks per row
        device const uchar * src,
        device       uchar * dst,
        uint gid [[thread_position_in_grid]]) {
    const int M = a.x, nb = a.y;
    const int row = gid % M, b = gid / M;
    if (b >= nb) return;
    device const uchar * sb = src + ((size_t) row*nb + b)*66;
    device uchar * tb = dst + ((size_t)(row/32)*nb + b)*2112;
    const int l = row % 32;
    FOR_UNROLL (short i = 0; i < 8; i++) *((device uint2 *)(tb + i*256 + l*8)) = uint2(
        sb[2 + i*8 + 0] | (sb[2 + i*8 + 1] << 8) | (sb[2 + i*8 + 2] << 16) | ((uint) sb[2 + i*8 + 3] << 24),
        sb[2 + i*8 + 4] | (sb[2 + i*8 + 5] << 8) | (sb[2 + i*8 + 6] << 16) | ((uint) sb[2 + i*8 + 7] << 24));
    tb[2048 + l*2] = sb[0]; tb[2048 + l*2 + 1] = sb[1];
}

// the sub-block words and scale of (row l of a tile, block b, sub-block ib)
static inline uint2 appl_t32_q(device const uchar * tile, int b, int ib, int l) {
    return *((device const uint2 *)(tile + (size_t) b*2112 + ib*256 + l*8));
}
static inline half appl_t32_d(device const uchar * tile, int b, int l) {
    return *((device const half *)(tile + (size_t) b*2112 + 2048 + l*2));
}

// 1..2 tokens: lane l takes row l of the simdgroup's tile; NSG simdgroups split K and meet in threadgroup memory
template<int NSG, int NT>
kernel void kernel_appl_t32mv_iq2_xxs(
        constant ggml_metal_kargs_appl_t32 & a,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    threadgroup uint64_t * sgr = (threadgroup uint64_t *) shmem;
    threadgroup uint8_t  * ssg = (threadgroup uint8_t *)(sgr + 256);
    threadgroup float    * red = (threadgroup float *)(shmem + 256*8 + 128);
    for (int i = sgitg*32 + lane; i < 256; i += NSG*32) sgr[i] = iq2xxs_grid[i];
    for (int i = sgitg*32 + lane; i < 128; i += NSG*32) ssg[i] = ksigns_iq2xs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar * tile = (device const uchar *) src0 + (size_t) tgpig.x*a.tile_bytes;
    const int nsteps = a.K/32;
    const int sA = sgitg*nsteps/NSG, sB = (sgitg + 1)*nsteps/NSG;
    float sum[NT];
    FOR_UNROLL (short t = 0; t < NT; t++) sum[t] = 0.0f;
    uint2 qn = 0; half dn = 0;
    if (sA < sB) { qn = appl_t32_q(tile, a.b0 + sA/8, sA % 8, lane); dn = appl_t32_d(tile, a.b0 + sA/8, lane); }
    for (int s = sA; s < sB; s++) {
        const uint2 q = qn; const half db = dn;
        if (s + 1 < sB) { qn = appl_t32_q(tile, a.b0 + (s + 1)/8, (s + 1) % 8, lane); dn = appl_t32_d(tile, a.b0 + (s + 1)/8, lane); }
        const float d = (float) db * (0.5f + (q.y >> 28));
        float part[NT];
        FOR_UNROLL (short t = 0; t < NT; t++) part[t] = 0.0f;
        FOR_UNROLL (short l = 0; l < 4; l++) {
            const uint64_t g = sgr[(q.x >> 8*l) & 0xFF];
            const uint8_t sg = ssg[(q.y >> 7*l) & 127];
            const uchar4 g0 = as_type<uchar4>((uint) g), g1 = as_type<uchar4>((uint)(g >> 32));
            const float4 w0 = float4(g0) * select(float4(1.0f), float4(-1.0f), bool4(sg & 1, sg & 2, sg & 4, sg & 8));
            const float4 w1 = float4(g1) * select(float4(1.0f), float4(-1.0f), bool4(sg & 16, sg & 32, sg & 64, sg & 128));
            FOR_UNROLL (short t = 0; t < NT; t++) {
                device const float4 * y = (device const float4 *)(src1 + t*a.nb11) + s*8 + 2*l;
                part[t] += dot(w0, y[0]) + dot(w1, y[1]);
            }
        }
        FOR_UNROLL (short t = 0; t < NT; t++) sum[t] += d * part[t];
    }
    if (NSG > 1) {
        if (sgitg > 0) FOR_UNROLL (short t = 0; t < NT; t++) red[((sgitg - 1)*NT + t)*32 + lane] = sum[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) return;
        for (int g = 0; g < NSG - 1; g++) FOR_UNROLL (short t = 0; t < NT; t++) sum[t] += red[(g*NT + t)*32 + lane];
    }
    const int row = tgpig.x*32 + lane;
    if (row < a.M) FOR_UNROLL (short t = 0; t < NT; t++) if (t < a.N) ((device float *)(dst + t*a.nb1))[row] = sum[t] * 0.25f;
}
#define APPL_T32MV(NSG, NT) template [[host_name("kernel_appl_t32mv_iq2_xxs_" #NSG "_" #NT)]] kernel void kernel_appl_t32mv_iq2_xxs<NSG, NT>( \
    constant ggml_metal_kargs_appl_t32 &, device const char *, device const char *, device char *, threadgroup char *, uint3, ushort, ushort);
APPL_T32MV(2, 1) APPL_T32MV(4, 1) APPL_T32MV(8, 1) APPL_T32MV(2, 2) APPL_T32MV(4, 2) APPL_T32MV(8, 2)

// 3..64 tokens on the matrix units, as kernel_appl_pf16_iq2_xxs (same arithmetic and K split, so the same results)
template<int NSG, int NR>
kernel void kernel_appl_t32mm_iq2_xxs(
        constant ggml_metal_kargs_appl_t32 & a,
        device const char  * srcA,
        device const half  * xh,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int R = NR == 0 ? 8 : 16*NR, C = 32, KS = 32;
    const int K = a.K, M = a.M, N = a.N;
    const int c0 = tgpig.x*C;
    threadgroup uint64_t * sgr = (threadgroup uint64_t *) shmem;
    threadgroup uint8_t  * ssg = (threadgroup uint8_t *)(sgr + 256);
    threadgroup half     * st  = (threadgroup half *)(shmem + 256*8 + 128) + sgitg*C*KS;
    for (int i = sgitg*32 + lane; i < 256; i += NSG*32) sgr[i] = iq2xxs_grid[i];
    for (int i = sgitg*32 + lane; i < 128; i += NSG*32) ssg[i] = ksigns_iq2xs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto in = tensor((device half *) xh, dextents<int32_t, 2>(K, R), array<int32_t, 2>({1, K}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> sT(st, dextents<int32_t, 2>(KS, C), array<int32_t, 2>({1, KS}));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(R, C, KS, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = in.template slice<KS, R>(0, 0);
    auto b0 = sT.template slice<KS, C>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (ushort e = 0; e < acc.get_capacity(); e++) acc[e] = 0.0f;

    device const uchar * tile = (device const uchar *) srcA + (size_t) tgpig.x*a.tile_bytes;
    const int nsteps = K / KS;
    const int sA = sgitg*nsteps/NSG, sB = (sgitg + 1)*nsteps/NSG;
    uint2 qn = 0; half dn = 0;
    if (sA < sB) { qn = appl_t32_q(tile, a.b0 + sA/8, sA % 8, lane); dn = appl_t32_d(tile, a.b0 + sA/8, lane); }
    for (int s = sA; s < sB; s++) {
        const uint2 q = qn; const half dc = dn;
        if (s + 1 < sB) { qn = appl_t32_q(tile, a.b0 + (s + 1)/8, (s + 1) % 8, lane); dn = appl_t32_d(tile, a.b0 + (s + 1)/8, lane); }
        const float d = (float) dc * (0.5f + (q.y >> 28)) * 0.25f;
        threadgroup half4 * buf = (threadgroup half4 *)(st + lane*KS);
        FOR_UNROLL (short l = 0; l < 4; l++) {
            const uint64_t g = sgr[(q.x >> 8*l) & 0xFF];
            const uint8_t sg = ssg[(q.y >> 7*l) & 127];
            const uchar4 g0 = as_type<uchar4>((uint) g), g1 = as_type<uchar4>((uint)(g >> 32));
            const half4 s0v = select(half4(1.0h), half4(-1.0h), bool4(sg & 1, sg & 2, sg & 4, sg & 8));
            const half4 s1v = select(half4(1.0h), half4(-1.0h), bool4(sg & 16, sg & 32, sg & 64, sg & 128));
            buf[2*l + 0] = (half4)(d * float4(g0)) * s0v;
            buf[2*l + 1] = (half4)(d * float4(g1)) * s1v;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto x = in.template slice<KS, R>(s*KS, 0);
        op.run(x, b0, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * red = (threadgroup float *)(shmem + 256*8 + 128);
    constexpr int CAPN = NR == 0 ? 16 : 16*NR;
    if (NSG > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) for (ushort e = 0; e < acc.get_capacity() && e < CAPN; e++) red[((sgitg - 1)*CAPN + e)*32 + lane] = acc[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) return;
        for (int g = 0; g < NSG - 1; g++) for (ushort e = 0; e < acc.get_capacity() && e < CAPN; e++) acc[e] += red[(g*CAPN + e)*32 + lane];
    }
    for (ushort e = 0; e < acc.get_capacity(); e++) {
        if (!acc.is_valid_element(e)) continue;
        auto i = acc.get_multidimensional_index(e);
        const int m = c0 + i[0], n = i[1];
        if (n < N && m < M) ((device float *)(dst + (size_t) n*a.nb1))[m] = acc[e];
    }
}
template<int NSG, int NR>
kernel void kernel_appl_t32mx_iq2_xxs(
        constant ggml_metal_kargs_appl_t32 & a,
        device const char  * srcA,
        device const half  * xh,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int R = NR == 0 ? 8 : 16*NR, C = 32, KS = 32;
    const int K = a.K, M = a.M, N = a.N;
    const int c0 = tgpig.x*C;
    threadgroup uint64_t * sgr = (threadgroup uint64_t *) shmem;
    threadgroup uint8_t  * ssg = (threadgroup uint8_t *)(sgr + 256);
    threadgroup half     * st  = (threadgroup half *)(shmem + 256*8 + 128) + sgitg*C*KS;
    for (int i = sgitg*32 + lane; i < 256; i += NSG*32) sgr[i] = iq2xxs_grid[i];
    for (int i = sgitg*32 + lane; i < 128; i += NSG*32) ssg[i] = ksigns_iq2xs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto in = tensor((device half *) xh, dextents<int32_t, 2>(K, R), array<int32_t, 2>({1, K}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> sT(st, dextents<int32_t, 2>(KS, C), array<int32_t, 2>({1, KS}));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(R, C, KS, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = in.template slice<KS, R>(0, 0);
    auto b0 = sT.template slice<KS, C>(0, 0);
    // the matrix units' destination is used once per step (mode multiply) and summed into a plain register array:
    // carried across the loop, the cooperative tensor lived on the stack (16 stores per step at 16 rows, machine code)
    auto ct = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    constexpr int CAPN = NR == 0 ? 16 : 16*NR;
    float acc[CAPN];
    FOR_UNROLL (short e = 0; e < CAPN; e++) acc[e] = 0.0f;

    device const uchar * tile = (device const uchar *) srcA + (size_t) tgpig.x*a.tile_bytes;
    const int nsteps = K / KS;
    const int sA = sgitg*nsteps/NSG, sB = (sgitg + 1)*nsteps/NSG;
    uint2 qn = 0; half dn = 0;
    if (sA < sB) { qn = appl_t32_q(tile, a.b0 + sA/8, sA % 8, lane); dn = appl_t32_d(tile, a.b0 + sA/8, lane); }
    for (int s = sA; s < sB; s++) {
        const uint2 q = qn; const half dc = dn;
        if (s + 1 < sB) { qn = appl_t32_q(tile, a.b0 + (s + 1)/8, (s + 1) % 8, lane); dn = appl_t32_d(tile, a.b0 + (s + 1)/8, lane); }
        const float d = (float) dc * (0.5f + (q.y >> 28)) * 0.25f;
        threadgroup half4 * buf = (threadgroup half4 *)(st + lane*KS);
        FOR_UNROLL (short l = 0; l < 4; l++) {
            const uint64_t g = sgr[(q.x >> 8*l) & 0xFF];
            const uint8_t sg = ssg[(q.y >> 7*l) & 127];
            const uchar4 g0 = as_type<uchar4>((uint) g), g1 = as_type<uchar4>((uint)(g >> 32));
            const half4 s0v = select(half4(1.0h), half4(-1.0h), bool4(sg & 1, sg & 2, sg & 4, sg & 8));
            const half4 s1v = select(half4(1.0h), half4(-1.0h), bool4(sg & 16, sg & 32, sg & 64, sg & 128));
            buf[2*l + 0] = (half4)(d * float4(g0)) * s0v;
            buf[2*l + 1] = (half4)(d * float4(g1)) * s1v;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto x = in.template slice<KS, R>(s*KS, 0);
        op.run(x, b0, ct);
        FOR_UNROLL (short e = 0; e < CAPN; e++) if (e < ct.get_capacity()) acc[e] += ct[e];
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * red = (threadgroup float *)(shmem + 256*8 + 128);
    if (NSG > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) FOR_UNROLL (short e = 0; e < CAPN; e++) red[((sgitg - 1)*CAPN + e)*32 + lane] = acc[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) return;
        for (int g = 0; g < NSG - 1; g++) FOR_UNROLL (short e = 0; e < CAPN; e++) acc[e] += red[(g*CAPN + e)*32 + lane];
    }
    FOR_UNROLL (short e = 0; e < CAPN; e++) {
        if (e >= ct.get_capacity() || !ct.is_valid_element(e)) continue;
        auto i = ct.get_multidimensional_index(e);
        const int m = c0 + i[0], n = i[1];
        if (n < N && m < M) ((device float *)(dst + (size_t) n*a.nb1))[m] = acc[e];
    }
}
// rem5 G4 (12/01): kernel_appl_t32mx with two decode stages per simdgroup, the next step decoded while the matrix units run
template<int NSG, int NR>
kernel void kernel_rem5_t32mo_iq2_xxs(
        constant ggml_metal_kargs_appl_t32 & a,
        device const char  * srcA,
        device const half  * xh,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int R = NR == 0 ? 8 : 16*NR, C = 32, KS = 32;
    const int K = a.K, M = a.M, N = a.N;
    const int c0 = tgpig.x*C;
    threadgroup uint64_t * sgr = (threadgroup uint64_t *) shmem;
    threadgroup uint8_t  * ssg = (threadgroup uint8_t *)(sgr + 256);
    threadgroup half     * st  = (threadgroup half *)(shmem + 256*8 + 128) + sgitg*2*C*KS;   // two stages per simdgroup
    for (int i = sgitg*32 + lane; i < 256; i += NSG*32) sgr[i] = iq2xxs_grid[i];
    for (int i = sgitg*32 + lane; i < 128; i += NSG*32) ssg[i] = ksigns_iq2xs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto in = tensor((device half *) xh, dextents<int32_t, 2>(K, R), array<int32_t, 2>({1, K}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> sT(st, dextents<int32_t, 2>(KS, C), array<int32_t, 2>({1, KS}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> sT1(st + C*KS, dextents<int32_t, 2>(KS, C), array<int32_t, 2>({1, KS}));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(R, C, KS, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = in.template slice<KS, R>(0, 0);
    auto b0 = sT.template slice<KS, C>(0, 0);
    // the matrix units' destination is used once per step (mode multiply) and summed into a plain register array:
    // carried across the loop, the cooperative tensor lived on the stack (16 stores per step at 16 rows, machine code)
    auto ct = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    constexpr int CAPN = NR == 0 ? 16 : 16*NR;
    float acc[CAPN];
    FOR_UNROLL (short e = 0; e < CAPN; e++) acc[e] = 0.0f;

    device const uchar * tile = (device const uchar *) srcA + (size_t) tgpig.x*a.tile_bytes;
    const int nsteps = K / KS;
    const int sA = sgitg*nsteps/NSG, sB = (sgitg + 1)*nsteps/NSG;
    // the decode of step s+1 is issued between the matrix units' step s and the read of its result
    auto decode = [&](uint2 q, half dc, threadgroup half * stage) {
        const float d = (float) dc * (0.5f + (q.y >> 28)) * 0.25f;
        threadgroup half4 * buf = (threadgroup half4 *)(stage + lane*KS);
        FOR_UNROLL (short l = 0; l < 4; l++) {
            const uint64_t g = sgr[(q.x >> 8*l) & 0xFF];
            const uint8_t sg = ssg[(q.y >> 7*l) & 127];
            const uchar4 g0 = as_type<uchar4>((uint) g), g1 = as_type<uchar4>((uint)(g >> 32));
            const half4 s0v = select(half4(1.0h), half4(-1.0h), bool4(sg & 1, sg & 2, sg & 4, sg & 8));
            const half4 s1v = select(half4(1.0h), half4(-1.0h), bool4(sg & 16, sg & 32, sg & 64, sg & 128));
            buf[2*l + 0] = (half4)(d * float4(g0)) * s0v;
            buf[2*l + 1] = (half4)(d * float4(g1)) * s1v;
        }
    };
    auto b1 = sT1.template slice<KS, C>(0, 0);
    if (sA < sB) {
        decode(appl_t32_q(tile, a.b0 + sA/8, sA % 8, lane), appl_t32_d(tile, a.b0 + sA/8, lane), st);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int s = sA; s < sB; s++) {
        const bool more = s + 1 < sB;
        uint2 qn = 0; half dn = 0;
        if (more) { qn = appl_t32_q(tile, a.b0 + (s + 1)/8, (s + 1) % 8, lane); dn = appl_t32_d(tile, a.b0 + (s + 1)/8, lane); }
        auto x = in.template slice<KS, R>(s*KS, 0);
        if ((s - sA) & 1) op.run(x, b1, ct); else op.run(x, b0, ct);
        if (more) decode(qn, dn, ((s - sA) & 1) ? st : st + C*KS);
        FOR_UNROLL (short e = 0; e < CAPN; e++) if (e < ct.get_capacity()) acc[e] += ct[e];
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * red = (threadgroup float *)(shmem + 256*8 + 128);
    if (NSG > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) FOR_UNROLL (short e = 0; e < CAPN; e++) red[((sgitg - 1)*CAPN + e)*32 + lane] = acc[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) return;
        for (int g = 0; g < NSG - 1; g++) FOR_UNROLL (short e = 0; e < CAPN; e++) acc[e] += red[(g*CAPN + e)*32 + lane];
    }
    FOR_UNROLL (short e = 0; e < CAPN; e++) {
        if (e >= ct.get_capacity() || !ct.is_valid_element(e)) continue;
        auto i = ct.get_multidimensional_index(e);
        const int m = c0 + i[0], n = i[1];
        if (n < N && m < M) ((device float *)(dst + (size_t) n*a.nb1))[m] = acc[e];
    }
}
#define REM5_T32MO(NSG, NR) template [[host_name("kernel_rem5_t32mo_iq2_xxs_" #NSG "_r" #NR)]] kernel void kernel_rem5_t32mo_iq2_xxs<NSG, NR>( \
    constant ggml_metal_kargs_appl_t32 &, device const char *, device const half *, device char *, threadgroup char *, uint3, ushort, ushort);
REM5_T32MO(4, 0) REM5_T32MO(4, 1) REM5_T32MO(4, 2) REM5_T32MO(4, 4)

// rem5 G4 (12/01): kernel_appl_t32mx with the decoded weights handed to the matrix units as the right input's
// cooperative tensor (registers) instead of a threadgroup stage. Right-input layout (probed, kb/coop): lane l holds
// k0..k0+3 and k0+16..k0+19 of columns n0 + 8*cb, k0 = 4*(l&1) + 8*((l>>3)&1), n0 = ((l>>1)&3) + 4*((l>>4)&1),
// element j + 4*cb + 16*kb. Each column's T32 data sits in lane = column, so it comes by simd_shuffle.
template<int NSG, int NR>
kernel void kernel_rem5_t32rc_iq2_xxs(
        constant ggml_metal_kargs_appl_t32 & a,
        device const char  * srcA,
        device const half  * xh,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int R = NR == 0 ? 8 : 16*NR, C = 32, KS = 32;
    const int K = a.K, M = a.M, N = a.N;
    const int c0 = tgpig.x*C;
    threadgroup uint64_t * sgr = (threadgroup uint64_t *) shmem;
    threadgroup uint8_t  * ssg = (threadgroup uint8_t *)(sgr + 256);
    for (int i = sgitg*32 + lane; i < 256; i += NSG*32) sgr[i] = iq2xxs_grid[i];
    for (int i = sgitg*32 + lane; i < 128; i += NSG*32) ssg[i] = ksigns_iq2xs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto in = tensor((device half *) xh, dextents<int32_t, 2>(K, R), array<int32_t, 2>({1, K}));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(R, C, KS, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = in.template slice<KS, R>(0, 0);
    auto rt = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto ct = op.template get_destination_cooperative_tensor<decltype(a0), decltype(rt), float>();
    constexpr int CAPN = NR == 0 ? 16 : 16*NR;
    float acc[CAPN];
    FOR_UNROLL (short e = 0; e < CAPN; e++) acc[e] = 0.0f;

    const int k0 = 4*(lane & 1) + 8*((lane >> 3) & 1), n0 = ((lane >> 1) & 3) + 4*((lane >> 4) & 1);
    const int hsel = (k0 >> 2) & 1, gi0 = k0 >> 3;
    device const uchar * tile = (device const uchar *) srcA + (size_t) tgpig.x*a.tile_bytes;
    const int nsteps = K / KS;
    const int sA = sgitg*nsteps/NSG, sB = (sgitg + 1)*nsteps/NSG;
    uint2 qn = 0; half dn = 0;
    if (sA < sB) { qn = appl_t32_q(tile, a.b0 + sA/8, sA % 8, lane); dn = appl_t32_d(tile, a.b0 + sA/8, lane); }
    for (int s = sA; s < sB; s++) {
        const uint2 q = qn; const half dc = dn;
        if (s + 1 < sB) { qn = appl_t32_q(tile, a.b0 + (s + 1)/8, (s + 1) % 8, lane); dn = appl_t32_d(tile, a.b0 + (s + 1)/8, lane); }
        FOR_UNROLL (short cb = 0; cb < 4; cb++) {
            const ushort col = n0 + 8*cb;
            const uint2 qc = simd_shuffle(q, col);
            const half  dcc = simd_shuffle(dc, col);
            const float d = (float) dcc * (0.5f + (qc.y >> 28)) * 0.25f;
            FOR_UNROLL (short kb = 0; kb < 2; kb++) {
                const int gi = gi0 + 2*kb;
                const uint64_t g = sgr[(qc.x >> 8*gi) & 0xFF];
                const uint8_t sg = ssg[(qc.y >> 7*gi) & 127] >> (4*hsel);
                const uchar4 gb = as_type<uchar4>((uint)(g >> (32*hsel)));
                const half4 sv = select(half4(1.0h), half4(-1.0h), bool4(sg & 1, sg & 2, sg & 4, sg & 8));
                const half4 w = (half4)(d * float4(gb)) * sv;
                rt[0 + 4*cb + 16*kb] = w[0]; rt[1 + 4*cb + 16*kb] = w[1]; rt[2 + 4*cb + 16*kb] = w[2]; rt[3 + 4*cb + 16*kb] = w[3];
            }
        }
        auto x = in.template slice<KS, R>(s*KS, 0);
        op.run(x, rt, ct);
        FOR_UNROLL (short e = 0; e < CAPN; e++) if (e < ct.get_capacity()) acc[e] += ct[e];
    }

    threadgroup float * red = (threadgroup float *)(shmem + 256*8 + 128);
    if (NSG > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) FOR_UNROLL (short e = 0; e < CAPN; e++) red[((sgitg - 1)*CAPN + e)*32 + lane] = acc[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) return;
        for (int g = 0; g < NSG - 1; g++) FOR_UNROLL (short e = 0; e < CAPN; e++) acc[e] += red[(g*CAPN + e)*32 + lane];
    }
    FOR_UNROLL (short e = 0; e < CAPN; e++) {
        if (e >= ct.get_capacity() || !ct.is_valid_element(e)) continue;
        auto i = ct.get_multidimensional_index(e);
        const int m = c0 + i[0], n = i[1];
        if (n < N && m < M) ((device float *)(dst + (size_t) n*a.nb1))[m] = acc[e];
    }
}
#define REM5_T32RC(NSG, NR) template [[host_name("kernel_rem5_t32rc_iq2_xxs_" #NSG "_r" #NR)]] kernel void kernel_rem5_t32rc_iq2_xxs<NSG, NR>( \
    constant ggml_metal_kargs_appl_t32 &, device const char *, device const half *, device char *, threadgroup char *, uint3, ushort, ushort);
REM5_T32RC(4, 0) REM5_T32RC(4, 1) REM5_T32RC(4, 2) REM5_T32RC(4, 4)

#define APPL_T32MX(NSG, NR) template [[host_name("kernel_appl_t32mx_iq2_xxs_" #NSG "_r" #NR)]] kernel void kernel_appl_t32mx_iq2_xxs<NSG, NR>( \
    constant ggml_metal_kargs_appl_t32 &, device const char *, device const half *, device char *, threadgroup char *, uint3, ushort, ushort);
APPL_T32MX(4, 0) APPL_T32MX(4, 1) APPL_T32MX(4, 2) APPL_T32MX(4, 4)

#define APPL_T32MM(NSG, NR) template [[host_name("kernel_appl_t32mm_iq2_xxs_" #NSG "_r" #NR)]] kernel void kernel_appl_t32mm_iq2_xxs<NSG, NR>( \
    constant ggml_metal_kargs_appl_t32 &, device const char *, device const half *, device char *, threadgroup char *, uint3, ushort, ushort);
APPL_T32MM(4, 0) APPL_T32MM(4, 1) APPL_T32MM(4, 2) APPL_T32MM(4, 4)

// appllama verification on the int8 matrix units (T32 weights): the activations become int8 per (token, 32 inputs)
// with a float scale, the weights int8 exactly (an iq2_xxs weight is its sub-block scale times +-8, 25 or 43), and each
// 32-input step's int32 product is scaled by (weight scale of the row) x (activation scale of the token) into float.
// aq [R][K] int8 and as [R][K/32] float, rows past N zero
kernel void kernel_appl_act_q32(
        constant ggml_metal_kargs_appl_t32 & a,
        device const char * src1,
        device     int8_t * aq,
        device      float * as,
        constant      int & R,
        uint gid [[thread_position_in_grid]]) {
    const int nblk = a.K/32;
    const int n = gid / nblk, b = gid % nblk;
    if (n >= R) return;
    device char4 * q = (device char4 *)(aq + (size_t) n*a.K + b*32);
    if (n >= a.N) { for (short i = 0; i < 8; i++) q[i] = char4(0); as[n*nblk + b] = 0.0f; return; }
    device const float4 * x = (device const float4 *)(src1 + n*a.nb11) + b*8;
    float4 v[8]; float mx = 0.0f;
    FOR_UNROLL (short i = 0; i < 8; i++) { v[i] = x[i]; mx = max(mx, max(max(fabs(v[i].x), fabs(v[i].y)), max(fabs(v[i].z), fabs(v[i].w)))); }
    const float sc = mx / 127.0f, inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    FOR_UNROLL (short i = 0; i < 8; i++) q[i] = char4(rint(v[i] * inv));
    as[n*nblk + b] = sc;
}

template<int NSG, int NR>
kernel void kernel_appl_t32i8_iq2_xxs(
        constant ggml_metal_kargs_appl_t32 & a,
        device const char   * srcA,
        device const int8_t * aq,
        device const float  * as,
        device       char   * dst,
        threadgroup  char   * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int R = 16*NR, C = 32, KS = 32, CAPN = 16*NR;
    const int K = a.K, M = a.M, N = a.N, nblk = K/32;
    const int c0 = tgpig.x*C;
    threadgroup uint64_t * sgr = (threadgroup uint64_t *) shmem;
    threadgroup uint8_t  * ssg = (threadgroup uint8_t *)(sgr + 256);
    threadgroup int8_t   * st  = (threadgroup int8_t *)(shmem + 256*8 + 128) + sgitg*(C*KS + C*4);
    threadgroup float    * dlt = (threadgroup float *)(st + C*KS);
    for (int i = sgitg*32 + lane; i < 256; i += NSG*32) sgr[i] = iq2xxs_grid[i];
    for (int i = sgitg*32 + lane; i < 128; i += NSG*32) ssg[i] = ksigns_iq2xs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto in = tensor((device int8_t *) aq, dextents<int32_t, 2>(K, R), array<int32_t, 2>({1, K}));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> sT(st, dextents<int32_t, 2>(KS, C), array<int32_t, 2>({1, KS}));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(R, C, KS, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = in.template slice<KS, R>(0, 0);
    auto b0 = sT.template slice<KS, C>(0, 0);
    auto ct = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
    float acc[CAPN]; short me[CAPN], ne[CAPN]; bool ve[CAPN];
    FOR_UNROLL (short e = 0; e < CAPN; e++) {
        acc[e] = 0.0f; ve[e] = e < ct.get_capacity() && ct.is_valid_element(e);
        if (ve[e]) { auto i = ct.get_multidimensional_index(e); me[e] = i[0]; ne[e] = i[1]; } else { me[e] = 0; ne[e] = 0; }
    }

    device const uchar * tile = (device const uchar *) srcA + (size_t) tgpig.x*a.tile_bytes;
    const int nsteps = K / KS;
    const int sA = sgitg*nsteps/NSG, sB = (sgitg + 1)*nsteps/NSG;
    uint2 qn = 0; half dn = 0;
    if (sA < sB) { qn = appl_t32_q(tile, a.b0 + sA/8, sA % 8, lane); dn = appl_t32_d(tile, a.b0 + sA/8, lane); }
    for (int s = sA; s < sB; s++) {
        const uint2 q = qn; const half dc = dn;
        if (s + 1 < sB) { qn = appl_t32_q(tile, a.b0 + (s + 1)/8, (s + 1) % 8, lane); dn = appl_t32_d(tile, a.b0 + (s + 1)/8, lane); }
        threadgroup char4 * buf = (threadgroup char4 *)(st + lane*KS);
        FOR_UNROLL (short l = 0; l < 4; l++) {
            const uint64_t g = sgr[(q.x >> 8*l) & 0xFF];
            const uint8_t sg = ssg[(q.y >> 7*l) & 127];
            const char4 g0 = as_type<char4>((uint) g), g1 = as_type<char4>((uint)(g >> 32));
            buf[2*l + 0] = select(g0, -g0, bool4(sg & 1, sg & 2, sg & 4, sg & 8));
            buf[2*l + 1] = select(g1, -g1, bool4(sg & 16, sg & 32, sg & 64, sg & 128));
        }
        dlt[lane] = (float) dc * (0.5f + (q.y >> 28)) * 0.25f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto x = in.template slice<KS, R>(s*KS, 0);
        op.run(x, b0, ct);
        FOR_UNROLL (short e = 0; e < CAPN; e++) if (ve[e]) acc[e] += (float) ct[e] * (dlt[me[e]] * as[ne[e]*nblk + s]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * red = (threadgroup float *)(shmem + 256*8 + 128);
    if (NSG > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) FOR_UNROLL (short e = 0; e < CAPN; e++) red[((sgitg - 1)*CAPN + e)*32 + lane] = acc[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) return;
        for (int g = 0; g < NSG - 1; g++) FOR_UNROLL (short e = 0; e < CAPN; e++) acc[e] += red[(g*CAPN + e)*32 + lane];
    }
    FOR_UNROLL (short e = 0; e < CAPN; e++) {
        if (!ve[e]) continue;
        const int m = c0 + me[e], n = ne[e];
        if (n < N && m < M) ((device float *)(dst + (size_t) n*a.nb1))[m] = acc[e];
    }
}
#define APPL_T32I8(NSG, NR) template [[host_name("kernel_appl_t32i8_iq2_xxs_" #NSG "_r" #NR)]] kernel void kernel_appl_t32i8_iq2_xxs<NSG, NR>( \
    constant ggml_metal_kargs_appl_t32 &, device const char *, device const int8_t *, device const float *, device char *, threadgroup char *, uint3, ushort, ushort);
APPL_T32I8(4, 1) APPL_T32I8(8, 1) APPL_T32I8(2, 1) APPL_T32I8(4, 2) APPL_T32I8(4, 4)

// prompt reading (kernel_appl_quant_w for T32): the same dequantization as dequantize_iq2_xxs, so the same int8 weights.
// One threadgroup per (32-row tile, K segment); simdgroup j takes the segment's 16-weight chunks j, j+8, ... with lane l on
// row l, so a load reads 32 rows' words side by side
static inline void appl_t32_deq16(device const uchar * tile, int b, short il16, int l, thread float4x4 & reg) {
    const float d = appl_t32_d(tile, b, l);
    const int ib32 = il16/2; const short il = il16%2;
    const uint2 q = appl_t32_q(tile, b, ib32, l);
    const uint32_t aux32_g = q.x, aux32_s = q.y;
    thread const uint8_t * aux8 = (thread const uint8_t *)&aux32_g;
    const float dl = d * (0.5f + (aux32_s >> 28)) * 0.25f;
    constant uint8_t * grid = (constant uint8_t *)(iq2xxs_grid + aux8[2*il+0]);
    uint8_t signs = ksigns_iq2xs[(aux32_s >> 14*il) & 127];
    for (int i = 0; i < 8; ++i) reg[i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
    grid = (constant uint8_t *)(iq2xxs_grid + aux8[2*il+1]);
    signs = ksigns_iq2xs[(aux32_s >> (14*il+7)) & 127];
    for (int i = 0; i < 8; ++i) reg[2+i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
}

kernel void kernel_appl_quant_w_iq2_xxs_t32(
        constant ggml_metal_kargs_appl_t32 & a,
        device const char * srcA,
        device     int8_t * wq,
        device      float * sw,
        constant      int & nseg,
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort sgi  [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8][32];
    threadgroup float inv_row[32];
    const int K = a.K, seg = tg.y, L = K / nseg;
    const int row = tg.x*32 + lane;
    device const uchar * tile = (device const uchar *) srcA + (size_t) tg.x*a.tile_bytes;
    const int c0 = seg*L/16, c1 = (seg + 1)*L/16;
    float mx = 0.0f;
    for (int c = c0 + sgi; c < c1; c += 8) {
        float4x4 v;
        appl_t32_deq16(tile, a.b0 + c/16, c % 16, lane, v);
        for (short r = 0; r < 4; r++) mx = max(mx, max(max(fabs(v[r][0]), fabs(v[r][1])), max(fabs(v[r][2]), fabs(v[r][3]))));
    }
    part[sgi][lane] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0) {
        float v = 0.0f;
        for (short i = 0; i < 8; i++) v = max(v, part[i][lane]);
        const float scale = v > 0.0f ? v / 127.0f : 1.0f;
        if (row < a.M) sw[row*nseg + seg] = scale;
        inv_row[lane] = 1.0f / scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row >= a.M) return;
    const float inv = inv_row[lane];
    device char4 * out = (device char4 *)(wq + (size_t) row * K);
    for (int c = c0 + sgi; c < c1; c += 8) {
        float4x4 v;
        appl_t32_deq16(tile, a.b0 + c/16, c % 16, lane, v);
        FOR_UNROLL (short r = 0; r < 4; r++) out[c*4 + r] = char4(clamp(rint(v[r] * inv), -127.0f, 127.0f));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// rem5 G4: iq2_s in the T32 layout too (REM5_T32S=1). One tile block (32 rows, 2624 bytes = 32 original blocks of 82):
//   [ib*256 + l*8]       uint2: 4 grid low bytes, 4 sign bytes of sub-block ib, row l
//   [2048 + ib*64 + l*2] qh[ib] | scales[ib] << 8
//   [2560 + l*2]         d
kernel void kernel_appl_t32_pack_iq2_s(
        constant int2 & a,                                // rows, blocks per row
        device const uchar * src,
        device       uchar * dst,
        uint gid [[thread_position_in_grid]]) {
    const int M = a.x, nb = a.y;
    const int row = gid % M, b = gid / M;
    if (b >= nb) return;
    device const uchar * sb = src + ((size_t) row*nb + b)*82;
    device uchar * tb = dst + ((size_t)(row/32)*nb + b)*2624;
    const int l = row % 32;
    FOR_UNROLL (short i = 0; i < 8; i++) {
        *((device uint2 *)(tb + i*256 + l*8)) = uint2(
            sb[ 2 + i*4] | (sb[ 3 + i*4] << 8) | (sb[ 4 + i*4] << 16) | ((uint) sb[ 5 + i*4] << 24),
            sb[34 + i*4] | (sb[35 + i*4] << 8) | (sb[36 + i*4] << 16) | ((uint) sb[37 + i*4] << 24));
        tb[2048 + i*64 + l*2] = sb[66 + i]; tb[2048 + i*64 + l*2 + 1] = sb[74 + i];
    }
    tb[2560 + l*2] = sb[0]; tb[2560 + l*2 + 1] = sb[1];
}

static inline uint2 appl_t32s_q(device const uchar * tile, int b, int ib, int l) {
    return *((device const uint2 *)(tile + (size_t) b*2624 + ib*256 + l*8));
}
static inline ushort appl_t32s_h(device const uchar * tile, int b, int ib, int l) {
    return *((device const ushort *)(tile + (size_t) b*2624 + 2048 + ib*64 + l*2));
}
static inline half appl_t32s_d(device const uchar * tile, int b, int l) {
    return *((device const half *)(tile + (size_t) b*2624 + 2560 + l*2));
}

// as kernel_appl_t32mv_iq2_xxs; the 1024-entry grid (8 KiB) in threadgroup memory
template<int NSG, int NT>
kernel void kernel_appl_t32mv_iq2_s(
        constant ggml_metal_kargs_appl_t32 & a,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    threadgroup uint64_t * sgr = (threadgroup uint64_t *) shmem;
    threadgroup float    * red = (threadgroup float *)(shmem + 1024*8);
    for (int i = sgitg*32 + lane; i < 1024; i += NSG*32) sgr[i] = iq2s_grid[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar * tile = (device const uchar *) src0 + (size_t) tgpig.x*a.tile_bytes;
    const int nsteps = a.K/32;
    const int sA = sgitg*nsteps/NSG, sB = (sgitg + 1)*nsteps/NSG;
    float sum[NT];
    FOR_UNROLL (short t = 0; t < NT; t++) sum[t] = 0.0f;
    uint2 qn = 0; ushort hn = 0; half dn = 0;
    if (sA < sB) { qn = appl_t32s_q(tile, a.b0 + sA/8, sA % 8, lane); hn = appl_t32s_h(tile, a.b0 + sA/8, sA % 8, lane); dn = appl_t32s_d(tile, a.b0 + sA/8, lane); }
    for (int s = sA; s < sB; s++) {
        const uint2 q = qn; const ushort h = hn; const half db = dn;
        if (s + 1 < sB) { qn = appl_t32s_q(tile, a.b0 + (s + 1)/8, (s + 1) % 8, lane); hn = appl_t32s_h(tile, a.b0 + (s + 1)/8, (s + 1) % 8, lane); dn = appl_t32s_d(tile, a.b0 + (s + 1)/8, lane); }
        float part[2][NT];
        FOR_UNROLL (short t = 0; t < NT; t++) { part[0][t] = 0.0f; part[1][t] = 0.0f; }
        FOR_UNROLL (short l = 0; l < 4; l++) {
            const uint64_t g = sgr[((q.x >> 8*l) & 0xFF) | ((h << (8 - 2*l)) & 0x300)];
            const uint sg = (q.y >> 8*l) & 0xFF;
            const uchar4 g0 = as_type<uchar4>((uint) g), g1 = as_type<uchar4>((uint)(g >> 32));
            const float4 w0 = float4(g0) * select(float4(1.0f), float4(-1.0f), bool4(sg & 1, sg & 2, sg & 4, sg & 8));
            const float4 w1 = float4(g1) * select(float4(1.0f), float4(-1.0f), bool4(sg & 16, sg & 32, sg & 64, sg & 128));
            FOR_UNROLL (short t = 0; t < NT; t++) {
                device const float4 * y = (device const float4 *)(src1 + t*a.nb11) + s*8 + 2*l;
                part[l/2][t] += dot(w0, y[0]) + dot(w1, y[1]);
            }
        }
        const float d0 = (float) db * (0.5f + ((h >> 8) & 0xF)), d1 = (float) db * (0.5f + (h >> 12));
        FOR_UNROLL (short t = 0; t < NT; t++) sum[t] += d0 * part[0][t] + d1 * part[1][t];
    }
    if (NSG > 1) {
        if (sgitg > 0) FOR_UNROLL (short t = 0; t < NT; t++) red[((sgitg - 1)*NT + t)*32 + lane] = sum[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) return;
        for (int g = 0; g < NSG - 1; g++) FOR_UNROLL (short t = 0; t < NT; t++) sum[t] += red[(g*NT + t)*32 + lane];
    }
    const int row = tgpig.x*32 + lane;
    if (row < a.M) FOR_UNROLL (short t = 0; t < NT; t++) if (t < a.N) ((device float *)(dst + t*a.nb1))[row] = sum[t] * 0.25f;
}
#define APPL_T32MV_S(NSG, NT) template [[host_name("kernel_appl_t32mv_iq2_s_" #NSG "_" #NT)]] kernel void kernel_appl_t32mv_iq2_s<NSG, NT>( \
    constant ggml_metal_kargs_appl_t32 &, device const char *, device const char *, device char *, threadgroup char *, uint3, ushort, ushort);
APPL_T32MV_S(2, 1) APPL_T32MV_S(4, 1) APPL_T32MV_S(8, 1) APPL_T32MV_S(2, 2) APPL_T32MV_S(4, 2) APPL_T32MV_S(8, 2)

// as kernel_appl_t32mx_iq2_xxs (3..64 tokens); the grid takes the first 8 KiB, the stages follow, the reduction reuses all
template<int NSG, int NR>
kernel void kernel_appl_t32mx_iq2_s(
        constant ggml_metal_kargs_appl_t32 & a,
        device const char  * srcA,
        device const half  * xh,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int R = NR == 0 ? 8 : 16*NR, C = 32, KS = 32;
    const int K = a.K, M = a.M, N = a.N;
    const int c0 = tgpig.x*C;
    threadgroup uint64_t * sgr = (threadgroup uint64_t *) shmem;
    threadgroup half     * st  = (threadgroup half *)(shmem + 1024*8) + sgitg*C*KS;
    for (int i = sgitg*32 + lane; i < 1024; i += NSG*32) sgr[i] = iq2s_grid[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto in = tensor((device half *) xh, dextents<int32_t, 2>(K, R), array<int32_t, 2>({1, K}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> sT(st, dextents<int32_t, 2>(KS, C), array<int32_t, 2>({1, KS}));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(R, C, KS, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = in.template slice<KS, R>(0, 0);
    auto b0 = sT.template slice<KS, C>(0, 0);
    auto ct = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    constexpr int CAPN = NR == 0 ? 16 : 16*NR;
    float acc[CAPN];
    FOR_UNROLL (short e = 0; e < CAPN; e++) acc[e] = 0.0f;

    device const uchar * tile = (device const uchar *) srcA + (size_t) tgpig.x*a.tile_bytes;
    const int nsteps = K / KS;
    const int sA = sgitg*nsteps/NSG, sB = (sgitg + 1)*nsteps/NSG;
    uint2 qn = 0; ushort hn = 0; half dn = 0;
    if (sA < sB) { qn = appl_t32s_q(tile, a.b0 + sA/8, sA % 8, lane); hn = appl_t32s_h(tile, a.b0 + sA/8, sA % 8, lane); dn = appl_t32s_d(tile, a.b0 + sA/8, lane); }
    for (int s = sA; s < sB; s++) {
        const uint2 q = qn; const ushort h = hn; const half dc = dn;
        if (s + 1 < sB) { qn = appl_t32s_q(tile, a.b0 + (s + 1)/8, (s + 1) % 8, lane); hn = appl_t32s_h(tile, a.b0 + (s + 1)/8, (s + 1) % 8, lane); dn = appl_t32s_d(tile, a.b0 + (s + 1)/8, lane); }
        const float dh[2] = { (float) dc * (0.5f + ((h >> 8) & 0xF)) * 0.25f, (float) dc * (0.5f + (h >> 12)) * 0.25f };
        threadgroup half4 * buf = (threadgroup half4 *)(st + lane*KS);
        FOR_UNROLL (short l = 0; l < 4; l++) {
            const uint64_t g = sgr[((q.x >> 8*l) & 0xFF) | ((h << (8 - 2*l)) & 0x300)];
            const uint sg = (q.y >> 8*l) & 0xFF;
            const uchar4 g0 = as_type<uchar4>((uint) g), g1 = as_type<uchar4>((uint)(g >> 32));
            const half4 s0v = select(half4(1.0h), half4(-1.0h), bool4(sg & 1, sg & 2, sg & 4, sg & 8));
            const half4 s1v = select(half4(1.0h), half4(-1.0h), bool4(sg & 16, sg & 32, sg & 64, sg & 128));
            buf[2*l + 0] = (half4)(dh[l/2] * float4(g0)) * s0v;
            buf[2*l + 1] = (half4)(dh[l/2] * float4(g1)) * s1v;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto x = in.template slice<KS, R>(s*KS, 0);
        op.run(x, b0, ct);
        FOR_UNROLL (short e = 0; e < CAPN; e++) if (e < ct.get_capacity()) acc[e] += ct[e];
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * red = (threadgroup float *) shmem;
    if (NSG > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) FOR_UNROLL (short e = 0; e < CAPN; e++) red[((sgitg - 1)*CAPN + e)*32 + lane] = acc[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) return;
        for (int g = 0; g < NSG - 1; g++) FOR_UNROLL (short e = 0; e < CAPN; e++) acc[e] += red[(g*CAPN + e)*32 + lane];
    }
    FOR_UNROLL (short e = 0; e < CAPN; e++) {
        if (e >= ct.get_capacity() || !ct.is_valid_element(e)) continue;
        auto i = ct.get_multidimensional_index(e);
        const int m = c0 + i[0], n = i[1];
        if (n < N && m < M) ((device float *)(dst + (size_t) n*a.nb1))[m] = acc[e];
    }
}
#define APPL_T32MX_S(NSG, NR) template [[host_name("kernel_appl_t32mx_iq2_s_" #NSG "_r" #NR)]] kernel void kernel_appl_t32mx_iq2_s<NSG, NR>( \
    constant ggml_metal_kargs_appl_t32 &, device const char *, device const half *, device char *, threadgroup char *, uint3, ushort, ushort);
APPL_T32MX_S(4, 0) APPL_T32MX_S(4, 1) APPL_T32MX_S(4, 2) APPL_T32MX_S(4, 4)

// prompt reading: the same dequantization as dequantize_iq2_s, so the same int8 weights
static inline void appl_t32s_deq16(device const uchar * tile, int b, short il16, int l, thread float4x4 & reg) {
    const float d = appl_t32s_d(tile, b, l);
    const int ib32 = il16/2; const short il = il16%2;
    const uint2 q = appl_t32s_q(tile, b, ib32, l);
    const ushort h = appl_t32s_h(tile, b, ib32, l);
    const uint8_t qh = (h & 0xFF) >> 4*il;
    const float dl = d * (0.5f + ((h >> (8 + 4*il)) & 0xf)) * 0.25f;
    const uint8_t s0 = (q.y >> 16*il) & 0xFF, s1 = (q.y >> (16*il + 8)) & 0xFF;
    constant uint8_t * grid1 = (constant uint8_t *)(iq2s_grid + (((q.x >> 16*il) & 0xFF) | ((qh << 8) & 0x300)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq2s_grid + (((q.x >> (16*il + 8)) & 0xFF) | ((qh << 6) & 0x300)));
    for (int i = 0; i < 8; ++i) {
        reg[i/4+0][i%4] = dl * grid1[i] * select(1, -1, s0 & kmask_iq2xs[i]);
        reg[i/4+2][i%4] = dl * grid2[i] * select(1, -1, s1 & kmask_iq2xs[i]);
    }
}

kernel void kernel_appl_quant_w_iq2_s_t32(
        constant ggml_metal_kargs_appl_t32 & a,
        device const char * srcA,
        device     int8_t * wq,
        device      float * sw,
        constant      int & nseg,
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort sgi  [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8][32];
    threadgroup float inv_row[32];
    const int K = a.K, seg = tg.y, L = K / nseg;
    const int row = tg.x*32 + lane;
    device const uchar * tile = (device const uchar *) srcA + (size_t) tg.x*a.tile_bytes;
    const int c0 = seg*L/16, c1 = (seg + 1)*L/16;
    float mx = 0.0f;
    for (int c = c0 + sgi; c < c1; c += 8) {
        float4x4 v;
        appl_t32s_deq16(tile, a.b0 + c/16, c % 16, lane, v);
        for (short r = 0; r < 4; r++) mx = max(mx, max(max(fabs(v[r][0]), fabs(v[r][1])), max(fabs(v[r][2]), fabs(v[r][3]))));
    }
    part[sgi][lane] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0) {
        float v = 0.0f;
        for (short i = 0; i < 8; i++) v = max(v, part[i][lane]);
        const float scale = v > 0.0f ? v / 127.0f : 1.0f;
        if (row < a.M) sw[row*nseg + seg] = scale;
        inv_row[lane] = 1.0f / scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row >= a.M) return;
    const float inv = inv_row[lane];
    device char4 * out = (device char4 *)(wq + (size_t) row * K);
    for (int c = c0 + sgi; c < c1; c += 8) {
        float4x4 v;
        appl_t32s_deq16(tile, a.b0 + c/16, c % 16, lane, v);
        FOR_UNROLL (short r = 0; r < 4; r++) out[c*4 + r] = char4(clamp(rint(v[r] * inv), -127.0f, 127.0f));
    }
}

// iq2_xxs, wide steps: a step covers KB inputs of the simdgroup's 32 rows; lane l decodes 32-input chunk l % (KB/32) of
// rows l / (KB/32) + (32 / (KB/32)) i, so a load instruction reads KB/32 consecutive chunks of each of 32 / (KB/32) rows
// (8 cache lines at KB = 128 instead of 32 at one chunk per lane); then KB/32 matmuls of K = 32 on the stage.
template<int NSG, int KB, int NR>
kernel void kernel_appl_sg16w_iq2_xxs(
        constant ggml_metal_kargs_mul_mm & args,
        device const char  * srcA,
        device const half  * xh,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int R = 16*NR, C = 32, KS = 32, CH = KB/32, RG = 32/CH;
    const int K = args.ne00, M = args.ne0, N = args.ne1;
    const int c0 = tgpig.x*C;
    threadgroup uint64_t * sgr = (threadgroup uint64_t *) shmem;
    threadgroup uint8_t  * ssg = (threadgroup uint8_t *)(sgr + 256);
    threadgroup half     * st  = (threadgroup half *)(shmem + 256*8 + 128) + sgitg*C*KB;
    for (int i = sgitg*32 + lane; i < 256; i += NSG*32) sgr[i] = iq2xxs_grid[i];
    for (int i = sgitg*32 + lane; i < 128; i += NSG*32) ssg[i] = ksigns_iq2xs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto in = tensor((device half *) xh, dextents<int32_t, 2>(K, R), array<int32_t, 2>({1, K}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> sT(st, dextents<int32_t, 2>(KB, C), array<int32_t, 2>({1, KB}));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(R, C, KS, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = in.template slice<KS, R>(0, 0);
    auto b0 = sT.template slice<KS, C>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (ushort e = 0; e < acc.get_capacity(); e++) acc[e] = 0.0f;

    const short ch = lane % CH, rg = lane / CH;
    const int nsteps = K / KB;
    for (int s = sgitg*nsteps/NSG; s < (sgitg + 1)*nsteps/NSG; s++) {
        const int ib32 = s*CH + ch;
        FOR_UNROLL (short i = 0; i < CH; i++) {
            const int row = rg + RG*i;
            device const block_iq2_xxs * xb = (device const block_iq2_xxs *)(srcA + args.nb01 * min(c0 + row, M - 1)) + ib32/8;
            device const ushort * q2 = xb->qs + 4*(ib32 % 8);
            const uint2 q = uint2(q2[0] | ((uint) q2[1] << 16), q2[2] | ((uint) q2[3] << 16));
            const float d = (float) xb->d * (0.5f + (q.y >> 28)) * 0.25f;
            threadgroup half4 * buf = (threadgroup half4 *)(st + row*KB + ch*32);
            FOR_UNROLL (short l = 0; l < 4; l++) {
                const uint64_t g = sgr[(q.x >> 8*l) & 0xFF];
                const uint8_t sg = ssg[(q.y >> 7*l) & 127];
                const uchar4 g0 = as_type<uchar4>((uint) g), g1 = as_type<uchar4>((uint)(g >> 32));
                const half4 s0v = select(half4(1.0h), half4(-1.0h), bool4(sg & 1, sg & 2, sg & 4, sg & 8));
                const half4 s1v = select(half4(1.0h), half4(-1.0h), bool4(sg & 16, sg & 32, sg & 64, sg & 128));
                buf[2*l + 0] = (half4)(d * float4(g0)) * s0v;
                buf[2*l + 1] = (half4)(d * float4(g1)) * s1v;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short j = 0; j < CH; j++) {
            auto a = in.template slice<KS, R>(s*KB + j*KS, 0);
            auto b = sT.template slice<KS, C>(j*KS, 0);
            op.run(a, b, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * red = (threadgroup float *)(shmem + 256*8 + 128);
    constexpr int CAPN = 16*NR;
    if (NSG > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) for (ushort e = 0; e < acc.get_capacity() && e < CAPN; e++) red[((sgitg - 1)*CAPN + e)*32 + lane] = acc[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) return;
        for (int g = 0; g < NSG - 1; g++) for (ushort e = 0; e < acc.get_capacity() && e < CAPN; e++) acc[e] += red[(g*CAPN + e)*32 + lane];
    }
    device float * D = (device float *) dst;
    for (ushort e = 0; e < acc.get_capacity(); e++) {
        if (!acc.is_valid_element(e)) continue;
        auto i = acc.get_multidimensional_index(e);
        const int m = c0 + i[0], n = i[1];
        if (n < N && m < M) D[(size_t) n * M + m] = acc[e];
    }
}
#define APPL_SG16W(NSG, KB, NR) template [[host_name("kernel_appl_sg16w_iq2_xxs_" #NSG "_" #KB "_r" #NR)]] kernel void kernel_appl_sg16w_iq2_xxs<NSG, KB, NR>( \
    constant ggml_metal_kargs_mul_mm &, device const char *, device const half *, device char *, threadgroup char *, uint3, ushort, ushort);
APPL_SG16W(4, 64, 1) APPL_SG16W(4, 64, 2) APPL_SG16W(4, 64, 4)



// ---------------------------------------------------------------------------------------------------------------------
// appllama (M5): weights repacked for decode. A tensor's rows are taken 32 at a time (a tile); in a tile, block b of
// every row is stored as W = ceil(sizeof(block)/4) words, word w of the 32 rows side by side:
//   word index ((tile*nb + b)*W + w)*32 + (row % 32)
// so when lane l of a simdgroup reads its row's block (row = tile*32 + l), each load instruction reads one cache line.

struct appl_repack_args { int64_t rows; int64_t row_bytes; int32_t block_bytes; int32_t nb; int32_t W; int32_t pad; };

kernel void kernel_appl_repack32(
        constant appl_repack_args & a,
        device const uchar * src,
        device       uint  * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t total = (a.rows + 31)/32 * (int64_t) a.nb * a.W * 32;
    if ((int64_t) gid >= total) return;
    const int lane = gid % 32;
    const int w    = (gid / 32) % a.W;
    const int64_t tb = (int64_t) gid / 32 / a.W;
    const int b    = tb % a.nb;
    const int64_t r = (tb / a.nb)*32 + lane;
    uint v = 0;
    if (r < a.rows) {
        device const uchar * p = src + r*a.row_bytes + (int64_t) b*a.block_bytes;
        for (int j = 0; j < 4; j++) {
            const int o = w*4 + j;
            if (o < a.block_bytes) v |= (uint) p[o] << (8*j);
        }
    }
    dst[gid] = v;
}

template<typename block_q> constexpr int appl_words() { return (int) ((sizeof(block_q) + 3) / 4); }

// one token: lane l owns row tile*32 + l and sums its own dot product (the input is the same for all lanes, so its
// loads are broadcasts); NSG simdgroups split the blocks of K and meet in threadgroup memory
template<int NSG, typename block_q, short nl, void (*deq)(thread const block_q *, short, thread float4x4 &)>
kernel void kernel_appl_rp1(
        constant ggml_metal_kargs_mul_mm & args,
        device const uint  * wr,
        device const char  * srcB,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int W = appl_words<block_q>(), QK = 16*nl;
    const int K = args.ne00, M = args.ne0, nb = K / QK;
    const int tile = tgpig.x;
    device const uint * tw = wr + (size_t) tile*nb*W*32 + lane;
    device const float4 * y = (device const float4 *) srcB;
    float acc = 0.0f;
    const int b0 = sgitg*nb/NSG, b1 = (sgitg + 1)*nb/NSG;
    uint wd[W];
    if (b0 < b1) FOR_UNROLL (short w = 0; w < W; w++) wd[w] = tw[((size_t) b0*W + w)*32];
    for (int b = b0; b < b1; b++) {
        // through a union: reading the words back as a block_q (half, int8 fields) through a cast lets the compiler
        // assume no aliasing and drop the stores (q8_0 read zeros)
        union { uint w[W]; block_q b; } cur;
        FOR_UNROLL (short w = 0; w < W; w++) cur.w[w] = wd[w];
        if (b + 1 < b1) FOR_UNROLL (short w = 0; w < W; w++) wd[w] = tw[((size_t) (b + 1)*W + w)*32];
        thread const block_q * xb = &cur.b;
        FOR_UNROLL (short il = 0; il < nl; il++) {
            float4x4 v;
            deq(xb, il, v);
            device const float4 * yp = y + (b*QK + il*16)/4;
            acc += dot(v[0], yp[0]) + dot(v[1], yp[1]) + dot(v[2], yp[2]) + dot(v[3], yp[3]);
        }
    }
    threadgroup float * red = (threadgroup float *) shmem;
    if (NSG > 1) {
        red[sgitg*32 + lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) return;
        for (short g = 1; g < NSG; g++) acc += red[g*32 + lane];
    }
    const int r = tile*32 + lane;
    if (r < M) ((device float *) dst)[r] = acc;
}

// 2..16 tokens: as kernel_appl_sg16, with each lane's block read from the repacked weights into registers
template<int NSG, typename block_q, short nl, void (*deq)(thread const block_q *, short, thread float4x4 &)>
kernel void kernel_appl_rp16(
        constant ggml_metal_kargs_mul_mm & args,
        device const uint  * wr,
        device const half  * xh,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int R = 16, C = 32, KS = 32, W = appl_words<block_q>(), QK = 16*nl;
    const int K = args.ne00, M = args.ne0, N = args.ne1, nb = K / QK;
    const int tile = tgpig.x, c0 = tile*C;
    threadgroup half * st = (threadgroup half *) shmem + sgitg*2*C*KS;

    auto in = tensor((device half *) xh, dextents<int32_t, 2>(K, R), array<int32_t, 2>({1, K}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> s0(st,        dextents<int32_t, 2>(KS, C), array<int32_t, 2>({1, KS}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> s1(st + C*KS, dextents<int32_t, 2>(KS, C), array<int32_t, 2>({1, KS}));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(R, C, KS, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = in.template slice<KS, R>(0, 0);
    auto b0 = s0.template slice<KS, C>(0, 0);
    auto b1 = s1.template slice<KS, C>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (ushort e = 0; e < acc.get_capacity(); e++) acc[e] = 0.0f;

    device const uint * tw = wr + (size_t) tile*nb*W*32 + lane;
    const int bb0 = sgitg*nb/NSG, bb1 = (sgitg + 1)*nb/NSG;
    uint wd[W];
    if (bb0 < bb1) FOR_UNROLL (short w = 0; w < W; w++) wd[w] = tw[((size_t) bb0*W + w)*32];
    int s = 0;
    for (int b = bb0; b < bb1; b++) {
        // through a union: reading the words back as a block_q (half, int8 fields) through a cast lets the compiler
        // assume no aliasing and drop the stores (q8_0 read zeros)
        union { uint w[W]; block_q b; } cur;
        FOR_UNROLL (short w = 0; w < W; w++) cur.w[w] = wd[w];
        if (b + 1 < bb1) FOR_UNROLL (short w = 0; w < W; w++) wd[w] = tw[((size_t) (b + 1)*W + w)*32];
        thread const block_q * xb = &cur.b;
        for (short sub = 0; sub < QK/KS; sub++, s++) {
            threadgroup half * buf = st + (s & 1)*C*KS + lane*KS;
            float4x4 v;
            deq(xb, 2*sub, v);
            FOR_UNROLL (short r = 0; r < 4; r++) ((threadgroup half4 *) buf)[r] = half4(v[r]);
            deq(xb, 2*sub + 1, v);
            FOR_UNROLL (short r = 0; r < 4; r++) ((threadgroup half4 *) buf)[4 + r] = half4(v[r]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto a = in.template slice<KS, R>(b*QK + sub*KS, 0);
            if (s & 1) op.run(a, b1, acc); else op.run(a, b0, acc);
        }
    }

    threadgroup float * red = (threadgroup float *) shmem;
    constexpr int CAPN = 16;
    if (NSG > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) for (ushort e = 0; e < acc.get_capacity() && e < CAPN; e++) red[((sgitg - 1)*CAPN + e)*32 + lane] = acc[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0) return;
        for (int g = 0; g < NSG - 1; g++) for (ushort e = 0; e < acc.get_capacity() && e < CAPN; e++) acc[e] += red[(g*CAPN + e)*32 + lane];
    }
    device float * D = (device float *) dst;
    for (ushort e = 0; e < acc.get_capacity(); e++) {
        if (!acc.is_valid_element(e)) continue;
        auto i = acc.get_multidimensional_index(e);
        const int m = c0 + i[0], n = i[1];
        if (n < N && m < M) D[(size_t) n * M + m] = acc[e];
    }
}

#define APPL_RP_V(T, NSG, BLOCK, NL) \
template [[host_name("kernel_appl_rp1_" #T "_" #NSG)]] kernel void kernel_appl_rp1<NSG, BLOCK, NL, dequantize_##T##_th>( \
    constant ggml_metal_kargs_mul_mm &, device const uint *, device const char *, device char *, threadgroup char *, uint3, ushort, ushort); \
template [[host_name("kernel_appl_rp16_" #T "_" #NSG)]] kernel void kernel_appl_rp16<NSG, BLOCK, NL, dequantize_##T##_th>( \
    constant ggml_metal_kargs_mul_mm &, device const uint *, device const half *, device char *, threadgroup char *, uint3, ushort, ushort);
#define APPL_RP(T, BLOCK, NL) APPL_RP_V(T, 2, BLOCK, NL) APPL_RP_V(T, 4, BLOCK, NL) APPL_RP_V(T, 8, BLOCK, NL)

APPL_RP(iq2_xxs, block_iq2_xxs, QK_NL)
APPL_RP(iq2_xs,  block_iq2_xs,  QK_NL)
APPL_RP(iq2_s,   block_iq2_s,   QK_NL)
APPL_RP(iq3_xxs, block_iq3_xxs, QK_NL)
APPL_RP(iq3_s,   block_iq3_s,   QK_NL)
APPL_RP(iq1_s,   block_iq1_s,   QK_NL)
APPL_RP(iq1_m,   block_iq1_m,   QK_NL)
APPL_RP(iq4_xs,  block_iq4_xs,  QK_NL)
APPL_RP(q2_K,    block_q2_K,    QK_NL)
APPL_RP(q3_K,    block_q3_K,    QK_NL)
APPL_RP(q4_K,    block_q4_K,    QK_NL)
APPL_RP(q5_K,    block_q5_K,    QK_NL)
APPL_RP(q6_K,    block_q6_K,    QK_NL)
APPL_RP(q8_0,    block_q8_0,    2)


// appllama (M5): prompt reading with each weight decoded once per batch. kernel_appl_quant_w writes the weight as int8
// [M][K] (one scale per row and K segment, as kernel_appl_rowscale) into scratch; kernel_appl_mul_mm_i8d then reads its
// A tiles from there straight into the matrix units. The tile-local decode of kernel_appl_mul_mm_i8 decoded every weight
// once per 128 tokens (8 times for a 1024-token batch) and took a third of its time.
template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &)>
kernel void kernel_appl_quant_w(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcA,
        device     int8_t * wq,
        device      float * sw,
        constant      int & nseg,
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort2 ntg2 [[threads_per_threadgroup]],
        ushort sgi  [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    threadgroup float shared_inv;
    const ushort ntg = ntg2.x;
    const int K = args.ne00, row = tg.x, seg = tg.y, L = K / nseg;
    device const block_q * rp = (device const block_q *)(srcA + args.nb01 * row);
    float mx = 0.0f;
    for (int c = seg*L/16 + tid; c < (seg+1)*L/16; c += ntg) {
        float4x4 v;
        dequantize_func(rp + c / nl, c % nl, v);
        for (short r = 0; r < 4; r++) mx = max(mx, max(max(fabs(v[r][0]), fabs(v[r][1])), max(fabs(v[r][2]), fabs(v[r][3]))));
    }
    mx = simd_max(mx);
    if (lane == 0) part[sgi] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float v = 0.0f;
        for (short i = 0; i < (ntg + 31) / 32; i++) v = max(v, part[i]);
        const float scale = v > 0.0f ? v / 127.0f : 1.0f;
        sw[row*nseg + seg] = scale;
        shared_inv = 1.0f / scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = shared_inv;
    device char4 * out = (device char4 *)(wq + (size_t) row * K);
    for (int c = seg*L/16 + tid; c < (seg+1)*L/16; c += ntg) {
        float4x4 v;
        dequantize_func(rp + c / nl, c % nl, v);
        FOR_UNROLL (short r = 0; r < 4; r++) out[c*4 + r] = char4(clamp(rint(v[r] * inv), -127.0f, 127.0f));
    }
}

template<int NRA, int NRB, int KS, int NSG>
kernel void kernel_appl_mul_mm_i8d(
        constant ggml_metal_kargs_mul_mm & args,
        device const int8_t * wq,
        device const int8_t * bq,
        device const float  * sw,
        device const float  * sb,
        device       char   * dst,
        constant       int  & nseg,
        threadgroup  char   * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const int K = args.ne00, M = args.ne0, N = args.ne1, L = K / nseg;
    const int Npad = (N + 127) / 128 * 128;
    const int ra = tgpig.y * NRA, rb = tgpig.x * NRB;
    threadgroup float * tsw = (threadgroup float *) shmem;   // [NRA] row scales of the segment
    threadgroup float * tsb = tsw + NRA;                      // [NRB] token scales of the segment

    auto tA = tensor((device int8_t *) wq, dextents<int32_t, 2>(K, M));
    auto tB = tensor((device int8_t *) bq, dextents<int32_t, 2>(K, Npad));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(NRB, NRA, KS, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<NSG>> mm;
    auto sB0 = tB.template slice<KS, NRB>(0, rb);
    auto sA0 = tA.template slice<KS, NRA>(0, ra);
    auto cT  = mm.template get_destination_cooperative_tensor<decltype(sB0), decltype(sA0), int32_t>();
    constexpr int CAP = NRA*NRB/(NSG*32);
    float acc[CAP];
    for (int e = 0; e < CAP; e++) acc[e] = 0.0f;

    for (int seg = 0; seg < nseg; seg++) {
        if (tiitg < NRA) tsw[tiitg] = sw[(ra + tiitg)*nseg + seg];
        for (int t = tiitg; t < NRB; t += NSG*32) tsb[t] = sb[(rb + t)*nseg + seg];
        for (ushort e = 0; e < cT.get_capacity(); e++) if (cT.is_valid_element(e)) cT[e] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k0 = seg*L; k0 < (seg+1)*L; k0 += KS) {
            auto sB = tB.template slice<KS, NRB>(k0, rb);
            auto sA = tA.template slice<KS, NRA>(k0, ra);
            mm.run(sB, sA, cT);
        }
        for (ushort e = 0; e < cT.get_capacity() && e < CAP; e++) {
            if (!cT.is_valid_element(e)) continue;
            auto i = cT.get_multidimensional_index(e);
            acc[e] += (float) cT[e] * tsw[i[0]] * tsb[i[1]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float * D = (device float *) dst;
    for (ushort e = 0; e < cT.get_capacity() && e < CAP; e++) {
        if (!cT.is_valid_element(e)) continue;
        auto i = cT.get_multidimensional_index(e);
        const int m = ra + i[0], n = rb + i[1];
        if (n < N && m < M) D[(size_t) n * M + m] = acc[e];
    }
}

// rem5: the up product with SWIGLU in its epilogue: silu(gate) * up is written to the GLU node (the up product itself is never stored)
template<int NRA, int NRB, int KS, int NSG>
kernel void kernel_rem5_mul_mm_i8d_glu(
        constant ggml_metal_kargs_mul_mm & args,
        device const int8_t * wq,
        device const int8_t * bq,
        device const float  * sw,
        device const float  * sb,
        device       char   * dst,
        constant       int  & nseg,
        device const float  * gate,
        threadgroup  char   * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const int K = args.ne00, M = args.ne0, N = args.ne1, L = K / nseg;
    const int Npad = (N + 127) / 128 * 128;
    const int ra = tgpig.y * NRA, rb = tgpig.x * NRB;
    threadgroup float * tsw = (threadgroup float *) shmem;   // [NRA] row scales of the segment
    threadgroup float * tsb = tsw + NRA;                      // [NRB] token scales of the segment

    auto tA = tensor((device int8_t *) wq, dextents<int32_t, 2>(K, M));
    auto tB = tensor((device int8_t *) bq, dextents<int32_t, 2>(K, Npad));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(NRB, NRA, KS, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<NSG>> mm;
    auto sB0 = tB.template slice<KS, NRB>(0, rb);
    auto sA0 = tA.template slice<KS, NRA>(0, ra);
    auto cT  = mm.template get_destination_cooperative_tensor<decltype(sB0), decltype(sA0), int32_t>();
    constexpr int CAP = NRA*NRB/(NSG*32);
    float acc[CAP];
    for (int e = 0; e < CAP; e++) acc[e] = 0.0f;

    for (int seg = 0; seg < nseg; seg++) {
        if (tiitg < NRA) tsw[tiitg] = sw[(ra + tiitg)*nseg + seg];
        for (int t = tiitg; t < NRB; t += NSG*32) tsb[t] = sb[(rb + t)*nseg + seg];
        for (ushort e = 0; e < cT.get_capacity(); e++) if (cT.is_valid_element(e)) cT[e] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k0 = seg*L; k0 < (seg+1)*L; k0 += KS) {
            auto sB = tB.template slice<KS, NRB>(k0, rb);
            auto sA = tA.template slice<KS, NRA>(k0, ra);
            mm.run(sB, sA, cT);
        }
        for (ushort e = 0; e < cT.get_capacity() && e < CAP; e++) {
            if (!cT.is_valid_element(e)) continue;
            auto i = cT.get_multidimensional_index(e);
            acc[e] += (float) cT[e] * tsw[i[0]] * tsb[i[1]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float * D = (device float *) dst;
    for (ushort e = 0; e < cT.get_capacity() && e < CAP; e++) {
        if (!cT.is_valid_element(e)) continue;
        auto i = cT.get_multidimensional_index(e);
        const int m = ra + i[0], n = rb + i[1];
        if (n < N && m < M) { const float x0 = gate[(size_t) n * M + m]; D[(size_t) n * M + m] = x0 / (1.0f + exp(-x0)) * acc[e]; }
    }
}

#define REM5_I8D_GLU(NRA, NRB, KS, NSG) template [[host_name("kernel_rem5_mul_mm_i8d_glu_" #NRA "_" #NRB "_" #KS "_" #NSG)]] kernel void kernel_rem5_mul_mm_i8d_glu<NRA, NRB, KS, NSG>( \
    constant ggml_metal_kargs_mul_mm &, device const int8_t *, device const int8_t *, device const float *, device const float *, device char *, constant int &, device const float *, threadgroup char *, uint3, ushort);
REM5_I8D_GLU(64, 128, 128, 4)

#define APPL_I8D(NRA, NRB, KS, NSG) template [[host_name("kernel_appl_mul_mm_i8d_" #NRA "_" #NRB "_" #KS "_" #NSG)]] kernel void kernel_appl_mul_mm_i8d<NRA, NRB, KS, NSG>( \
    constant ggml_metal_kargs_mul_mm &, device const int8_t *, device const int8_t *, device const float *, device const float *, device char *, constant int &, threadgroup char *, uint3, ushort);
APPL_I8D(64, 128, 128, 4) APPL_I8D(128, 128, 128, 4) APPL_I8D(128, 128, 128, 8) APPL_I8D(64, 128, 64, 4) APPL_I8D(64, 128, 256, 4)
APPL_I8D(128, 64, 128, 4) APPL_I8D(64, 64, 128, 2) APPL_I8D(128, 128, 64, 8) APPL_I8D(64, 128, 128, 2)

#define APPL_QW(T, BLOCK, NL, DEQ) \
template [[host_name("kernel_appl_quant_w_" #T)]] kernel void kernel_appl_quant_w<BLOCK, NL, DEQ>( \
    constant ggml_metal_kargs_mul_mm &, device const char *, device int8_t *, device float *, constant int &, uint2, ushort, ushort2, ushort, ushort);
APPL_QW(iq2_xxs, block_iq2_xxs, QK_NL, dequantize_iq2_xxs)
APPL_QW(iq2_xs,  block_iq2_xs,  QK_NL, dequantize_iq2_xs)
APPL_QW(iq2_s,   block_iq2_s,   QK_NL, dequantize_iq2_s)
APPL_QW(iq3_xxs, block_iq3_xxs, QK_NL, dequantize_iq3_xxs)
APPL_QW(iq3_s,   block_iq3_s,   QK_NL, dequantize_iq3_s)
APPL_QW(iq1_s,   block_iq1_s,   QK_NL, dequantize_iq1_s)
APPL_QW(iq1_m,   block_iq1_m,   QK_NL, dequantize_iq1_m)
APPL_QW(iq4_xs,  block_iq4_xs,  QK_NL, dequantize_iq4_xs)
APPL_QW(q2_K,    block_q2_K,    QK_NL, dequantize_q2_K)
APPL_QW(q4_K,    block_q4_K,    QK_NL, dequantize_q4_K)
APPL_QW(q8_0,    block_q8_0,    2,     dequantize_q8_0)

#endif // GGML_METAL_HAS_TENSOR (appllama int8)
