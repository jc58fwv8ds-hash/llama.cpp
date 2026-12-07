#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"

#include <map>
#include <set>
#include <vector>
#include <array>

//
// llama_memory_recurrent
//

// TODO: extract the cache state used for graph computation into llama_memory_recurrent_context_i
//       see the implementation of llama_kv_cache_context_i for an example how to do it
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
        const layer_filter_cb & filter);

    ~llama_memory_recurrent() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    bool prepare(const std::vector<llama_ubatch> & ubatches);

    // find a contiguous slot of memory cells and emplace the ubatch there
    bool find_slot(const llama_ubatch & ubatch);

    bool get_can_shift() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    uint32_t head = 0; // the location where the batch will be placed in the cache (see find_slot())
    uint32_t size = 0; // total number of cells, shared across all sequences
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // number of recurrent-state snapshots per seq for rollback; tensors are widened to (1 + n_rs_seq) groups
    uint32_t n_rs_seq = 0;

    // per-seq rollback index
    std::vector<uint32_t> rs_idx;

    // appllama (APPLLAMA_RS_TAPE=1): the delta-net state is not snapshotted per token. Its rows hold two planes, the
    // state after the last ubatch (0) and the state before it (1), and the tape t_l keeps that ubatch's delta-net inputs
    // (k, v, gate, beta) per token; a rollback reads plane 1 and folds the accepted tokens back in from the tape.
    // The conv state keeps its snapshots (a row is small).
    bool tape = false;
    // per seq: the rollback the next ubatch folds in from the tape (set with rs_idx, and by a restored state)
    std::vector<uint32_t> tape_r;
    // filled by state_write for state_write_data: the delta-net rows to save (plane 1 while a fold is pending) and,
    // per saved cell, its cell index, pending rollback and tape length
    mutable std::vector<uint32_t> appl_s_rows;
    mutable std::vector<std::array<uint32_t, 3>> appl_tape_meta;
    uint32_t tape_len() const { return n_rs_seq + 1; }
    uint32_t tape_row() const;

    void set_rs_idx(llama_seq_id seq_id, uint32_t idx);

    // computed before each graph build
    uint32_t n = 0;

    // first zero-ed state
    int32_t rs_z = -1;

    // TODO: optimize for recurrent state needs
    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // used to know where states should be copied from
        int32_t   src0 = -1; // like src, but only used when setting the inputs (allowing to copy once)
        int32_t   tail = -1;

        // largest rollback whose snapshot the last ubatch guarantees: a ubatch of n <= n_rs_seq + 1 tokens
        // writes snapshots 0..n-1, a longer one only guarantees the final state (ggml_gated_delta_net)
        uint32_t rs_max = 0;

        // tape: the tokens of the ubatch before the current one (its tape is what a rollback replays)
        uint32_t tape_prev = 0;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // per layer
    std::vector<ggml_tensor *> r_l;
    std::vector<ggml_tensor *> s_l;
    // a second conv history that must stay replicated across devices, so it cannot share the r row
    std::vector<ggml_tensor *> p_l;
    std::vector<ggml_tensor *> t_l;   // tape

    // rem5 (REM5_CKPT_CAPTURE, default on): the state after one chosen token of a prompt batch, kept aside so a checkpoint
    // inside the batch costs no second forward pass. One row per cell, like r_l / s_l / p_l. The server asks for the
    // position before a decode (capture_request) and saves the checkpoint from these rows right after it.
    bool capture = false;
    std::vector<ggml_tensor *> cr_l;
    std::vector<ggml_tensor *> cs_l;
    std::vector<ggml_tensor *> cp_l;
    std::vector<llama_pos> cap_req;   // per seq: the position whose state to keep in the next ubatch that holds it, -1 none
    std::vector<llama_pos> cap_pos;   // per seq: the position whose state the capture rows hold, -1 none
    std::vector<uint32_t>  cap_cell;  // per seq: the capture row (the cell the seq was in when captured)
    int32_t cap_c = 0;                // for the ubatch being built: tokens from its end back to the captured one, 0 none

    void capture_request(llama_seq_id seq_id, llama_pos pos);
    llama_pos capture_pos(llama_seq_id seq_id) const;

private:
    //const llama_model & model;
    const llama_hparams & hparams;

    const uint32_t n_seq_max = 1;

    // ggml contexts for the RS cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // true if no layers - can happen if the layer filter removes all layers
    bool is_empty() const;

    size_t total_size() const;

    size_t size_r_bytes() const;
    size_t size_s_bytes() const;
    size_t size_p_bytes() const;

    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count);

    void state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count);
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    // used for errors
    llama_memory_recurrent_context(llama_memory_status status);

    // used to create a full-cache or update context
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    // used to create a batch processing context from a batch
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_memory_recurrent_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_recurrent_context specific API
    //

    uint32_t get_n_rs() const;
    uint32_t get_head() const;
    int32_t  get_rs_z() const;
    uint32_t get_size() const;

    ggml_tensor * get_r_l(int32_t il) const;
    ggml_tensor * get_s_l(int32_t il) const;
    ggml_tensor * get_p_l(int32_t il) const;

    // rem5: the capture rows and how far back from the ubatch end to capture (0 = no capture in this ubatch)
    int32_t       get_capture_c() const;
    ggml_tensor * get_cr_l(int32_t il) const;
    ggml_tensor * get_cs_l(int32_t il) const;
    ggml_tensor * get_cp_l(int32_t il) const;
    ggml_tensor * get_capture_of(const ggml_tensor * t) const; // the capture rows of a cache tensor, or nullptr

    int32_t s_copy(int i) const;

    // tape mode: the delta-net state row a cell reads (plane 1 when it rolls back) and the tape tokens to fold in;
    // call before s_copy, which consumes the rollback index
    bool     is_tape() const;
    uint32_t tape_len() const;
    ggml_tensor * get_t_l(int32_t il) const;
    int32_t  s_copy_tape(int i) const;
    uint32_t tape_replay(int i) const;

private:
    const llama_memory_status status;

    llama_memory_recurrent * mem;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    // TODO: extract all the state like `head` and `n` here
    //

    const bool is_full = false;
};
