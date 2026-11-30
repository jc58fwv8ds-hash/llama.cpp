// Note: this description is outdated
//
// An interface allowing to compute ggml_cgraph with Metal
//
// This is a fully functional interface that extends ggml with GPU support for Apple devices.
// A similar interface can be created for other GPU backends (e.g. Vulkan, CUDA, etc.)
//
// How it works?
//
// As long as your program can create and evaluate a ggml_cgraph on the CPU, you can use this
// interface to evaluate the same graph on the GPU. Instead of using ggml_graph_compute(), you
// use ggml_metal_graph_compute() (or ggml_vulkan_graph_compute(), etc.)
//
// You only need to make sure that all memory buffers that you used during the graph creation
// are mapped to the device memory with the ggml_metal_add_buffer() function. This mapping is
// used during the graph evaluation to determine the arguments of the compute kernels.
//
// Synchronization between device and host memory (for example for input and output tensors)
// is done with the ggml_metal_set_tensor() and ggml_metal_get_tensor() functions.
//

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stddef.h>
#include <stdbool.h>

struct ggml_tensor;
struct ggml_cgraph;

#ifdef __cplusplus
extern "C" {
#endif

//
// backend API
// user-code should use only these functions
//

// TODO: remove in the future
GGML_BACKEND_API ggml_backend_t ggml_backend_metal_init(void);

GGML_BACKEND_API bool ggml_backend_is_metal(ggml_backend_t backend);

GGML_BACKEND_API void ggml_backend_metal_set_abort_callback(ggml_backend_t backend, ggml_abort_callback abort_callback, void * user_data);

// helper to check if the device supports a specific family
// ideally, the user code should be doing these checks
// ref: https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
GGML_BACKEND_API bool ggml_backend_metal_supports_family(ggml_backend_t backend, int family);

// capture all command buffers committed the next time `ggml_backend_graph_compute` is called
GGML_BACKEND_API void ggml_backend_metal_capture_next_compute(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_metal_reg(void);

// appllama: a hook that encodes GGML_OP_CUSTOM nodes on the GPU (the Neural Engine slice's start and join). With
// encoder == NULL it answers whether it takes the node; otherwise it encodes it. id<MTLBuffer> handles and offsets of
// the node's first source and of the node itself are passed as void pointers.
struct ggml_metal_encoder;
typedef bool (*ggml_metal_appl_custom_hook_t)(const struct ggml_tensor * node, struct ggml_metal_encoder * encoder,
        void * src_buf, size_t src_offs, void * dst_buf, size_t dst_offs);
GGML_BACKEND_API void ggml_metal_appl_set_custom_hook(ggml_metal_appl_custom_hook_t hook);
// within a hook: the raw id<MTLComputeCommandEncoder>, and an event signal / wait between two compute encoders
GGML_BACKEND_API void * ggml_metal_appl_encoder_obj(struct ggml_metal_encoder * encoder);
GGML_BACKEND_API void   ggml_metal_appl_encoder_event(struct ggml_metal_encoder * encoder, void * shared_event, uint64_t value, bool wait);
// within a hook: the id<MTLBuffer> and offset of any tensor of the graph (a node's other sources)
GGML_BACKEND_API bool   ggml_metal_appl_buffer_of(const struct ggml_tensor * t, void ** buf, size_t * offs);

#ifdef __cplusplus
}
#endif
