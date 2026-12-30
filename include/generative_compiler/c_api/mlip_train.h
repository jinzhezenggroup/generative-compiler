#ifndef GENERATIVE_COMPILER_C_API_MLIP_TRAIN_H
#define GENERATIVE_COMPILER_C_API_MLIP_TRAIN_H

/*
 * Versioned Generative Compiler Native MLIP Training & Active-Learning C ABI.
 *
 * Companion to ``mlip_cuda.h`` (which remains 100% unchanged for pure MD
 * inference consumers). A standalone exported training library (<model>.so)
 * exposes these C symbols with ZERO Python, PyTorch, or optimizer runtime
 * dependencies.
 *
 * Design contract:
 *  - Optimizer state (SGD, Adam, L-BFGS, etc.) stays 100% caller-owned.
 *  - Every context handle maintains its own isolated mutable parameter values
 *    and monotonic ``weight_generation`` counter. Updating one context never
 *    affects any other context loaded from the same shared library.
 *  - Inference (``gqc_mlip_train_eval_inference``) and training
 *    (``gqc_mlip_train_step_ef``) on a context always execute against the same
 *    consistent active weight generation; partial/mixed weight generations are
 *    never exposed.
 *  - Weight updates (``gqc_mlip_train_update_params`` and
 *    ``gqc_mlip_train_load_weights_buffer``) validate all parameter IDs,
 *    mutability (rejecting frozen parameters), shapes, dtypes, byte sizes,
 *    integrity checksums, and finiteness BEFORE mutating active buffers. Any
 *    rejected update leaves the previous weight generation completely intact.
 *  - Force and loss conventions match ``build_edge_training_program`` in
 *    ``generative_compiler.mlip._graph_builders``:
 *      * ``edge_grad = dE / d(edge_vec)``
 *      * ``F_i = sum_{e: dst[e] == i} edge_grad[e]
 *              - sum_{e: src[e] == i} edge_grad[e]``
 *      * ``L_ef = w_e * ((E - e_ref) * inv_n)^2
 *               + w_f * (inv_n / 3) * sum_{i,c} (F_{i,c} - f_ref_{i,c})^2``
 *      * Optional directional Hessian loss (when enabled at export time, without
 *        materializing any dense (3N x 3N) Hessian):
 *        ``L_h = (w_h / K) * sum_{k=0}^{K-1} (inv_n / 3)
 *                * sum_{i,c} (hvp^{(k)}_{i,c} - hvp_ref^{(k)}_{i,c})^2``
 *        where ``hvp^{(k)} = -dF/d(edge_vec) . edge_tangents^{(k)}``.
 *  - CUDA stream completion semantics:
 *      * When host output pointers are requested (``outputs_on_device == 0`` or
 *        ``buffers_on_device == 0``, or non-NULL host scalar ``out_loss`` /
 *        ``out_energy``), the runtime synchronizes ``cuda_stream`` before
 *        returning so all host-visible results are immediately ready to read.
 *      * When all requested outputs are device-resident and host scalar outputs
 *        are NULL, kernels are enqueued asynchronously on ``cuda_stream`` and
 *        the caller is responsible for synchronizing ``cuda_stream`` before
 *        reading device outputs.
 *      * ``gqc_mlip_train_update_params`` and
 *        ``gqc_mlip_train_load_weights_buffer`` always complete all device
 *        weight transfers on ``cuda_stream`` before returning.
 *
 * Canonical ``gc_mlip_train_*`` / ``GC_MLIP_TRAIN_*`` type and macro aliases
 * are provided alongside the canonical ``gqc_mlip_train_*`` C ABI functions
 * and ``GQC_MLIP_TRAIN_*`` constants.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GQC_MLIP_TRAIN_ABI_VERSION 1u
#define GC_MLIP_TRAIN_ABI_VERSION GQC_MLIP_TRAIN_ABI_VERSION

#define GQC_MLIP_TRAIN_MAX_NDIM 8
#define GC_MLIP_TRAIN_MAX_NDIM GQC_MLIP_TRAIN_MAX_NDIM

/** Execution backend identifier reported by gqc_mlip_train_capabilities_t::backend. */
enum { GQC_MLIP_TRAIN_BACKEND_CPU = 1u, GQC_MLIP_TRAIN_BACKEND_CUDA = 2u };

/** Capability bitmask reported by gqc_mlip_train_capabilities_t::flags. */
enum {
  /** Supports joint energy+force forward/backward training steps. */
  GQC_MLIP_TRAIN_CAP_EF_TRAIN = 1u << 0,
  /** Supports forward energy+force inference on the same context. */
  GQC_MLIP_TRAIN_CAP_INFERENCE = 1u << 1,
  /** Supports in-place atomic mutable weight updates and generation tracking. */
  GQC_MLIP_TRAIN_CAP_MUTABLE_WEIGHTS = 1u << 2,
  /** Supports GQC_MLIP_GRAD_OVERWRITE output gradient mode. */
  GQC_MLIP_TRAIN_CAP_GRAD_OVERWRITE = 1u << 3,
  /** Supports GQC_MLIP_GRAD_ACCUMULATE (+=) output gradient mode. */
  GQC_MLIP_TRAIN_CAP_GRAD_ACCUMULATE = 1u << 4,
  /** Supports CUDA Graph capture and replay across stable and changed shapes. */
  GQC_MLIP_TRAIN_CAP_CUDA_GRAPH = 1u << 5,
  /** Supports optional directional Hessian-vector-product loss accumulation. */
  GQC_MLIP_TRAIN_CAP_DIRECTIONAL_HESSIAN = 1u << 6,
  /** Supports portable mutable-weight snapshot export/reload buffers. */
  GQC_MLIP_TRAIN_CAP_WEIGHT_SERIALIZE = 1u << 7,
  /** Supports independent isolated contexts from a single loaded shared library. */
  GQC_MLIP_TRAIN_CAP_CONTEXT_ISOLATION = 1u << 8
};

/** Floating-point element dtype selector. */
enum { GQC_MLIP_DTYPE_FP32 = 1, GQC_MLIP_DTYPE_FP64 = 2 };

/** Tensor memory layout selector. */
enum { GQC_MLIP_LAYOUT_ROW_MAJOR = 0 };

/** Memory residency descriptor for gradients and caller buffers. */
enum { GQC_MLIP_MEM_HOST = 0, GQC_MLIP_MEM_DEVICE = 1 };

/** Parameter gradient write mode for gqc_mlip_train_step_ef. */
enum {
  /** Overwrite output gradient buffers with the current step's gradients. */
  GQC_MLIP_GRAD_OVERWRITE = 0,
  /** Accumulate (+=) the current step's gradients into caller-initialized buffers. */
  GQC_MLIP_GRAD_ACCUMULATE = 1
};

/** Structured error codes returned by gqc_mlip_train_* functions (0 = success). */
enum {
  GQC_MLIP_TRAIN_OK = 0,
  GQC_MLIP_TRAIN_ERR_INVALID_ARG = -1,
  GQC_MLIP_TRAIN_ERR_BAD_PARAM_ID = -2,
  GQC_MLIP_TRAIN_ERR_FROZEN_PARAM = -3,
  GQC_MLIP_TRAIN_ERR_SHAPE_MISMATCH = -4,
  GQC_MLIP_TRAIN_ERR_DTYPE_MISMATCH = -5,
  GQC_MLIP_TRAIN_ERR_SIZE_MISMATCH = -6,
  GQC_MLIP_TRAIN_ERR_NON_FINITE = -7,
  GQC_MLIP_TRAIN_ERR_IO = -8,
  GQC_MLIP_TRAIN_ERR_RUNTIME = -9,
  GQC_MLIP_TRAIN_ERR_UNSUPPORTED = -10,
  GQC_MLIP_TRAIN_ERR_BUFFER_TOO_SMALL = -11,
  GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS = -12
};

/** Immutable compile-time capabilities and metadata for a training library. */
typedef struct gqc_mlip_train_capabilities_t {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t backend;
  uint32_t flags;
  int32_t float_dtype;
  int32_t n_params;
  int32_t n_trainable_params;
  int32_t n_frozen_params;
  int32_t has_dst_type;
  int32_t has_directional_hessian;
  const char* model_id;
  const char* architecture;
  const char* precision_mode;
  uint64_t initial_weights_bytes;
  const char* initial_weights_sha256;
  uint64_t weight_snapshot_bytes;
  uint64_t required_scratch_bytes;
} gqc_mlip_train_capabilities_t;

/** Stable descriptor for one model parameter (trainable or frozen). */
typedef struct gqc_mlip_param_desc_t {
  uint32_t struct_size;
  int32_t param_id;
  const char* name;
  int32_t ndim;
  int64_t shape[GQC_MLIP_TRAIN_MAX_NDIM];
  uint64_t numel;
  uint64_t nbytes;
  int32_t dtype;
  int32_t layout;
  /** -1 if untied; >= 0 shared group ID when used across multiple branches or aliases. */
  int32_t tied_group_id;
  /** -1 if canonical or untied; >= 0 canonical param_id when this entry is a tied alias. */
  int32_t tied_to_param_id;
  /** Number of distinct model branches/expressions consuming this parameter. */
  int32_t tie_use_count;
  int32_t is_trainable;
  int32_t is_frozen;
  /** Default/native gradient residency (GQC_MLIP_MEM_HOST or GQC_MLIP_MEM_DEVICE). */
  int32_t grad_location;
  /** Persistent scratch bytes reserved per context for this parameter and its gradient. */
  uint64_t required_scratch_bytes;
} gqc_mlip_param_desc_t;

/** Edge-graph atomic configuration batch shared by inference and training steps. */
typedef struct gqc_mlip_train_edge_batch_t {
  uint32_t struct_size;
  int32_t n_atoms;
  int32_t n_edges;
  /** Contiguous edge vectors [n_edges, 3] in model float_dtype. */
  const void* edge_vec;
  /** Destination atom indices [n_edges] in [0, n_atoms). */
  const int64_t* dst_idx;
  /** Source atom indices [n_edges] in [0, n_atoms). */
  const int64_t* src_idx;
  /** Optional per-atom species indices [n_atoms] (NULL if model has no dst_type). */
  const int64_t* dst_type;
  /** 0 = host pointers (CUDA uploads automatically), 1 = device pointers. */
  int32_t inputs_on_device;
  /** 0 = assume model float_dtype, or explicit GQC_MLIP_DTYPE_* for strict checking. */
  int32_t float_dtype;
} gqc_mlip_train_edge_batch_t;

/** Optional directional Hessian-vector-product supervision config (zero dense Hessian). */
typedef struct gqc_mlip_train_directional_hessian_t {
  uint32_t struct_size;
  /** Number of directional probe vectors K (0 disables directional Hessian term). */
  int32_t n_directions;
  /** Edge-space tangents [K, n_edges, 3] in model float_dtype. */
  const void* edge_tangents;
  /** Reference directional HVPs [K, n_atoms, 3] in model float_dtype. */
  const void* hvp_ref;
  /** Scalar loss weight w_h applied to mean-over-directions directional HVP MSE. */
  double w_h;
  /** 0 = host pointers, 1 = device pointers. */
  int32_t inputs_on_device;
} gqc_mlip_train_directional_hessian_t;

/** Loss targets, weights, and gradient accumulation configuration for train_step_ef. */
typedef struct gqc_mlip_train_step_config_t {
  uint32_t struct_size;
  double e_ref;
  /** Reference atomic forces [n_atoms, 3] in model float_dtype. */
  const void* f_ref;
  double w_e;
  double w_f;
  /** Energy/force normalization factor (if <= 0.0, defaults to 1.0 / n_atoms). */
  double inv_n;
  /** GQC_MLIP_GRAD_OVERWRITE (0) or GQC_MLIP_GRAD_ACCUMULATE (1). */
  int32_t grad_mode;
  /** 0 = f_ref, out_forces, and grad_ptrs reside on host; 1 = on device (CUDA only). */
  int32_t buffers_on_device;
  /** Optional directional Hessian supervision config (NULL to disable). */
  const gqc_mlip_train_directional_hessian_t* directional_hessian;
} gqc_mlip_train_step_config_t;

/** Output targets for one joint E/F (+ optional directional Hessian) training step. */
typedef struct gqc_mlip_train_step_output_t {
  uint32_t struct_size;
  /** Host scalar receiving total loss (optional, may be NULL). */
  double* out_loss;
  /** Host scalar receiving predicted total energy (optional, may be NULL). */
  double* out_energy;
  /** Optional [n_atoms, 3] buffer receiving assembled atomic forces in model float_dtype. */
  void* out_forces;
  /**
   * Optional array of length n_grads naming the trainable param_id for each
   * grad_ptrs[k]. If NULL, grad_ptrs must contain n_trainable_params entries in
   * canonical trainable order (param_id 0 .. n_trainable_params - 1).
   */
  const int32_t* grad_param_ids;
  /** Array of length n_grads of writable gradient buffers in model float_dtype. */
  void* const* grad_ptrs;
  int32_t n_grads;
} gqc_mlip_train_step_output_t;

/** One parameter mutation entry inside an atomic gqc_mlip_train_update_params batch. */
typedef struct gqc_mlip_param_update_t {
  uint32_t struct_size;
  int32_t param_id;
  int32_t ndim;
  /** Shape array of length ndim (may be NULL iff ndim == 0). */
  const int64_t* shape;
  int32_t dtype;
  uint64_t nbytes;
  /** Replacement parameter data in row-major order. */
  const void* data;
  /** 0 = host pointer, 1 = device pointer (CUDA backend only). */
  int32_t data_on_device;
} gqc_mlip_param_update_t;

/** Runtime counters for observability, isolation auditing, and CUDA Graph verification. */
typedef struct gqc_mlip_train_stats_t {
  uint32_t struct_size;
  uint64_t weight_generation;
  uint64_t inference_calls;
  uint64_t train_step_calls;
  uint64_t weight_updates;
  uint64_t rejected_updates;
  uint64_t cuda_graph_captures;
  uint64_t cuda_graph_replays;
} gqc_mlip_train_stats_t;

typedef struct gqc_mlip_train_context_t* gqc_mlip_train_handle_t;

/* Canonical generative-compiler C type aliases (zero-overhead ABI equivalence). */
typedef gqc_mlip_train_capabilities_t gc_mlip_train_capabilities_t;
typedef gqc_mlip_param_desc_t gc_mlip_param_desc_t;
typedef gqc_mlip_train_edge_batch_t gc_mlip_train_edge_batch_t;
typedef gqc_mlip_train_directional_hessian_t gc_mlip_train_directional_hessian_t;
typedef gqc_mlip_train_step_config_t gc_mlip_train_step_config_t;
typedef gqc_mlip_train_step_output_t gc_mlip_train_step_output_t;
typedef gqc_mlip_param_update_t gc_mlip_param_update_t;
typedef gqc_mlip_train_stats_t gc_mlip_train_stats_t;
typedef gqc_mlip_train_handle_t gc_mlip_train_handle_t;

/** Return static immutable capabilities and metadata for this compiled training library. */
const gqc_mlip_train_capabilities_t* gqc_mlip_train_get_capabilities(void);

/** Return total number of declared parameters (trainable + frozen). */
int32_t gqc_mlip_train_param_count(void);

/** Populate \p out_desc for parameter \p index in [0, param_count()). */
int32_t gqc_mlip_train_param_desc(int32_t index, gqc_mlip_param_desc_t* out_desc);

/** Look up a parameter's stable param_id by exact name; returns -1 if not found. */
int32_t gqc_mlip_train_find_param(const char* name);

/**
 * Create an independent training/inference context and load external weights.
 *
 * If \p weights_path is NULL or empty, locates ``<library_stem>.weights.bin``
 * next to the loaded shared library automatically. Initial weight_generation is 1.
 */
int32_t gqc_mlip_train_create(const char* weights_path, gqc_mlip_train_handle_t* out_handle);

/**
 * Create a new independent context initialized with \p src_handle's current
 * active weight generation and parameter values. Subsequent updates to either
 * context remain completely isolated.
 */
int32_t gqc_mlip_train_clone(gqc_mlip_train_handle_t src_handle,
                             gqc_mlip_train_handle_t* out_handle);

/** Destroy a context and release all host/device/CUDA Graph resources. */
void gqc_mlip_train_destroy(gqc_mlip_train_handle_t handle);

/** Return the context's monotonic active weight generation counter (0 if handle is NULL). */
uint64_t gqc_mlip_train_weight_generation(gqc_mlip_train_handle_t handle);

/** Populate runtime execution and CUDA Graph statistics for \p handle. */
int32_t gqc_mlip_train_get_stats(gqc_mlip_train_handle_t handle, gqc_mlip_train_stats_t* out_stats);

/**
 * Evaluate forward energy and assembled conservative atomic forces on \p handle
 * using its current active weight generation.
 */
int32_t gqc_mlip_train_eval_inference(gqc_mlip_train_handle_t handle,
                                      const gqc_mlip_train_edge_batch_t* batch, double* out_energy,
                                      void* out_forces, int32_t outputs_on_device,
                                      void* cuda_stream);

/**
 * Execute one single-rank joint energy+force (+ optional directional Hessian)
 * training step returning scalar loss, predicted energy, assembled forces, and
 * gradients for requested trainable parameters.
 */
int32_t gqc_mlip_train_step_ef(gqc_mlip_train_handle_t handle,
                               const gqc_mlip_train_edge_batch_t* batch,
                               const gqc_mlip_train_step_config_t* config,
                               const gqc_mlip_train_step_output_t* output, void* cuda_stream);

/** Copy the current active values of parameter \p param_id (trainable or frozen) into \p out_data.
 */
int32_t gqc_mlip_train_get_param(gqc_mlip_train_handle_t handle, int32_t param_id, void* out_data,
                                 uint64_t out_nbytes, int32_t out_on_device, void* cuda_stream);

/**
 * Atomically validate and commit one or more mutable parameter updates on \p handle.
 *
 * All entries are validated (ID, trainable flag, uniqueness, ndim, shape, dtype,
 * byte size, and finiteness of every element) BEFORE any active buffer is mutated.
 * On success, increments weight_generation by 1 and refreshes active device/derived
 * buffers across both inference and training sub-runtimes. On failure, returns a
 * negative GQC_MLIP_TRAIN_ERR_* code and leaves weight_generation and all active
 * parameters completely unchanged.
 */
int32_t gqc_mlip_train_update_params(gqc_mlip_train_handle_t handle,
                                     const gqc_mlip_param_update_t* updates, int32_t n_updates,
                                     void* cuda_stream);

/**
 * Serialize all current trainable parameter values on \p handle into a portable,
 * checksummed snapshot buffer (\p buf_nbytes >= capabilities->weight_snapshot_bytes).
 */
int32_t gqc_mlip_train_export_weights_buffer(gqc_mlip_train_handle_t handle, void* out_buf,
                                             uint64_t buf_nbytes, uint64_t* out_written_bytes);

/**
 * Validate and atomically restore trainable parameters on \p handle from a
 * snapshot buffer produced by gqc_mlip_train_export_weights_buffer.
 *
 * Rejects corrupt, truncated, wrong-schema, or non-finite snapshots without
 * modifying the active weight generation. Increments weight_generation on success.
 */
int32_t gqc_mlip_train_load_weights_buffer(gqc_mlip_train_handle_t handle, const void* buf,
                                           uint64_t buf_nbytes, void* cuda_stream);

/** Return a human-readable diagnostic for the most recent error on \p handle (or global). */
const char* gqc_mlip_train_last_error(gqc_mlip_train_handle_t handle);

/* Function-pointer typedefs for clean dlopen/dlsym consumers. */
typedef const gqc_mlip_train_capabilities_t* (*gqc_mlip_train_get_capabilities_fn)(void);
typedef int32_t (*gqc_mlip_train_param_count_fn)(void);
typedef int32_t (*gqc_mlip_train_param_desc_fn)(int32_t, gqc_mlip_param_desc_t*);
typedef int32_t (*gqc_mlip_train_find_param_fn)(const char*);
typedef int32_t (*gqc_mlip_train_create_fn)(const char*, gqc_mlip_train_handle_t*);
typedef int32_t (*gqc_mlip_train_clone_fn)(gqc_mlip_train_handle_t, gqc_mlip_train_handle_t*);
typedef void (*gqc_mlip_train_destroy_fn)(gqc_mlip_train_handle_t);
typedef uint64_t (*gqc_mlip_train_weight_generation_fn)(gqc_mlip_train_handle_t);
typedef int32_t (*gqc_mlip_train_get_stats_fn)(gqc_mlip_train_handle_t, gqc_mlip_train_stats_t*);
typedef int32_t (*gqc_mlip_train_eval_inference_fn)(gqc_mlip_train_handle_t,
                                                    const gqc_mlip_train_edge_batch_t*, double*,
                                                    void*, int32_t, void*);
typedef int32_t (*gqc_mlip_train_step_ef_fn)(gqc_mlip_train_handle_t,
                                             const gqc_mlip_train_edge_batch_t*,
                                             const gqc_mlip_train_step_config_t*,
                                             const gqc_mlip_train_step_output_t*, void*);
typedef int32_t (*gqc_mlip_train_get_param_fn)(gqc_mlip_train_handle_t, int32_t, void*, uint64_t,
                                               int32_t, void*);
typedef int32_t (*gqc_mlip_train_update_params_fn)(gqc_mlip_train_handle_t,
                                                   const gqc_mlip_param_update_t*, int32_t, void*);
typedef int32_t (*gqc_mlip_train_export_weights_buffer_fn)(gqc_mlip_train_handle_t, void*, uint64_t,
                                                           uint64_t*);
typedef int32_t (*gqc_mlip_train_load_weights_buffer_fn)(gqc_mlip_train_handle_t, const void*,
                                                         uint64_t, void*);
typedef const char* (*gqc_mlip_train_last_error_fn)(gqc_mlip_train_handle_t);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* GENERATIVE_COMPILER_C_API_MLIP_TRAIN_H */
