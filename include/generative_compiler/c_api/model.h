#ifndef GENERATIVE_COMPILER_C_API_MODEL_H
#define GENERATIVE_COMPILER_C_API_MODEL_H

/*
 * Model-agnostic Generative Compiler Dynamic TensorIR C ABI.
 *
 * Every standalone binary exported by ``generative_compiler.export_program``
 * (targets ``cpu``, ``cuda``, ``universal``, ``wasm``, ``wasm_mt``) exposes
 * this uniform C ABI (default prefix ``gqc_``; configurable via ``prefix``)
 * with zero Python/PyTorch/JAX dependencies.
 *
 * Canonical ``gc_model_*`` typedef aliases are provided alongside the stable
 * ``gqc_model_*`` symbols for clean ``dlopen``/``dlsym`` consumption.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GQC_MODEL_ABI_VERSION 1u
#define GC_MODEL_ABI_VERSION GQC_MODEL_ABI_VERSION

/** Execution backend selector for universal (CPU + lazy CUDA) binaries. */
enum {
  GQC_MODEL_BACKEND_AUTO = 0,
  GQC_MODEL_BACKEND_CPU = 1,
  GQC_MODEL_BACKEND_CUDA = 2,
  GC_MODEL_BACKEND_AUTO = GQC_MODEL_BACKEND_AUTO,
  GC_MODEL_BACKEND_CPU = GQC_MODEL_BACKEND_CPU,
  GC_MODEL_BACKEND_CUDA = GQC_MODEL_BACKEND_CUDA
};

/** Create an execution context for this compiled TensorIR program. */
void* gqc_model_create(void);

/** Destroy an execution context and release all arenas/device resources. */
void gqc_model_destroy(void* ctx);

/** Return static arena size in bytes (compile-time constant). */
size_t gqc_model_static_arena_bytes(void);

/** Return active dynamic workspace size in bytes for the last prepare call. */
size_t gqc_model_dynamic_arena_bytes(void* ctx);

/** Return expected external weights blob size in bytes. */
size_t gqc_model_weights_bytes(void);

/** Load serialized external weights from an in-memory byte buffer. Returns 0 on success. */
int gqc_model_load_weights(void* ctx, const unsigned char* blob, size_t nbytes);

/**
 * Load serialized external weights from disk.
 *
 * When \p weights_path is NULL or empty, discovers ``<library_stem>.weights.bin``
 * alongside the loaded shared object automatically. Returns 0 on success.
 */
int gqc_model_load_weights_file(void* ctx, const char* weights_path);

/**
 * Prepare dynamic workspace layouts for concrete symbolic extents.
 *
 * \p sym_extents has length \p n_syms matching manifest ``symbol_order``.
 * Returns 0 on success.
 */
int gqc_model_prepare(void* ctx, const int32_t* sym_extents, size_t n_syms);

/**
 * Return raw byte pointer to public slot \p slot_id (host pointer on CPU/WASM;
 * device pointer on CUDA). Valid after ``gqc_model_prepare`` succeeds.
 */
unsigned char* gqc_model_slot_ptr(void* ctx, size_t slot_id);

/** Return byte size of public slot \p slot_id for the prepared symbolic extents. */
size_t gqc_model_slot_bytes(void* ctx, size_t slot_id);

/** Return null-terminated compile-time JSON manifest describing symbols and slots. */
const char* gqc_model_manifest_json(void);

/** Return a human-readable diagnostic for the most recent error on \p ctx (or ""). */
const char* gqc_model_last_error(void* ctx);

/** Execute the prepared program reading/writing its internal slot buffers. */
int gqc_model_run(void* ctx);

/**
 * Execute the prepared program with external host buffers bound directly to
 * input/output slots (zero-copy for non-aliasing bindable slots on CPU/WASM;
 * host-staged with CUDA Graph acceleration on CUDA).
 */
int gqc_model_run_bound(void* ctx, size_t n_in, const size_t* in_slots, const void* const* in_ptrs,
                        const size_t* in_bytes, size_t n_out, const size_t* out_slots,
                        void* const* out_ptrs, const size_t* out_bytes);

/**
 * Execute the prepared program with per-buffer host/device residency flags and
 * an optional CUDA stream (``cudaStream_t`` cast to ``void*``).
 *
 * On CPU targets, all buffers must have ``is_device == 0``.
 * On Universal targets, host-only calls execute natively on CPU (zero VRAM)
 * while any ``is_device != 0`` call lazily loads the embedded CUDA payload.
 */
int gqc_model_run_device(void* ctx, size_t n_in, const size_t* in_slots, const void* const* in_ptrs,
                         const size_t* in_bytes, const int* in_is_device, size_t n_out,
                         const size_t* out_slots, void* const* out_ptrs, const size_t* out_bytes,
                         const int* out_is_device, void* cuda_stream, int sync);

/** Callback signature for CPU ``external_call`` FFI functions. */
typedef int (*gqc_ext_cpu_fn)(int n_in, const void* const* in_ptrs, const size_t* in_nbytes,
                              int n_out, void* const* out_ptrs, const size_t* out_nbytes,
                              int n_syms, const int64_t* sym_extents, const uint8_t* opaque,
                              size_t opaque_len);

/** Callback signature for CUDA ``external_call`` FFI functions. */
typedef int (*gqc_ext_cuda_fn)(int n_in, const void* const* in_ptrs, const size_t* in_nbytes,
                               int n_out, void* const* out_ptrs, const size_t* out_nbytes,
                               int n_syms, const int64_t* sym_extents, const uint8_t* opaque,
                               size_t opaque_len, void* cuda_stream);

/** Register a native callback pointer for an ``external_call`` symbol. Returns 0 on success. */
int gqc_model_register_external_fn(void* ctx, const char* symbol, void* fn_ptr);

/* Function-pointer typedefs for clean dlopen/dlsym consumers. */
typedef void* (*gqc_model_create_fn)(void);
typedef void (*gqc_model_destroy_fn)(void*);
typedef size_t (*gqc_model_static_arena_bytes_fn)(void);
typedef size_t (*gqc_model_dynamic_arena_bytes_fn)(void*);
typedef size_t (*gqc_model_weights_bytes_fn)(void);
typedef int (*gqc_model_load_weights_fn)(void*, const unsigned char*, size_t);
typedef int (*gqc_model_load_weights_file_fn)(void*, const char*);
typedef int (*gqc_model_prepare_fn)(void*, const int32_t*, size_t);
typedef unsigned char* (*gqc_model_slot_ptr_fn)(void*, size_t);
typedef size_t (*gqc_model_slot_bytes_fn)(void*, size_t);
typedef const char* (*gqc_model_manifest_json_fn)(void);
typedef const char* (*gqc_model_last_error_fn)(void*);
typedef int (*gqc_model_run_fn)(void*);
typedef int (*gqc_model_run_bound_fn)(void*, size_t, const size_t*, const void* const*,
                                      const size_t*, size_t, const size_t*, void* const*,
                                      const size_t*);
typedef int (*gqc_model_run_device_fn)(void*, size_t, const size_t*, const void* const*,
                                       const size_t*, const int*, size_t, const size_t*,
                                       void* const*, const size_t*, const int*, void*, int);
typedef int (*gqc_model_register_external_fn_fn)(void*, const char*, void*);

/* Canonical generative-compiler function-pointer aliases. */
typedef gqc_model_create_fn gc_model_create_fn;
typedef gqc_model_destroy_fn gc_model_destroy_fn;
typedef gqc_model_static_arena_bytes_fn gc_model_static_arena_bytes_fn;
typedef gqc_model_dynamic_arena_bytes_fn gc_model_dynamic_arena_bytes_fn;
typedef gqc_model_weights_bytes_fn gc_model_weights_bytes_fn;
typedef gqc_model_load_weights_fn gc_model_load_weights_fn;
typedef gqc_model_load_weights_file_fn gc_model_load_weights_file_fn;
typedef gqc_model_prepare_fn gc_model_prepare_fn;
typedef gqc_model_slot_ptr_fn gc_model_slot_ptr_fn;
typedef gqc_model_slot_bytes_fn gc_model_slot_bytes_fn;
typedef gqc_model_manifest_json_fn gc_model_manifest_json_fn;
typedef gqc_model_last_error_fn gc_model_last_error_fn;
typedef gqc_model_run_fn gc_model_run_fn;
typedef gqc_model_run_bound_fn gc_model_run_bound_fn;
typedef gqc_model_run_device_fn gc_model_run_device_fn;
typedef gqc_model_register_external_fn_fn gc_model_register_external_fn_fn;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // GENERATIVE_COMPILER_C_API_MODEL_H
