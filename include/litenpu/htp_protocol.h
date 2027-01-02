#ifndef LITENPU_HTP_PROTOCOL_H
#define LITENPU_HTP_PROTOCOL_H

/* Pure C11 / C++17 wire protocol shared between the Host runtime and the
 * Qualcomm Hexagon DSP (HTP) skeleton, modeled on ggml-hexagon/htp/htp-ops.h.
 */

#include <stdint.h>

#ifdef __cplusplus
#include <type_traits>
extern "C" {
#endif

#define HTP_PROTOCOL_VERSION 1u

#define HTP_MAX_DIMS 4
#define HTP_MAX_OP_PARAMS 8
#define HTP_MAX_OP_INPUTS 6
#define HTP_MAX_OP_OUTPUTS 2

enum HtpStatus {
  HTP_STATUS_OK = 1,
  HTP_STATUS_INTERNAL_ERR = 2,
  HTP_STATUS_NO_SUPPORT = 3,
  HTP_STATUS_INVAL_PARAMS = 4,
  HTP_STATUS_VTCM_TOO_SMALL = 5,
};

enum HtpDataType {
  HTP_TYPE_F32 = 0,
  HTP_TYPE_F16 = 1,
  HTP_TYPE_BF16 = 2,
  HTP_TYPE_Q8_0 = 3,
  HTP_TYPE_Q4_0 = 4,
  HTP_TYPE_I32 = 5,
  HTP_TYPE_Q4_K = 6,
  HTP_TYPE_Q5_K = 7,
  HTP_TYPE_Q6_K = 8,
  HTP_TYPE_Q4_1 = 9,
  HTP_TYPE_Q5_0 = 10,
  HTP_TYPE_Q5_1 = 11,
  HTP_TYPE_Q2_K = 12,
  HTP_TYPE_Q3_K = 13,
  HTP_TYPE_IQ4_NL = 14,
  HTP_TYPE_IQ4_XS = 15,
  HTP_TYPE_IQ1_S = 16,
  HTP_TYPE_IQ1_M = 17,
  HTP_TYPE_IQ2_XXS = 18,
  HTP_TYPE_IQ2_XS = 19,
  HTP_TYPE_IQ2_S = 20,
  HTP_TYPE_IQ3_XXS = 21,
  HTP_TYPE_IQ3_S = 22,
  HTP_TYPE_TQ1_0 = 23,
  HTP_TYPE_TQ2_0 = 24,
  HTP_TYPE_MXFP4 = 25,
};

enum HtpOpCode {
  HTP_OP_NOP = 0,
  HTP_OP_ADD = 1,
  HTP_OP_MUL = 2,
  HTP_OP_SCALE = 3,
  HTP_OP_CPY = 4,
  HTP_OP_GET_ROWS = 5,
  HTP_OP_SET_ROWS = 6,
  HTP_OP_RMS_NORM = 7,
  HTP_OP_RMS_NORM_MUL = 8,
  HTP_OP_UNARY_SILU = 9,
  HTP_OP_GLU_SWIGLU = 10,
  HTP_OP_MUL_MAT = 11,
  HTP_OP_ROPE = 12,
  HTP_OP_SOFTMAX = 13,
  HTP_OP_FLASH_ATTN = 14,
  HTP_OP_FLASH_ATTN_RUNS = 15,  // src: q, k, v, runs [2, n_runs], rows [3, n_tokens], optional sinks [n_heads]; params[0]: scale, params[1]: soft cap
  HTP_OP_ROPE_POS = 16,         // src: x, positions [n_tokens], optional freq_factors; params as HTP_OP_ROPE
  HTP_OP_LAYER_NORM = 17,       // src: x; params[0]: eps
  HTP_OP_UNARY_GELU = 18,       // src: x
  HTP_OP_UNARY_TANH = 19,       // src: x
  HTP_OP_UNARY_GELU_ERF = 20,   // src: x
  HTP_OP_UNARY_SIGMOID = 21,    // src: x
  HTP_OP_UNARY_QUICK_GELU = 22,  // src: x
  HTP_OP_CLAMP = 23,            // src: x; params[0]: lowest value, params[1]: highest value
  // src: scores [n_experts, n_tokens], optional bias [n_experts]; dst: ids [n_selected, n_tokens], weights [n_selected, n_tokens];
  // params[0]: ExpertGating, params[1]: normalize, params[2]: scale, params[3]: number of groups, params[4]: number of
  // groups used
  HTP_OP_SELECT_EXPERTS = 24,
  HTP_OP_MUL_MAT_ID = 25,       // src: weights [n_in, n_out, n_experts], x [n_in, 1 or n_selected, n_tokens], ids
  HTP_OP_SUM_EXPERTS = 26,      // src: x [n, n_selected, n_tokens], weights [n_selected, n_tokens]
  HTP_OP_SLICE_ROWS = 27,       // src: x; params[0]: the first value of each row that is copied
  HTP_OP_JOIN_ROWS = 28,        // src: a, b
  HTP_OP_UNARY_RELU = 29,       // src: x
  HTP_OP_UNARY_EXP = 30,        // src: x
  HTP_OP_SUM_ROWS = 31,         // src: x
  // The next three also read their second dst, the states. runs is as in SequenceStateParams.
  HTP_OP_CAUSAL_CONV = 32,      // src: x, kernel, runs; dst: out, states
  HTP_OP_SELECTIVE_SCAN = 33,   // src: x, step, a, b, c, runs; dst: out, states
  HTP_OP_RWKV7_SCAN = 34,       // src: r, w, k, v, a and b joined by HTP_OP_JOIN_ROWS, runs; dst: out, states
  HTP_OP_FLASH_ATTN_ALIBI = 35,  // src: q, k, v, runs [2, n_runs], rows [4, n_tokens], positions [n_rows]; params[0]: scale, [1]: max_bias
  HTP_OP_COUNT
};

enum HtpPowerMode {
  HTP_POWER_LOW_POWER_SAVER = 0,
  HTP_POWER_POWER_SAVER = 1,
  HTP_POWER_HIGH_POWER_SAVER = 2,
  HTP_POWER_LOW_BALANCED = 3,
  HTP_POWER_BALANCED = 4,
  HTP_POWER_HIGH_PERFORMANCE = 5,
  HTP_POWER_SUSTAINED_HIGH_PERFORMANCE = 6,
  HTP_POWER_BURST = 7,
};

enum HtpTensorFlags {
  HTP_TENSOR_NONE = 0,
  HTP_TENSOR_WEIGHT = (1u << 0),
  HTP_TENSOR_TILED = (1u << 1),
  HTP_TENSOR_OUTPUT = (1u << 2),
};

enum HtpBufFlags {
  HTP_BUF_NONE = 0,
  HTP_BUF_EXTENDED = (1u << 0),
  HTP_BUF_WEIGHTS = (1u << 1),
};

enum HtpOpFlags {
  HTP_OPFLAG_NONE = 0,
  HTP_OPFLAG_FUSED = (1u << 0),
  HTP_OPFLAG_USE_HMX = (1u << 1),
  HTP_OPFLAG_USE_HVX = (1u << 2),
};

enum HtpProfilerMode {
  HTP_PROF_DISABLED = 0,
  HTP_PROF_BASIC = 1,
};

#define HTP_INVALID_TENSOR_INDEX UINT16_MAX

typedef struct HtpBufDesc {
  uint64_t base;
  uint64_t size;
  uint32_t flags;
  int32_t fd;
} HtpBufDesc;

typedef struct HtpTensorDesc {
  uint64_t data_offset;
  uint32_t size_bytes;
  uint32_t flags;
  uint32_t type;
  uint16_t buf_index;
  uint16_t tensor_index;
  uint32_t ne[HTP_MAX_DIMS];
  uint32_t nb[HTP_MAX_DIMS];
} HtpTensorDesc;

typedef struct HtpOpDesc {
  uint32_t opcode;
  uint32_t flags;
  int32_t params[HTP_MAX_OP_PARAMS];
  uint16_t src[HTP_MAX_OP_INPUTS];
  uint16_t dst[HTP_MAX_OP_OUTPUTS];
} HtpOpDesc;

typedef struct HtpProfDesc {
  uint64_t cycles;
  uint32_t usec;
  uint16_t opcode;
  uint8_t used_hmx;
  uint8_t used_hvx;
} HtpProfDesc;

// The operations of a batch have to run in order, each after the one before is done. Different tensors can use the same
// bytes at different times, so the tensor indices do not show all dependencies between operations.
typedef struct HtpOpBatchReq {
  uint64_t seq;
  uint32_t n_bufs;
  uint32_t n_tensors;
  uint32_t n_ops;
  uint32_t profiler_mode;
} HtpOpBatchReq;

typedef struct HtpOpBatchRsp {
  uint64_t seq;
  uint32_t status;
  uint32_t reserved;
  uint64_t total_cycles;
  uint64_t total_usec;
} HtpOpBatchRsp;

#ifdef __cplusplus
}  /* extern "C" */

static_assert(std::is_standard_layout_v<HtpBufDesc>, "HtpBufDesc must be standard-layout");
static_assert(std::is_trivially_copyable_v<HtpBufDesc>, "HtpBufDesc must be trivially copyable");
static_assert(std::is_standard_layout_v<HtpTensorDesc>, "HtpTensorDesc must be standard-layout");
static_assert(std::is_trivially_copyable_v<HtpTensorDesc>, "HtpTensorDesc must be trivially copyable");
static_assert(std::is_standard_layout_v<HtpOpDesc>, "HtpOpDesc must be standard-layout");
static_assert(std::is_trivially_copyable_v<HtpOpDesc>, "HtpOpDesc must be trivially copyable");
static_assert(std::is_standard_layout_v<HtpProfDesc>, "HtpProfDesc must be standard-layout");
static_assert(std::is_trivially_copyable_v<HtpProfDesc>, "HtpProfDesc must be trivially copyable");
static_assert(std::is_standard_layout_v<HtpOpBatchReq>, "HtpOpBatchReq must be standard-layout");
static_assert(std::is_trivially_copyable_v<HtpOpBatchReq>, "HtpOpBatchReq must be trivially copyable");
static_assert(std::is_standard_layout_v<HtpOpBatchRsp>, "HtpOpBatchRsp must be standard-layout");
static_assert(std::is_trivially_copyable_v<HtpOpBatchRsp>, "HtpOpBatchRsp must be trivially copyable");
#endif

#endif  /* LITENPU_HTP_PROTOCOL_H */
