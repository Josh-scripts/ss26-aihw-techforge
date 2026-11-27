# Features

| Feature | Disable Switch | Summary |
| --- | --- | --- |
| `CORE_OPT` | `XTC_NO_CORE_OPT` | Enables PicoRV32 lookahead zero-wait-state TCM/MMIO bus, `BARREL_SHIFTER`, and `ENABLE_FAST_MUL` in `rtl/soc_top.sv`. |
| `SOFTMAX_OPT` | `XTC_NO_SOFTMAX_OPT` | Adds `CUSTOM-2` vector mask (`XMASKZ`) and 4-byte/cycle normalization (`XSMNORM`) instructions and register-resident softmax in `sw/kernels/softmax.c`. |
| `STREAM_MV` | `XTC_NO_STREAM_MV` | Adds `CUSTOM-2` streaming 4-row dot-product engine (`XSDOT4`) reading weights at 16 bytes/cycle from DTCM Port B against register-resident `x` in `V4..V11`. |
| `ATTN_OPT` | `XTC_NO_ATTN_OPT` | Reuses XSDOT4 for attention score and probability-value computation. Reduces repeated vector loads and instruction overhead. Depends on STREAM_MV. |
| `FAST_RQ` | `XTC_NO_FAST_RQ` | Uses parallel low-half and high-half signed multipliers with pipelined requantization, reducing XRQ latency from 10 to 6 cycles while preserving exact arithmetic. |
| `CLOCK_OPT` | `XTC_NO_CLOCK_OPT` | Replaces binary-indexed dual-port CPU register-file reads with one-hot decoding and parallel OR reduction. Reduces clock period from 17.613 ns to 10.592 ns without increasing execution cycles. |
| PROJ16 | XTC_NO_PROJ16 | Sequences four streamed dot products and exact per-group requantization for 64-input projections. Requires STREAM_MV. |
| VSCATTER | XTC_NO_VSCATTER | Transposes a 64-channel value vector into its cache column with masked byte writes. |
| ATTN_UNROLL | XTC_NO_ATTN_UNROLL | Constant-lane attention score and PV loops with cached scales. Requires ATTN_OPT and STREAM_MV. |
| RMS_LOAD | XTC_NO_RMS_LOAD | Loads each RMS input row once and consumes accumulator lane zero. |
