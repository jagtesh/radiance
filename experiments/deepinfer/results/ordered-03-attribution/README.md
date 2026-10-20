# BF16 side-projection overlap attribution

The GDN input projection and BF16 a|b projection read the normalized input independently; their fused recurrent/convolution consumer reads both. Source: [projection issue order](../../../../arch/common/rad_block_gdn_fp8.h#L443), [consumer inputs](../../../../arch/common/rad_block_gdn_fp8.h#L394). The traces show overlapping dispatch intervals consistent with this dependency structure.

In the four-step baseline trace, 192 target BF16 calls sum to **15.909 ms**; **14.974 ms (94.12%)** lies inside the same-step target MXFP4 interval union. The remaining **0.935 ms** is uncovered interval time, not a guaranteed optimization budget.

All 192 BF16 calls immediately follow an MXFP4 dispatch in submission order. BF16 completion minus that projection completion has median **5.24 µs** (range 2.52–7.08 µs). Full per-pair timestamps are saved in [measurements.json](measurements.json).

An isolated native ~6 µs BF16 call and a concurrent traced ~83 µs interval measure different execution conditions. The interval overlap offers a concrete reason isolated improvements may translate poorly to serving: the downstream consumer waits for both branches. It does not prove why either interval is long, which branch remains critical after optimization, or how much model time can be saved. No occupancy, bandwidth-stall, or causal contention claim follows from these timestamps.

| Trace | BF16 calls | BF16 sum ms | Covered % | Uncovered ms |
|---|---:|---:|---:|---:|
| [block-transport-native-trace-baseline-r0](../device-proposals/diagnostics/block-transport-native-trace-baseline-r0/completion-trace.json) | 192 | 15.889 | 94.87 | 0.815 |
| [block-transport-native-trace-device-r0](../device-proposals/diagnostics/block-transport-native-trace-device-r0/completion-trace.json) | 192 | 15.846 | 95.26 | 0.751 |
| [mxfp4-expanded-trace-baseline](../mxfp4-expanded-trace/diagnostics/mxfp4-expanded-trace-baseline/completion-trace.json) | 192 | 15.909 | 94.12 | 0.935 |
| [mxfp4-expanded-trace-draft-only](../mxfp4-expanded-trace/diagnostics/mxfp4-expanded-trace-draft-only/completion-trace.json) | 192 | 15.681 | 95.43 | 0.716 |
| [mxfp4-expanded-trace-dual-wide](../mxfp4-expanded-trace/diagnostics/mxfp4-expanded-trace-dual-wide/completion-trace.json) | 192 | 15.547 | 95.13 | 0.757 |
| [mxfp4-expanded-trace-target-only](../mxfp4-expanded-trace/diagnostics/mxfp4-expanded-trace-target-only/completion-trace.json) | 192 | 15.517 | 95.36 | 0.720 |
| [mxfp4-expanded-trace-wide](../mxfp4-expanded-trace/diagnostics/mxfp4-expanded-trace-wide/completion-trace.json) | 192 | 15.693 | 94.27 | 0.899 |

Trace signal overhead applies. These are cumulative dispatch intervals, not a partition of wall time. The saved native specialization result and model comparison remain separate evidence; neutral serving results do not exhaust BF16 optimization opportunities.
