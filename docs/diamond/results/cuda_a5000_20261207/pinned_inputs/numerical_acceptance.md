# Numerical acceptance policy: declared before the expanded campaign

The target is the pinned Breakout observation denoiser and supplied-noise Euler
rollout, implemented independently in Needle. Bitwise identity with one CPU
framework reduction order is a separate diagnostic, not mathematical identity:
the original model itself changes pixel bins between float32/float64 and batch
shapes (see a3_precision.md). The original strict comparisons stay in reports.

For each denoiser invocation on exactly identical noisy frame, history, actions,
sigma and float32 checkpoint values:

1. Evaluate the original implementation in float32 and a float64 shadow with
   the same float32-prepared inputs/weights promoted unchanged. Float64 is a
   precision oracle, not exact-real arithmetic.
2. Retain the original base tolerance **atol=1e-5, rtol=1e-4**. For raw outputs
   and the pre-quantization prediction, compare Needle against the float64 shadow
   with a per-element budget `base_tolerance(reference64) + abs(reference32-reference64)`.
   The added term is observed reference precision uncertainty, not a tuned
   global tolerance. Also report the unchanged Needle/reference32 strict result.
3. Quantize the float64 prediction's interval plus/minus that budget. Needle's
   code must be inside that interval and differ from the float32 reference by
   **at most one code**. Reject nonfinite values or a budget reaching a full
   normalized bin (2/255). Far-from-boundary wrong codes must fail.
4. Use reference replay on Needle's own rollout states to test the local model
   mapping independently of propagated quantization differences. No reference
   value enters Needle inference. Record free-rollout differences separately;
   they are not hidden by a corrected/teacher-forced production path.
5. Require exact supplied-noise/schedule/history/action protocol and exact
   runtime/standalone and batched/isolated Needle checks. Existing isolated Euler
   arithmetic and image-operation fixtures remain required.

The expanded campaign covers two pinned real ALE gameplay windows, two new
synthetic seeds and eight-frame rollouts on native CPU and NumPy. Record both
accepted precision-aware checks and strict failures. This closes an explicitly
scoped numerical implementation gate if it passes; it does not turn strict pixel
failures into passes or establish Atari reward, policy performance, arbitrary
rollout length, other checkpoints or CUDA correctness.
