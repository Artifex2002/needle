# CPU runtime hardening gate

The four requested generic runtime issues are fixed and regression-tested. This
is a correctness result; no performance gain is claimed for these changes.

| Issue | Implemented mechanism | Evidence |
| --- | --- | --- |
| Declined queues starve executable peers | Scheduler compares executable-head age, retaining declined-row age. Fully blocked nodes are skipped for both policies. Raw-head age bounds avoid preparing every node in the ordinary oldest-first case. | `test_fully_declined_node_cannot_starve_ready_peer`, `test_declined_head_cannot_lend_age_to_younger_executable_rows` |
| Retained results can exceed capacity | Reserve a terminal-result slot before initialization/admission; release only on collection, including failed/cancelled results. Pending cancellation waits in the bounded pending queue when result capacity is full. | `test_retained_bound_reserves_slots_for_all_active_completions`, pending/many-cancellation tests |
| Compatible tensors go through host conversion | Matching device/dtype returns a detached view; owned snapshots use same-device copies. Incompatible conversions retain their explicit host fallback. | `test_state_snapshots_and_staged_inputs_cannot_mutate_committed_values` forbids Tensor/NDArray `.numpy()` in state read/write/commit |
| Mutable reads bypass transaction rollback | State ingress, staged inputs and public reads/debug snapshots own independent tensors; shared inputs are captured once at engine ingress; committed handles expire. Allocate scratch resets before mutating committed values. | Snapshot/history/shared ownership, failed-forward retry and atomic reset tests |

Source: `needle_implementation/python/needle/runtime/{scheduler,engine,state,device}.py`.
Regressions: `needle_implementation/tests/runtime/test_hardening.py`.
[Negative-control record](results/cpu_acceptance/hardening.control.json) and
[full output](results/cpu_acceptance/hardening.unfixed.txt) show **15 failures,
2 passes on c8d690c**, before the fixes. All 17 hardening cases pass on native
CPU afterward; the complete runtime suite including numerical-policy tests
passes 125 cases there. Full combined suites: NumPy 337 passed/1 skipped; NDArray
408 passed/7 skipped.

The first native full-suite run under simultaneous CPU reference/rollout work
had one timing-only failure: `test_real_idle_waits_for_arrivals` measured idle
0.01758s below its 0.02s threshold, with wall time 0.04879s above its 0.04s
threshold. After the concurrent campaigns ended, the full native suite passed
in 7.14s; no timing-test assertions were changed. NumPy's final suite passed in
4.06s. Skips are existing backend/dtype/device cases; legacy course suites still
have the previously documented optional-data/mugrade limitations.

The contract has costs: `max_retained < max_active` restricts effective active
concurrency, and state snapshots require device copies, especially for history
reads. DIAMOND declares no StateSpec and carries its histories on graph edges,
so the state-copy change does not add copies to that model path. The common
scheduler selection path still prepares one node, but its overhead was not
benchmarked in this correctness campaign. These CPU tests do not establish
CUDA or multi-process/distributed runtime correctness.
