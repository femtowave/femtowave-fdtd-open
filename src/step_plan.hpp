#pragma once
// =============================================================================
// Run options for the time loop, and its observation / cancellation point.
//
// Three uses need to see the loop while it runs and to stop it early:
//   inverse design   an optimisation loop stops once the target is reached or the run clearly diverges
//   Python binding   Ctrl-C must stop the run instead of waiting for it to finish
//   auto-stop        stop when the residual energy drops below a threshold
// All three need only two things: a callback every N steps, and a way to request a stop.
//
// Execution is still eager (no CUDA Graph here); expressing one step as something observable and cancellable is a
// precondition for capturing it in a graph.
// =============================================================================

#include <functional>

namespace fdtd {

// What the callback sees. Deliberately minimal: adding fields later is easy, removing them is hard.
struct StepContext {
    int    step  = 0;
    int    nmax  = 0;
    double pulse = 0.0;
};

// Return false to request a stop. Cancellation is this return value, not an exception: an exception would unwind
// through CUDA calls, and stopping is normal control flow, not an error.
using StepCallback = std::function<bool(const StepContext&)>;

struct RunOptions {
    // Per-group timing: two cudaDeviceSynchronize calls per step. Off by default: the synchronisations prevent any
    // host/GPU overlap and cost about 1.05-1.12x wall time (roughly 290 us/step).
    bool group_timing = false;

    // Call on_step every this many steps. 0 = never (no cost).
    int  callback_every = 0;

    StepCallback on_step;
};

// Why the loop ended. Callers must distinguish "finished" from "stopped on request"; neither is an error.
enum class RunStatus { Completed, Cancelled };

}  // namespace fdtd
