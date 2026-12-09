// priv_general_output - the general output model of a nonlinear system along a run
//
// Along the nominal run x(k+1) = f(x(k), u(k)) + w(k), y(k) = g(x(k), u(k)) + v(k), the system is
// linearized at every step: A_k, B_k the Jacobians of f and C_k, D_k those of g at (x(k), u(k)),
// the columns of w and v the identity. The outputs of a nearby run are, to first order, linear in
// its initial state and inputs with the matrices of this time-varying linear system
// (priv_general_output_time_varying).
//
// Syntax:
//           GeneralOutputModel G = priv_general_output_linearized(sys, x0, u, K, r, s);
//
// See also: nonlinear_sys_dt/general_output_model.cpp, nonlinear_sys_dt/conform.cpp
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearSysDT/computeGO.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys_dt/private/priv_general_output.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/tensor/tensor.h"

#include "cont_dynamics/linear_sys_dt/private/priv.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The columns of the inputs [u; w; v] of the linearization: [J I 0] for the state, [J 0 I] for
/// the output (absent parts left out).
Tensor aux_augmented(const std::optional<Tensor> &J, int64_t rows, int64_t r, int64_t s, bool state,
                     const Tensor &like) {
    std::vector<Tensor> parts;
    if (J) {
        parts.push_back(*J);
    }
    if (r > 0) {
        parts.push_back(state ? like.eye_like(rows) : like.zeros_like(Shape{rows, r}));
    }
    if (s > 0) {
        parts.push_back(state ? like.zeros_like(Shape{rows, s}) : like.eye_like(rows));
    }
    return Tensor::concat(parts, 1);
}

/// The run from x0 and the Jacobians along it: the states, the outputs and the matrices A, B, C, D
/// of every step (B and D only with inputs).
struct Run {
    std::vector<Tensor> xs, ys, As, Bs, Cs, Ds;
};

/// The inputs of step k split from the stacked row [u; w; v]: the system's input, the disturbance
/// and the noise (zero where the system has none).
struct StepInputs {
    std::optional<Tensor> u;
    Tensor w, v;
};

StepInputs aux_step_inputs(const NonlinearSysDT &sys, const std::optional<Tensor> &stacked,
                           const Tensor &x, int64_t k, int64_t r, int64_t s) {
    // 1. no disturbance and no noise, unless the stacked inputs hold them
    StepInputs in{std::nullopt, x.zeros_like(Shape{sys.dim()}),
                  x.zeros_like(Shape{sys.output_dim()})};
    if (!stacked) {
        return in;
    }
    // 2. the row of step k
    const int64_t m = sys.input_dim();
    const Tensor all = stacked->slice(0, k, k + 1).squeeze(0);
    // 3. its parts
    if (m > 0) {
        in.u = all.slice(0, 0, m);
    }
    if (r > 0) {
        in.w = all.slice(0, m, m + r);
    }
    if (s > 0) {
        in.v = all.slice(0, m + r, m + r + s);
    }
    return in;
}

/// Step k of the run: the Jacobians at the state, then the next state and the output.
void aux_step(Run &run, const NonlinearSysDT &sys, const std::optional<Tensor> &u, int64_t k,
              int64_t r, int64_t s) {
    // 1. the inputs of the step and the sizes
    const Tensor x = run.xs.back();
    const StepInputs in = aux_step_inputs(sys, u, x, k, r, s);
    const int64_t n = sys.dim(), p = sys.output_dim(), m = sys.input_dim();
    // 2. the Jacobians at the run
    const Jacobians Jf = sys.state_equation().jacobian(x, in.u);
    const Jacobians Jg = sys.output_equation().jacobian(x, in.u);
    run.As.push_back(Jf.x);
    run.Cs.push_back(Jg.x);
    // 3. the input columns [J I 0] and [J 0 I], with inputs
    if (u) {
        const std::optional<Tensor> JfB = m > 0 ? std::optional<Tensor>(Jf.u) : std::nullopt;
        const std::optional<Tensor> JgB = m > 0 ? std::optional<Tensor>(Jg.u) : std::nullopt;
        run.Bs.push_back(aux_augmented(JfB, n, r, s, true, x));
        run.Ds.push_back(aux_augmented(JgB, p, r, s, false, x));
    }
    // 4. the output and the next state of the run
    run.ys.push_back(sys.output(x, in.u) + in.v);
    run.xs.push_back(sys.next_state(x, in.u) + in.w);
}

/// The run from x0 under the stacked inputs for K steps.
Run aux_run(const NonlinearSysDT &sys, const Tensor &x0, const std::optional<Tensor> &u, int64_t K,
            int64_t r, int64_t s) {
    Run run;
    run.xs.push_back(x0);
    for (int64_t k = 0; k < K; ++k) {
        aux_step(run, sys, u, k, r, s);
    }
    return run;
}

} // namespace


// ===========================================  MAIN  =========================================== //

GeneralOutputModel priv_general_output_linearized(const NonlinearSysDT &sys, const Tensor &x0,
                                                  const std::optional<Tensor> &u, int64_t K,
                                                  int64_t r, int64_t s) {
    // 1. the run and the Jacobians along it
    const Run run = aux_run(sys, x0, u, K, r, s);

    // 2. the input matrices of the time-varying linearization, only with inputs
    const std::optional<Tensor> B =
        u ? std::optional<Tensor>(Tensor::stack(run.Bs, 0)) : std::nullopt;
    const std::optional<Tensor> D =
        u ? std::optional<Tensor>(Tensor::stack(run.Ds, 0)) : std::nullopt;

    // 3. the general output model of the linearization
    GeneralOutputModel G =
        priv_general_output_time_varying(Tensor::stack(run.As, 0), B, Tensor::stack(run.Cs, 0), D);
    // 4. the nominal run
    G.x = Tensor::stack(run.xs, 0).expand_dims(0);
    G.y = Tensor::stack(run.ys, 0).expand_dims(0);

    // 5. the model
    return G;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
