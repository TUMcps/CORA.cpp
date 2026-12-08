// priv_go - the GO model of a nonlinear discrete-time system linearized along a run
//
// Along the nominal run x(k+1) = f(x(k), u(k)) + w(k), y(k) = g(x(k), u(k)) + v(k), the system is
// linearized at every step: A_k, B_k the Jacobians of f and C_k, D_k those of g at (x(k), u(k)),
// the columns of w and v the identity. The outputs of a nearby run are, to first order, linear in
// its initial state and inputs with the matrices of this time-varying linear system
// (priv_go_time_varying).
//
// Syntax:
//           GOModel G = priv_go_linearized(sys, x0, u, K, r, s);
//
// See also: nonlinear_sys_dt/compute_go.cpp, nonlinear_sys_dt/conform.cpp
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

#include "cont_dynamics/nonlinear_sys_dt/private/priv_go.h"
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

} // namespace


// ===========================================  MAIN  =========================================== //

GOModel priv_go_linearized(const NonlinearSysDT &sys, const Tensor &x0,
                           const std::optional<Tensor> &u, int64_t K, int64_t r, int64_t s) {
    const int64_t n = sys.dim(), p = sys.output_dim(), m = sys.input_dim();
    std::vector<Tensor> xs{x0}, ys, As, Bs, Cs, Ds;
    for (int64_t k = 0; k < K; ++k) {
        // the inputs of step k: the system's, the disturbance and the noise
        std::optional<Tensor> uk;
        const Tensor &x = xs.back();
        Tensor w = x.zeros_like(Shape{n}), v = x.zeros_like(Shape{p});
        if (u) {
            const Tensor all = u->slice(0, k, k + 1).squeeze(0);
            if (m > 0) {
                uk = all.slice(0, 0, m);
            }
            if (r > 0) {
                w = all.slice(0, m, m + r);
            }
            if (s > 0) {
                v = all.slice(0, m + r, m + r + s);
            }
        }
        // the Jacobians at the run, then the next point of it
        const Jacobians Jf = sys.state_equation().jacobian(x, uk);
        const Jacobians Jg = sys.output_equation().jacobian(x, uk);
        As.push_back(Jf.x);
        Cs.push_back(Jg.x);
        if (u) {
            const std::optional<Tensor> JfB = m > 0 ? std::optional<Tensor>(Jf.u) : std::nullopt;
            const std::optional<Tensor> JgB = m > 0 ? std::optional<Tensor>(Jg.u) : std::nullopt;
            Bs.push_back(aux_augmented(JfB, n, r, s, true, x));
            Ds.push_back(aux_augmented(JgB, p, r, s, false, x));
        }
        ys.push_back(sys.output(x, uk) + v);
        xs.push_back(sys.next_state(x, uk) + w);
    }
    // the GO matrices of the time-varying linearization, the nominal run
    std::optional<Tensor> B, D;
    if (u) {
        B = Tensor::stack(Bs, 0);
        D = Tensor::stack(Ds, 0);
    }
    GOModel G = priv_go_time_varying(Tensor::stack(As, 0), B, Tensor::stack(Cs, 0), D);
    G.x = Tensor::stack(xs, 0).expand_dims(0);
    G.y = Tensor::stack(ys, 0).expand_dims(0);
    return G;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
