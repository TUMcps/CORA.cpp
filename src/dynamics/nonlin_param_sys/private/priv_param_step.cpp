// priv_param_step - one step of the linearization over all parameters
//
//           x - x* in the solution of z' = A(p) z + f0(p) + B(p) (U - u*) + L
//
// The step of the linear system whose matrix and constant input share the parameters
// (DependentStepper), with the input B(p) (U - u*) and the linearization error L. The error is
// guessed as 1.1 times that of the step before, bounded by half |z|' max |H| |z| with the Hessians
// H over the set that the guess allows, the inputs and the parameters, and enlarged until the guess
// holds.
//
// With linear_remainder the sets of that step give the region over which the Hessians are bounded,
// and a second step has half |z|' max |H| as a time-varying part of A and B in place of the error.
// This part changes with the state, and its entries are independent, so the parameters of the
// second step vary in time and every entry has a generator of its own.
//
// Syntax:
//           ParamStep S = priv_param_step(sys, R, error, U, P, alg);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and q parameters
//           R - the set at the start of the step, a zonotope (n)
//           error - the linearization error of the step before (n), 0 in the first step
//           U - the input set, a zonotope (m), or none for the input 0
//           P - the parameters over the step, a bounded interval (q)
//           alg - the options
//
// Outputs:
//           S - the sets over the step and at its end, and the error of this step
//
// Guarantee: outer
//
// See also: linearize, priv_dependent, priv_error_loop
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008, pp. 4042-4048.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@nonlinParamSys/initReach.m
// CORA: contDynamics/@contDynamics/linReach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/nonlin_param_sys/algorithms/param_linearization.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv_dependent.h"
#include "dynamics/nonlin_param_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;
using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The remainder -----------------------------------------------------------------------------------

/// The input set, the origin without one; none for a system without inputs.
std::optional<Zonotope> aux_inputs(int64_t m, const Tensor &like,
                                   const std::optional<Zonotope> &U) {
    if (m == 0 || U) {
        return U;
    }
    return Zonotope(like.zeros_like({m}), like.zeros_like({0, m}));
}

/// The Lagrange remainder of a linearization over sets of states, the inputs and the parameters.
class Region {
  public:
    Region(const NonlinParamSys &sys, const ParamLinearized &L, const std::optional<Zonotope> &U,
           const Interval &P)
        : joint_(sys.joint()), x_star_(L.x_star), P_(P) {
        if (U) {
            U0_ = *U - U->center();
            IU_ = U->interval();
        }
    }

    /// B(p) (U - u*), a set of the states' space.
    Zonotope inputs(const Zonotope &B) const {
        if (!U0_) {
            return Zonotope(x_star_.zeros_like(), x_star_.zeros_like({0, x_star_.size(0)}));
        }
        return B * *U0_;
    }

    /// The largest |z - z*| per coordinate over the set Z (relative to x*), the inputs, and 0 for
    /// the parameters, in which f is not expanded.
    Tensor deviation(const Interval &Z) const {
        const Tensor dx = Z.inf().abs().maximum(Z.sup().abs());
        const Tensor none = P_.inf().zeros_like();
        if (!U0_) {
            return Tensor::concat({dx, none}, 0);
        }
        const Interval I = U0_->interval();
        return Tensor::concat({dx, I.inf().abs().maximum(I.sup().abs()), none}, 0);
    }

    /// The Hessians over the set Z (relative to x*) joined with the point, the inputs and P.
    Hessians hessians(const Interval &Z) const {
        const Tensor lo = Z.inf() + x_star_, hi = Z.sup() + x_star_;
        const Tensor vlo = IU_ ? Tensor::concat({IU_->inf(), P_.inf()}, 0) : P_.inf();
        const Tensor vhi = IU_ ? Tensor::concat({IU_->sup(), P_.sup()}, 0) : P_.sup();
        return joint_.hessian_enclosure(Range(lo.expand_dims(-1), hi.expand_dims(-1)),
                                        Range(vlo.expand_dims(-1), vhi.expand_dims(-1)));
    }

    /// The box of the remainder over the set Z.
    AbstractionError error(const Zonotope &Z) const {
        const Interval I = priv_with_origin(Z.interval());
        const Tensor dz = deviation(I).expand_dims(-1);
        const Tensor l =
            priv_second_order_remainder(hessians(I), priv_column_entries(dz), x_star_.size(0));
        return {l, Zonotope(l.squeeze(-1).zeros_like(), l.diag())};
    }

    /// Half |z|' max |H_i| over the set Z, one row per component i: (n, n) for the states, then
    /// (n, m) for the inputs.
    std::pair<Tensor, Tensor> rows(const Zonotope &Z) const {
        const Interval I = priv_with_origin(Z.interval());
        const Hessians H = hessians(I);
        const std::vector<double> dz = deviation(I).data();
        const std::size_t d = dz.size(), n = std::size_t(x_star_.size(0)),
                          m = d - n - std::size_t(P_.inf().size(0));
        // entry (i, k) is half the sum over j of |z_j| |H_i(j, k)|
        std::vector<double> A, B;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t k = 0; k < n + m; ++k) {
                double sum = 0.0;
                for (std::size_t j = 0; j < n + m; ++j) {
                    if (const std::optional<Range> &h = H[(i * d + j) * d + k]) {
                        sum += 0.5 * dz[j] * h->lo.abs().maximum(h->hi.abs()).data()[0];
                    }
                }
                (k < n ? A : B).push_back(sum);
            }
        }
        return {Tensor::like(x_star_, A, {int64_t(n), int64_t(n)}),
                Tensor::like(x_star_, B, {int64_t(n), int64_t(m)})};
    }

  private:
    const NonlinearSys &joint_;
    Tensor x_star_;
    Interval P_;
    std::optional<Zonotope> U0_;
    std::optional<Interval> IU_;
};


// The steps ---------------------------------------------------------------------------------------

/// M with one more generator per entry of the radii D (rows, cols).
Zonotope aux_with_entries(const Zonotope &M, const Tensor &D) {
    const int64_t rows = D.size(0), cols = D.size(1);
    const Tensor units = D.eye_like(rows * cols).reshape({rows * cols, rows, cols});
    return Zonotope::matrix(M.center(), Tensor::concat({M.generators(), units.multiply(D)}, 0));
}

/// The step with the remainder over the region Z in the matrices.
ParamStep aux_linear_remainder(const NonlinParamSys &sys, const Zonotope &R,
                               const ParamLinearized &L, const Region &region, const Zonotope &Z,
                               const Tensor &error, const alg::ParamLinearization &alg) {
    const auto [a_rest, b_rest] = region.rows(Z);
    // the constant input has no part in the new generators
    const int64_t n = sys.dim();
    const Zonotope f0(L.f0.center(),
                      Tensor::concat({L.f0.generators(), a_rest.zeros_like({n * n, n})}, 0));
    const DependentStepper step(aux_with_entries(L.A, a_rest), f0, ParamType::varying,
                                alg.time_step, alg.taylor_terms, alg.intermediate_terms);
    const auto [over, end] = step.homogeneous(R - L.x_star);
    const Zonotope inputs =
        step.input(region.inputs(sys.input_dim() > 0 ? aux_with_entries(L.B, b_rest) : L.B));
    return {(over + inputs) + L.x_star, (end + inputs) + L.x_star, error};
}

/// What the inputs and the error add to the step, whose set without them is `over`, and the bound
/// of the error, guessed from that of the step before.
std::pair<Zonotope, Tensor> aux_error(const DependentStepper &step, const Region &region,
                                      const ParamLinearized &L, const Zonotope &over,
                                      const Tensor &before) {
    // the inputs and the error are one input set, so that they share its remainder
    const Zonotope inputs = region.inputs(L.B);
    const auto solution = [&](const Zonotope &V) { return step.input(inputs + V); };
    const AbstractionError err = priv_error_loop(
        before, solution, [&](const Zonotope &added) { return region.error(over + added); });
    return {solution(err.set), err.bound};
}

} // namespace


// ===========================================  MAIN  =========================================== //

ParamStep priv_param_step(const NonlinParamSys &sys, const Zonotope &R, const Tensor &error,
                          const std::optional<Zonotope> &U, const Interval &P,
                          const alg::ParamLinearization &alg) {
    // 1. the input set, the origin without one, and the linearization
    const std::optional<Zonotope> V = aux_inputs(sys.input_dim(), R.center(), U);
    const ParamLinearized L = sys.linearize(R, V, P, alg.time_step);
    // 2. the step of the linear system, without its error
    const DependentStepper step(L.A, L.f0, sys.type(), alg.time_step, alg.taylor_terms,
                                alg.intermediate_terms);
    const auto [over, end] = step.homogeneous(R - L.x_star);
    // 3. the error, enlarged until it holds over the set that it allows, and the inputs
    const Region region(sys, L, V, P);
    const auto [added, bound] = aux_error(step, region, L, over, error);
    // 4. the sets around x*, or those of a second step with the remainder in the matrices
    return alg.linear_remainder
               ? aux_linear_remainder(sys, R, L, region, over + added, bound, alg)
               : ParamStep{(over + added) + L.x_star, (end + added) + L.x_star, bound};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
