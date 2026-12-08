// init_reach - the first step of "standard" and "wrapping_free" and the state post continues from
//
//           R(dt) = e^{A dt} X0 + RV + R_trans
//
// From R_init it computes the sets over the first step and at its end with the solution of the
// time-varying input V = B U (the series up to taylor_terms with the remainder box E dt, reduced to
// zonotope_order; 50 for alg::WrappingFree) and of the constant input B u_trans. It returns the
// homogeneous sets, the input solution of the step, the sum of the input solutions so far (a box
// for alg::WrappingFree, which keeps no wrapping) and the constant part, which the next steps of
// post use. A single system, not a batch of matrices A. Raises Error::wrong_value if an input
// without B, or an invalid option; Error::dimension_mismatch if R_init, U or u_trans do not fit n
// or the columns of B; Error::not_supported for a batch of matrices A, or an algorithm other than
// the two above.
//
// Syntax:
//           ReachStep s = sys.init_reach(R_init, U, u_trans, alg);
//
// Inputs:
//           sys - a linear system, A a single matrix (n, n)
//           R_init - the initial set, a zonotope of dimension n
//           U - the input set, a zonotope of dimension m (needs B), or none
//           u_trans - the constant input (m) (needs B), or none
//           alg - the algorithm:
//             alg::Standard      time_step, taylor_terms and zonotope_order of its options
//             alg::WrappingFree  time_step and taylor_terms (zonotope_order 50); the input
//                                solutions are accumulated as a box (alg::FromStart and
//                                alg::Decomposition raise Error::not_supported)
//
// Outputs:
//           s.time_interval - the reachable set over the first step
//           s.time_point - the reachable set at the end of the first step
//           s.state - the homogeneous sets, the input solutions and the constant part for post
//
// See also: post, one_step, reach

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/initReach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_steps.h"
#include "cont_dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The input solution of the first step: sum_i A^i dt^(i+1)/(i+1)! V and the matrix of the sum.
struct Solution {
    std::optional<Zonotope> sum;
    Tensor integral;
};

Solution aux_input_sum(const LinearSys &sys, TaylorLinSys &taylor, const std::optional<Zonotope> &V,
                       double time_step, int taylor_terms) {
    Solution s{std::nullopt, sys.A().eye_like() * time_step};
    if (V) {
        s.sum = *V * time_step;
    }
    for (int i = 1; i <= taylor_terms; ++i) {
        const Tensor term = taylor.Apower(i) * taylor.dtoverfac(time_step, i + 1);
        if (V) {
            s.sum = s.sum->plus(V->linear_map(term));
        }
        s.integral = s.integral + term;
    }
    return s;
}


// The parts of the step ---------------------------------------------------------------------------

/// The solution of the time-varying input V = B U over the first step: the series, its remainder
/// (E dt) and the matrix of the sum; the origin without input.
struct InputPart {
    Zonotope RV;
    Tensor integral;
};
InputPart aux_input_part(const LinearSys &sys, TaylorLinSys &taylor,
                         const std::optional<Zonotope> &U, const Interval &E,
                         const StepAlgorithm &o) {
    const double dt = o.time_step;
    std::optional<Zonotope> V;
    if (U) {
        V = U->linear_map(*sys.B());
    }
    const bool has_V = V && !V->representsa("origin");
    const Solution s = aux_input_sum(sys, taylor, has_V ? V : std::nullopt, dt, o.taylor_terms);
    const Zonotope origin(sys.A().zeros_like({sys.dim()}), sys.A().zeros_like({0, sys.dim()}));
    // the series and its remainder, reduced
    const Zonotope RV = has_V ? s.sum->plus(V->linear_map(dt * E)) : origin;
    const Zonotope RV_reduced = has_V ? RV.reduce(o.zonotope_order) : RV;
    return {RV_reduced, s.integral};
}
/// The solution of the constant input u_trans: its point, and the point mapped by the integral of
/// the series with the remainder (the origin without input).
Zonotope aux_trans_part(const LinearSys &sys, const std::optional<Zonotope> &trans_point,
                        const Tensor &integral, const Interval &E, double dt) {
    const Interval e_at_int = Interval::matrix(integral + E.inf() * dt, integral + E.sup() * dt);
    if (trans_point) {
        return trans_point->linear_map(e_at_int);
    }
    return Zonotope(sys.A().zeros_like({sys.dim()}), sys.A().zeros_like({0, sys.dim()}));
}
/// The homogeneous sets of the first step: the end of the step with the constant input, then the
/// enclosure with the curvatures, both reduced; returned as the set over the step and at its end.
std::pair<Zonotope, Zonotope> aux_homogeneous(const LinearSys &sys, TaylorLinSys &taylor,
                                              const Zonotope &R_init, const Zonotope &R_trans,
                                              const std::optional<Zonotope> &trans_point,
                                              const Interval &F, const StepAlgorithm &o) {
    const double dt = o.time_step;
    const Zonotope Rhom_tp = R_init.linear_map(taylor.e_adt(dt)).plus(R_trans);
    Zonotope Rhom = R_init.enclose(Rhom_tp).plus(R_init.linear_map(F));
    if (trans_point) {
        Rhom = Rhom.plus(trans_point->linear_map(sys.correction_matrix_input(dt, o.taylor_terms)));
    }
    return {Rhom.reduce(o.zonotope_order), Rhom_tp.reduce(o.zonotope_order)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::init_reach are wrong.
void aux_check_inputs(const LinearSys &self, const Zonotope &R_init,
                      const std::optional<Zonotope> &U, const std::optional<Tensor> &u_trans,
                      const std::optional<Tensor> &B, const alg::LinearReach &alg) {
    // the algorithm first, then its options and the arguments against the system
    const StepAlgorithm o = priv_step_algorithm("init_reach", alg);
    std::visit([](const auto &a) { a.validate(); }, alg);
    self.validate_step("init_reach", R_init, o.time_step, o.taylor_terms);
    if (!(!(U || u_trans) || B.has_value())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("init_reach: an input needs B; use LinearSys(A, B)"));
    }
    if (!((!U || U->dim() == B->shape().back()) &&
          (!u_trans || u_trans->shape() == std::vector<int64_t>({B->shape().back()})))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("init_reach: U and u_trans must have the dimension of the "
                              "columns of B"));
    }
    if (!(self.A().ndim() == 2)) {
        CORA_FAIL(
            Error::not_supported,
            std::string("init_reach: it supports a single system, not a batch of matrices A"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachStep LinearSys::init_reach(const Zonotope &R_init, const std::optional<Zonotope> &U,
                                const std::optional<Tensor> &u_trans,
                                const alg::LinearReach &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, R_init, U, u_trans, B_, alg);
    }

    // 1. the algorithm and its options
    const StepAlgorithm o = priv_step_algorithm("init_reach", alg);
    // 2. the powers of A
    TaylorLinSys taylor(A());
    // 3. the remainder of the series
    const Interval E = expm_remainder(o.time_step, o.taylor_terms);
    // 4. the curvature of the state
    const Interval F = correction_matrix_state(o.time_step, o.taylor_terms);
    // 5. the solution of the time-varying input V = B U
    const InputPart in = aux_input_part(*this, taylor, U, E, o);
    // 6. the constant input B u_trans as a point
    const std::optional<Zonotope> trans_point =
        u_trans ? std::optional<Zonotope>(Zonotope(B_->matmul(u_trans->expand_dims(-1)).squeeze(-1),
                                                   A().zeros_like({0, dim()})))
                : std::nullopt;
    // 7. the solution of the constant input
    const Zonotope R_trans = aux_trans_part(*this, trans_point, in.integral, E, o.time_step);
    // 8. the homogeneous sets over the step and at its end
    const auto [Rhom, Rhom_tp] = aux_homogeneous(*this, taylor, R_init, R_trans, trans_point, F, o);
    // 9. the wrapping-free algorithm accumulates the input solutions as a box
    const Zonotope Rpar = o.wrapping_free ? in.RV.interval().zonotope() : in.RV;
    // 10. the sets of the step and the state for the next
    return {Rhom.plus(in.RV), Rhom_tp.plus(in.RV), {Rhom, Rhom_tp, in.RV, Rpar, R_trans}};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
