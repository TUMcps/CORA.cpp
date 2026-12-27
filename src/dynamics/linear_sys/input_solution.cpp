// input_solution - the set that the input u(t) in U adds over one step of reach
//
// With U = c_U + U0 and U0 centered, u = B c_U + c is held constant over the step and B U0 varies
// in time:
//
//           PU = sum_{j=0}^{k} A^j dt^(j+1)/(j+1)! B U0 + [-W, W] dt B U0
//           Pu = sum_{j=0}^{inf} A^j dt^(j+1)/(j+1)! u
//           Cinput = G u
//
// k = taylor_terms; W is the remainder of expm_remainder. The result is not the solution of the
// standard algorithm: reach adds the pieces to the step itself. Raises Error::wrong_value if the
// system has no B, time_step <= 0 or taylor_terms < 1; Error::dimension_mismatch if U is not one
// zonotope of dimension m; Error::not_supported for a system with a disturbance matrix E.
//
// Syntax:
//           InputSolution in = sys.input_solution(U, time_step, taylor_terms);
//
// Inputs:
//           sys - a linear system with an input matrix B (n, m), A a single matrix
//           U - the input set, one zonotope of dimension m
//           time_step - the step size dt, positive
//           taylor_terms - the order k of the series, at least 1
//
// Outputs:
//           in.PU - the time-varying solution at t = dt, centered at the origin, a zonotope of
//             dimension n
//           in.Pu - the solution of the constant input at t = dt (n)
//           in.Cinput - the curvature enlargement of the constant input, a box as a zonotope of
//             dimension n
//
// See also: reach, correction_matrix_input, expm_remainder

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/initReach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_canonical_problem.h"
#include "global/format.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The time-varying part: the generators M_j B G of the input set with M_j = A^j dt^(j+1)/(j+1)!,
/// and the remainder of the series.
Zonotope aux_time_varying(const Tensor &A, const Tensor &BG, const Tensor &u, const Interval &Edt,
                          double time_step, int taylor_terms) {
    Tensor Apower = A.eye_like();
    double dt_over_fac = time_step;
    std::vector<Tensor> generators{BG * time_step};
    for (int j = 1; j <= taylor_terms; ++j) {
        Apower = Apower.matmul(A);
        dt_over_fac *= time_step / (j + 1);
        generators.push_back((Apower * dt_over_fac).matmul(BG));
    }
    // the columns M_j B G as generator rows
    const Tensor origin = u.squeeze(-1).zeros_like();
    const Zonotope U0(origin, Tensor::concat(generators, -1).matrix_transpose());
    return U0.plus(Zonotope(origin, BG.matrix_transpose()).linear_map(Edt));
}
/// The constant part: the last column of e^{M dt} for M = [A Bc; 0 0], the input as a state.
Tensor aux_constant(const Tensor &A, const Tensor &u, double time_step) {
    const int64_t n = A.shape().back();
    const Tensor top = Tensor::concat({A, u}, -1);
    const Tensor M = Tensor::concat({top, A.zeros_like({1, n + 1})}, -2);
    const Tensor input = (M * time_step).expm().slice(-1, n, n + 1);
    return input.slice(-2, 0, n).squeeze(-1);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::input_solution are wrong.
void aux_check_inputs(const std::optional<Tensor> &B, const Zonotope &U, double time_step,
                      int taylor_terms) {
    if (!(B.has_value())) {
        CORA_FAIL(Error::wrong_value, std::string("needs B; use LinearSys(A, B)"));
    }
    if (!(U.center().shape() == Shape{B->shape().back()})) {
        CORA_FAIL(Error::dimension_mismatch,
                  "U must be one zonotope of the dimension " + std::to_string(B->shape().back()) +
                      " of the columns of B, got the center " + shape_text(U.center().shape()));
    }
    if (!(time_step > 0 && taylor_terms >= 1)) {
        CORA_FAIL(Error::wrong_value, "needs time_step > 0 and taylor_terms >= 1, got " +
                                          std::to_string(time_step) + " and " +
                                          std::to_string(taylor_terms));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

InputSolution LinearSys::input_solution(const Zonotope &U, double time_step,
                                        int taylor_terms) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(B_, U, time_step, taylor_terms);
        priv_require_no_disturbance(*this);
    }

    // 1. the generators of B U0 as columns
    const Tensor BG = B_->matmul(U.generators().matrix_transpose());
    // 2. the constant input B c_U + c
    const Tensor Bc = B_->matmul(U.center().expand_dims(-1));
    const Tensor u = c_ ? Bc + c_->expand_dims(-1) : Bc;
    // 3. the remainder of the series
    const Interval Edt = time_step * expm_remainder(time_step, taylor_terms);
    // 4. the time-varying part
    const Zonotope PU = aux_time_varying(A(), BG, u, Edt, time_step, taylor_terms);
    // 5. the constant part
    const Tensor Pu = aux_constant(A(), u, time_step);
    // 6. the correction matrix of the input
    const Interval G = correction_matrix_input(time_step, taylor_terms);
    // 7. its effect on the constant input: one generator per dimension
    const Zonotope Cinput(G.center().matmul(u).squeeze(-1), G.half_width().matmul(u.abs()).diag());
    // 8. the solution parts
    return {PU, Pu, Cinput};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
