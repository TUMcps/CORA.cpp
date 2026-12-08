// output_set - the outputs of a set of states of a discrete-time linear system
//
//           Y = C R + D (U + u(k)) + k + F V
//
// Every term enters only where the system and the problem have it; without C, D, k and V the output
// is R itself. The input of step k is that of problem.input (one vector, or one row per time point;
// past the last row, the last one). Given the reachable sets of the states, the outputs come at
// every time point.
//
// Syntax:
//           ReachSet<> Y = sys.output_set(R, problem);
//           Zonotope Y = sys.output_set(R, problem);
//           Zonotope Y = sys.output_set(R, problem, step);
//
// Inputs:
//           sys - a linear discrete-time system
//           R - the set of the states, a zonotope of dimension n, or the reachable sets of the
//             states
//           problem - the problem: input_set U, noise_set V (needs F) and the nominal input input
//           step - the time point k of the input, nonnegative; default: 0
//
// Outputs:
//           Y - the output set, a zonotope of dimension p, or the output sets at every time point
//
// Errors:
//           Error::dimension_mismatch - R is not of dimension n, or V does not fit F
//
// See also: reach

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSysDT/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The set Y plus the effect of the input D u of this step: the nominal input around the
/// uncertain one (past the last row of the nominal input: the last).
Zonotope aux_add_input(const Zonotope &Y, const LinearSysDT &self, const ReachProblem<> &problem,
                       int64_t step) {
    const Tensor &D = *self.D();
    const int64_t last = problem.input ? std::min(step, problem.input->shape()[0] - 1) : 0;
    const Tensor u = problem.input ? (problem.input->ndim() == 1
                                          ? *problem.input
                                          : problem.input->slice(0, last, last + 1).squeeze(0))
                                   : D.zeros_like(Shape{self.input_dim()});
    if (problem.input_set) {
        return Y + (*problem.input_set + u).linear_map(D);
    }
    return Y + D.matmul(u.reshape(Shape{self.input_dim(), 1})).reshape(Shape{self.output_dim()});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSysDT::output_set are wrong.
void aux_check_inputs(const LinearSysDT &self, const Zonotope &R, const ReachProblem<> &problem,
                      const std::optional<Tensor> &F) {
    if (!(R.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("output_set: R must be a set of the states"));
    }
    if (!(!problem.noise_set || (F && problem.noise_set->dim() == self.noise_dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("output_set: V needs F and its dimension"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> LinearSysDT::output_set(const ReachSet<> &R, const ReachProblem<> &problem) const {
    // check inputs
    InputChecks checks;

    // 1.a the output sets, on the time grid of the states
    ReachSet<> Y;

    // 1.b the time step of the states
    Y.time_step = R.time_step;

    // 2. the output set of every time point
    for (std::size_t k = 0; k < R.time_point.size(); ++k) {
        Y.time_point.push_back(output_set(R.time_point[k], problem, static_cast<int64_t>(k)));
    }

    // 3. the output sets
    return Y;
}

Zonotope LinearSysDT::output_set(const Zonotope &R, const ReachProblem<> &problem,
                                 int64_t step) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, R, problem, F_);
    }

    // 1. the states mapped to the outputs
    Zonotope Y = C_ ? R.linear_map(*C_) : R;
    // 2. plus the effect of the input
    if (D_) {
        Y = aux_add_input(Y, *this, problem, step);
    }
    // 3. plus the constant output
    if (k_) {
        Y = Y + *k_;
    }
    // 4. plus the effect of the noise
    if (problem.noise_set) {
        Y = Y + problem.noise_set->linear_map(*F_);
    }
    // 5. the output set
    return Y;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
