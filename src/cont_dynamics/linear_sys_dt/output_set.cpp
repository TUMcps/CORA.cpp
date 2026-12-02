// output_set - the outputs of a set of states, as CORA's linearSysDT outputSet
//
// Y = C R + D (U + u(k)) + k + F V, every term only where the system and the problem have it;
// without C, D, k and V the output is R itself. The input of step k is that of problem.input
// (one vector, or one row per time point; past the last row, the last). Given the reachable sets
// of the states, the outputs come at every time point.
//
// Syntax:
//           Y = sys.output_set(reach_set, problem);
//           Y = sys.output_set(R, problem);
//           Y = sys.output_set(R, problem, k);
//
// Inputs:
//           R - the states (n), or the reachable sets of the states
//           problem - U, V and the nominal input
//           step - the time point k
//
// Outputs:
//           Y - the output set (p), or the output sets at every time point
//
// See also: reach

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSysDT/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/global/error.h"

#include <algorithm>

namespace cora {


// ===========================================  MAIN  =========================================== //

ReachSet<> LinearSysDT::output_set(const ReachSet<> &R, const ReachProblem<> &problem) const {
    detail::Entry entry;
    ReachSet<> Y;
    Y.time_step = R.time_step;
    for (std::size_t k = 0; k < R.time_point.size(); ++k)
        Y.time_point.push_back(output_set(R.time_point[k], problem, static_cast<int64_t>(k)));
    return Y;
}

Zonotope LinearSysDT::output_set(const Zonotope &R, const ReachProblem<> &problem,
                                 int64_t step) const {
    detail::Entry entry;
    CORA_CHECK(R.dim() == dim(), Error::dimension_mismatch,
               [] { return std::string("output_set: R must be a set of the states"); });
    CORA_CHECK(!problem.noise_set || (F_ && problem.noise_set->dim() == noise_dim()),
               Error::dimension_mismatch,
               [] { return std::string("output_set: V needs F and its dimension"); });
    Zonotope Y = C_ ? R.linear_map(*C_) : R;
    if (D_) {
        // the uncertain input around the nominal one of this step (past the last row: the last)
        const int64_t last = problem.input ? std::min(step, problem.input->shape()[0] - 1) : 0;
        const Tensor u = problem.input ? (problem.input->ndim() == 1
                                              ? *problem.input
                                              : problem.input->slice(0, last, last + 1).squeeze(0))
                                       : D_->zeros_like(Shape{input_dim()});
        if (problem.input_set)
            Y = Y + (*problem.input_set + u).linear_map(*D_);
        else
            Y = Y + D_->matmul(u.reshape(Shape{input_dim(), 1})).reshape(Shape{output_dim()});
    }
    if (k_) Y = Y + *k_;
    if (problem.noise_set) Y = Y + problem.noise_set->linear_map(*F_);
    return Y;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
