// standard_steps - lean::standard_steps, CORALean's steps of "standard" with an input
//
// Syntax:
//           auto r = lean::standard_steps(X0, e_adt, F, PU, Pu, Cinput, order, steps);
//
// Inputs:
//           X0 - initial set
//           e_adt - e^{A dt}, the backend's exponential
//           F - correction matrix
//           PU - time-varying input solution of one step
//           Pu - constant input solution of one step (n)
//           Cinput - curvature of the input
//           order - order that bounds the sets
//           steps - number of steps
//
// Outputs:
//           r - per step the set over the step and the set at its end
//
// See also: lean/request.h, dynamics/linear_sys/private/priv_reach_standard.cpp

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <vector>

namespace cora::lean {

/// The sets of one step: the set over the step and the set at its end.
struct StandardStep {
    /// The set over the step.
    Zonotope interval;
    /// The set at the end of the step.
    Zonotope point;
};

/// The steps of "standard" with an input, from the exponential and the input solution of one step.
std::vector<StandardStep> standard_steps(const cora::sets::Zonotope &X0, const cora::Tensor &e_adt,
                                         const cora::sets::Interval &F,
                                         const cora::sets::Zonotope &PU, const cora::Tensor &Pu,
                                         const cora::sets::Zonotope &Cinput, int order, int steps);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
