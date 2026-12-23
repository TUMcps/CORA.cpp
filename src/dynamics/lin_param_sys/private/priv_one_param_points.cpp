// priv_one_param_points - the sets at the step times of one constant parameter
//
// The set at t_k+1 is e^{A dt} applied to the set at t_k plus the input solution of a step,
// reduced: the step of the windows (priv_one_param_map) from X0 on, CORALean's T_k+1 of
// reachZonoFloat (theorem reachZonoFloat_outer states the state at (k+1) dt in it).
//
// Syntax:
//           Zonotope T = priv_one_param_point(maps, X, zonotope_order);
//
// Inputs:
//           maps - the maps of the step size
//           X - the set at the start of the step
//           order - the zonotope order
//
// Outputs:
//           T - the set at the end of the step
//
// See also: priv_one_param

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/linParamSys/time_points
// CORALean: ContDynamics/LinParamSys/Operations/ReachZonoFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv_one_param.h"

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Zonotope priv_one_param_point(const LinParamOneMaps &m, const Zonotope &X, int order) {
    // 1. the set without a box, one step on
    const Tensor zero = X.center().zeros_like();
    return priv_one_param_map(m, {X.center(), X.generators(), zero, zero}, order);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
