// param_systems - the small systems with parameters that the tests of NonlinParamSys share
//
// Syntax:
//           NonlinParamSys sys = test::decay();
//
// Inputs:
//           type - whether the parameters are constant or vary in time
//
// Outputs:
//           sys - the system
//
// See also: testing.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the systems of the tests

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/global/expr.h"

#include <vector>

namespace test {

using Exprs = std::vector<cora::tensor::Expr>;

/// x' = -p x + u, whose solution for constant p is e^(-p t) x + (1 - e^(-p t)) u / p.
inline cora::dynamics::NonlinParamSys
decay(cora::dynamics::ParamType type = cora::dynamics::ParamType::constant) {
    return cora::dynamics::NonlinParamSys(
        [](const Exprs &x, const Exprs &u, const Exprs &p) { return Exprs{-p[0] * x[0] + u[0]}; },
        1, 1, 1, type);
}

/// x' = p x^2, whose solution for constant p is x / (1 - p x t).
inline cora::dynamics::NonlinParamSys
quadratic(cora::dynamics::ParamType type = cora::dynamics::ParamType::constant) {
    return cora::dynamics::NonlinParamSys(
        [](const Exprs &x, const Exprs &, const Exprs &p) { return Exprs{p[0] * x[0] * x[0]}; }, 1,
        0, 1, type);
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
