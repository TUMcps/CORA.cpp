// priv_verify_stl - the algorithm "stl_kochdumper" of LinearSys::verify
//
// Syntax:
//           VerifyResult res = priv_verify_stl_kochdumper(sys, problem, specs, alg);
//
// See also: linear_sys.h, stl_kochdumper.h
//
// References: none (the CORA file names no paper for the method)

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/private/priv_verifySTL_kochdumper.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/stl_kochdumper.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/specification/specification.h"

#include <vector>

namespace cora::dynamics {

/// Verified if the outputs of every run satisfy all formulas, falsified with an initial state and a
/// piecewise constant input if one violates them; neither if max_steps is reached first. Raises
/// Error::not_supported for a system or problem term it does not take.
VerifyResult priv_verify_stl_kochdumper(const LinearSys &sys, const ReachProblem<> &problem,
                                        const std::vector<specification::Specification> &specs,
                                        const alg::StlKochdumper &alg);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
