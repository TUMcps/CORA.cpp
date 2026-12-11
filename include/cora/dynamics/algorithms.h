// algorithms - every algorithm of reach, simulate, verify, conformance and identification
//
// This header only includes the header of each algorithm (dynamics/algorithms/<name>.h) and
// is for users who want them all; the library and a class header include what they use. Each
// algorithm is a struct that holds exactly its own options, with their defaults, a name (its
// Python spelling) and a field list; a system takes a std::variant of the ones it implements,
// so a wrong combination does not compile.
//
// Syntax:
//           sys.reach(problem, alg::Standard{.time_step = 0.01, .taylor_terms = 4});
//           sys.verify(problem, specs, alg::ReachAvoidZonotope{});
//
// See also: dynamics/cont_dynamics.h, dynamics/linear_sys/linear_sys.h
//
// References: none (the headers of the algorithms cite theirs)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: the algorithms of CORA's reach options, one header each

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

// IWYU pragma: begin_exports
#include "cora/dynamics/algorithms/con_zonotope_guard.h"
#include "cora/dynamics/algorithms/conform.h"
#include "cora/dynamics/algorithms/conform_white.h"
#include "cora/dynamics/algorithms/cut_box.h"
#include "cora/dynamics/algorithms/dae_linearization.h"
#include "cora/dynamics/algorithms/dae_reach.h"
#include "cora/dynamics/algorithms/decomposition.h"
#include "cora/dynamics/algorithms/discrete_linearization.h"
#include "cora/dynamics/algorithms/discrete_reach.h"
#include "cora/dynamics/algorithms/discrete_standard.h"
#include "cora/dynamics/algorithms/dmd.h"
#include "cora/dynamics/algorithms/enclose.h"
#include "cora/dynamics/algorithms/error_bound.h"
#include "cora/dynamics/algorithms/exact.h"
#include "cora/dynamics/algorithms/from_start.h"
#include "cora/dynamics/algorithms/guard_intersect.h"
#include "cora/dynamics/algorithms/hybrid_identify.h"
#include "cora/dynamics/algorithms/hybrid_reach.h"
#include "cora/dynamics/algorithms/hybrid_standard.h"
#include "cora/dynamics/algorithms/krylov.h"
#include "cora/dynamics/algorithms/lin_param_reach.h"
#include "cora/dynamics/algorithms/lin_param_standard.h"
#include "cora/dynamics/algorithms/linear_discrete_reach.h"
#include "cora/dynamics/algorithms/linear_identify.h"
#include "cora/dynamics/algorithms/linear_reach.h"
#include "cora/dynamics/algorithms/linear_simulate.h"
#include "cora/dynamics/algorithms/linear_step.h"
#include "cora/dynamics/algorithms/linear_verify.h"
#include "cora/dynamics/algorithms/linearization.h"
#include "cora/dynamics/algorithms/linearization_adaptive.h"
#include "cora/dynamics/algorithms/name_of.h"
#include "cora/dynamics/algorithms/nested.h"
#include "cora/dynamics/algorithms/nondet_guard.h"
#include "cora/dynamics/algorithms/nonlinear_identify.h"
#include "cora/dynamics/algorithms/nonlinear_reach.h"
#include "cora/dynamics/algorithms/nonlinear_simulate.h"
#include "cora/dynamics/algorithms/poly_nonlinear_reach.h"
#include "cora/dynamics/algorithms/polynomialization.h"
#include "cora/dynamics/algorithms/polynomialization_adaptive.h"
#include "cora/dynamics/algorithms/reach_avoid_krylov.h"
#include "cora/dynamics/algorithms/reach_avoid_support_function.h"
#include "cora/dynamics/algorithms/reach_avoid_zonotope.h"
#include "cora/dynamics/algorithms/runge_kutta4.h"
#include "cora/dynamics/algorithms/simulation_fit.h"
#include "cora/dynamics/algorithms/sparse.h"
#include "cora/dynamics/algorithms/standard.h"
#include "cora/dynamics/algorithms/wrapping_free.h"
#include "cora/dynamics/algorithms/zono_girard.h"
// IWYU pragma: end_exports

// ---------------------------------------  END OF CODE  ---------------------------------------- //
