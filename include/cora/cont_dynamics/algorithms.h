// algorithms - every algorithm of reach, simulate, verify, conformance and identification
//
// This header only includes the header of each algorithm (cont_dynamics/algorithms/<name>.h) and
// is for users who want them all; the library and a class header include what they use. Each
// algorithm is a struct that holds exactly its own options, with their defaults, a name (its
// Python spelling) and a field list; a system takes a std::variant of the ones it implements,
// so a wrong combination does not compile.
//
// Syntax:
//           sys.reach(problem, alg::Standard{.time_step = 0.01, .taylor_terms = 4});
//           sys.verify(problem, specs, alg::ReachAvoidZonotope{});
//
// See also: cont_dynamics/cont_dynamics.h, cont_dynamics/linear_sys/linear_sys.h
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
#include "cora/cont_dynamics/algorithms/con_zonotope_guard.h"
#include "cora/cont_dynamics/algorithms/conform.h"
#include "cora/cont_dynamics/algorithms/conform_white.h"
#include "cora/cont_dynamics/algorithms/cut_box.h"
#include "cora/cont_dynamics/algorithms/dae_linearization.h"
#include "cora/cont_dynamics/algorithms/dae_reach.h"
#include "cora/cont_dynamics/algorithms/decomposition.h"
#include "cora/cont_dynamics/algorithms/discrete_linearization.h"
#include "cora/cont_dynamics/algorithms/discrete_reach.h"
#include "cora/cont_dynamics/algorithms/discrete_standard.h"
#include "cora/cont_dynamics/algorithms/dmd.h"
#include "cora/cont_dynamics/algorithms/enclose.h"
#include "cora/cont_dynamics/algorithms/error_bound.h"
#include "cora/cont_dynamics/algorithms/exact.h"
#include "cora/cont_dynamics/algorithms/from_start.h"
#include "cora/cont_dynamics/algorithms/guard_intersect.h"
#include "cora/cont_dynamics/algorithms/hybrid_identify.h"
#include "cora/cont_dynamics/algorithms/hybrid_reach.h"
#include "cora/cont_dynamics/algorithms/hybrid_standard.h"
#include "cora/cont_dynamics/algorithms/krylov.h"
#include "cora/cont_dynamics/algorithms/lin_param_reach.h"
#include "cora/cont_dynamics/algorithms/lin_param_standard.h"
#include "cora/cont_dynamics/algorithms/linear_discrete_reach.h"
#include "cora/cont_dynamics/algorithms/linear_identify.h"
#include "cora/cont_dynamics/algorithms/linear_reach.h"
#include "cora/cont_dynamics/algorithms/linear_simulate.h"
#include "cora/cont_dynamics/algorithms/linear_step.h"
#include "cora/cont_dynamics/algorithms/linear_verify.h"
#include "cora/cont_dynamics/algorithms/linearization.h"
#include "cora/cont_dynamics/algorithms/linearization_adaptive.h"
#include "cora/cont_dynamics/algorithms/name_of.h"
#include "cora/cont_dynamics/algorithms/nested.h"
#include "cora/cont_dynamics/algorithms/nondet_guard.h"
#include "cora/cont_dynamics/algorithms/nonlinear_identify.h"
#include "cora/cont_dynamics/algorithms/nonlinear_reach.h"
#include "cora/cont_dynamics/algorithms/nonlinear_simulate.h"
#include "cora/cont_dynamics/algorithms/poly_nonlinear_reach.h"
#include "cora/cont_dynamics/algorithms/polynomialization.h"
#include "cora/cont_dynamics/algorithms/polynomialization_adaptive.h"
#include "cora/cont_dynamics/algorithms/reach_avoid_krylov.h"
#include "cora/cont_dynamics/algorithms/reach_avoid_support_function.h"
#include "cora/cont_dynamics/algorithms/reach_avoid_zonotope.h"
#include "cora/cont_dynamics/algorithms/runge_kutta4.h"
#include "cora/cont_dynamics/algorithms/simulation_fit.h"
#include "cora/cont_dynamics/algorithms/sparse.h"
#include "cora/cont_dynamics/algorithms/standard.h"
#include "cora/cont_dynamics/algorithms/wrapping_free.h"
#include "cora/cont_dynamics/algorithms/zono_girard.h"
// IWYU pragma: end_exports

// ---------------------------------------  END OF CODE  ---------------------------------------- //
