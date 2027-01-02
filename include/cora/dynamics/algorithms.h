// algorithms - every algorithm of reach, simulate, verify, conformance and identification
//
// This header only includes the header of each algorithm (dynamics/<class>/algorithms/<name>.h)
// and is for users who want them all; the library and a class header include what they use.
// Each algorithm is a struct that holds exactly its own options, with their defaults, a name (its
// Python spelling) and a field list; a system takes a std::variant of the ones it implements,
// so a wrong combination does not compile.
//
// Syntax:
//           sys.reach(problem, alg::Standard{.time_step = 0.01, .taylor_terms = 4});
//           sys.verify(problem, specs, alg::ReachAvoidZonotope{});
//
// See also: dynamics/dynamics/cont_dynamics.h, dynamics/linear_sys/linear_sys.h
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
#include "cora/dynamics/dynamics/algorithms/conform.h"
#include "cora/dynamics/dynamics/algorithms/conform_white.h"
#include "cora/dynamics/dynamics/algorithms/dmd.h"
#include "cora/dynamics/dynamics/algorithms/linear_identify.h"
#include "cora/dynamics/dynamics/algorithms/name_of.h"
#include "cora/dynamics/dynamics/algorithms/nested.h"
#include "cora/dynamics/dynamics/algorithms/nonlinear_identify.h"
#include "cora/dynamics/dynamics/algorithms/nonlinear_simulate.h"
#include "cora/dynamics/dynamics/algorithms/runge_kutta4.h"
#include "cora/dynamics/dynamics/algorithms/simulation_fit.h"
#include "cora/dynamics/dynamics/algorithms/sparse.h"
#include "cora/dynamics/hybrid_automaton/algorithms/con_zonotope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/cut_box.h"
#include "cora/dynamics/hybrid_automaton/algorithms/enclose.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_identify.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_reach.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/nondet_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/zono_girard.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_reach.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/dynamics/lin_prob_sys/algorithms/exact_noise.h"
#include "cora/dynamics/lin_prob_sys/algorithms/prob_standard.h"
#include "cora/dynamics/linear_sys/algorithms/backward_ae.h"
#include "cora/dynamics/linear_sys/algorithms/backward_ea.h"
#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/dynamics/linear_sys/algorithms/decomposition.h"
#include "cora/dynamics/linear_sys/algorithms/exact.h"
#include "cora/dynamics/linear_sys/algorithms/from_start.h"
#include "cora/dynamics/linear_sys/algorithms/inner.h"
#include "cora/dynamics/linear_sys/algorithms/krylov.h"
#include "cora/dynamics/linear_sys/algorithms/linear_backward.h"
#include "cora/dynamics/linear_sys/algorithms/linear_reach.h"
#include "cora/dynamics/linear_sys/algorithms/linear_simulate.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/linear_sys/algorithms/linear_verify.h"
#include "cora/dynamics/linear_sys/algorithms/reach_avoid_krylov.h"
#include "cora/dynamics/linear_sys/algorithms/reach_avoid_support_function.h"
#include "cora/dynamics/linear_sys/algorithms/reach_avoid_zonotope.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/algorithms/stl_kochdumper.h"
#include "cora/dynamics/linear_sys/algorithms/wrapping_free.h"
#include "cora/dynamics/linear_sys_dt/algorithms/discrete_standard.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_discrete_reach.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization_adaptive.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization_split.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_reach.h"
#include "cora/dynamics/nonlin_param_sys/algorithms/param_linearization.h"
#include "cora/dynamics/nonlin_param_sys/algorithms/parameter_fit.h"
#include "cora/dynamics/nonlinear_sys/algorithms/error_bound.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_minkdiff.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_parallelotope.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_projection.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_scaling.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization_adaptive.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization_split.h"
#include "cora/dynamics/nonlinear_sys/algorithms/nonlinear_reach.h"
#include "cora/dynamics/nonlinear_sys/algorithms/poly_nonlinear_reach.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization_adaptive.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_reach.h"
// IWYU pragma: end_exports

// ---------------------------------------  END OF CODE  ---------------------------------------- //
