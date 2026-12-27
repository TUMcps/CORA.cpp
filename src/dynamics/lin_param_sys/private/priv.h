// priv - the private functions of lin_param_sys, as CORA's @linParamSys/private
//
// Not for callers of the class: init_reach, post and the locations of a hybrid automaton use
// them. The series of one step size is computed once and shared by the mappings and the input.
//
// Syntax:
//           LinParamSeries s = priv_mapping_matrix(sys, r, taylor_terms, intermediate_terms);
//
// See also: lin_param_sys.h, init_reach.cpp, post.cpp

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <vector>

namespace cora::dynamics {

/// The series of e^{A r} over the set (CORA's eZ, eI, power.zono, power.int, E): the matrix
/// zonotope part, the interval part, the powers (A r)^i of each (orders 1.., then the orders
/// after them) and the remainder.
struct LinParamSeries {
    sets::Zonotope zono;
    sets::Interval rest;
    std::vector<sets::Zonotope> zono_powers;
    std::vector<sets::Interval> int_powers;
    sets::Interval remainder;
};

/// The series of the step r (CORA's priv_mappingMatrix): expmOneParam for a constant set with
/// one generator, else expmMixed (constant) or expmIndMixed (varying) of A r.
LinParamSeries priv_mapping_matrix(const LinParamSys &sys, double r, int taylor_terms,
                                   int intermediate_terms);

/// The power (A r)^i (order i >= 1) of the series as an interval matrix.
sets::Interval priv_power(const LinParamSeries &series, int i);

/// The correction matrix F of the curvature between two time points (CORA's priv_tie).
sets::Interval priv_tie(const LinParamSeries &series, int taylor_terms);

/// The input of one step (CORA's Rinput, Rtrans and inputCorr).
struct LinParamInput {
    sets::Zonotope input, translation, correction;
};

/// What the inputs in U (centered, m) plus the constant u_trans (m, 1) add over the step r
/// (CORA's priv_inputSolution, with priv_inputTie if B U + c may miss the origin).
LinParamInput priv_input_solution(const LinParamSys &sys, const LinParamSeries &series,
                                  const sets::Zonotope &U, const Tensor &u_trans, double r,
                                  int taylor_terms, int zonotope_order);

/// The input solution of one step of size r for every input v(t) in V, a set in the state space
/// (CORA's errorSolution).
sets::Zonotope priv_error_solution(const LinParamSeries &series, const sets::Zonotope &V, double r);

/// The mappings of the step size of alg for the inputs U and u_trans.
LinParamMappings priv_mappings(const LinParamSys &sys, const sets::Zonotope &U,
                               const Tensor &u_trans, const alg::LinParamStandard &alg);

/// The first step from R_init (CORA's initReach after the mappings); curvature is F R_init
/// (CORA multiplies F with the first zonotope of a bundle and adds it to every one).
LinParamStep priv_first_step(const sets::Zonotope &R_init, const sets::Zonotope &curvature,
                             LinParamMappings mappings, const alg::LinParamStandard &alg);

/// The step after R (CORA's post without a time-varying input).
LinParamStep priv_next_step(const LinParamStep &R, const alg::LinParamStandard &alg);

/// Appends to the reach set of varying parameters the sets that, with it, hold every state at all
/// times (priv_all_times.cpp). Raises if the sets from the box around it do not return to it.
void priv_all_times(const LinParamSys &sys, const sets::Zonotope &R0, const sets::Zonotope &U,
                    const Tensor &u_trans, const alg::LinParamStandard &alg, ReachSet<> &out);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
