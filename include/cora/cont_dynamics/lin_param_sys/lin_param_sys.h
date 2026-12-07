// lin_param_sys - the linear system x' = A x + B u + c, A in a matrix set, as CORA's linParamSys
//
// A is a matrix zonotope (n, n): every matrix in it is a possible system matrix, constant over
// time ("constParam", ParamType::constant) or changing arbitrarily ("varParam",
// ParamType::varying). B (n, m) and c (n) are optional matrices of numbers. reach runs CORA's
// initReach and post step by step; the mappings of one step size are computed once.
//
// Syntax:
//           LinParamSys sys(A, B);
//           LinParamSys sys(A, B, c, ParamType::varying);
//           ReachSet R = sys.reach({.initial_set = X0, .t_final = 2}, alg::LinParamStandard{});
//
// Operations:
//           reach, init_reach, post (one file each); the mappings of a step are in private/;
//           the constructor checks its input (lin_param_sys.cpp)
//
// See also: cora/cont_dynamics/linear_sys/linear_sys.h, zonotope.h (Zonotope::matrix)

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/linParamSys.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"

#include <optional>

namespace cora::dynamics {

/// Whether the matrix of a LinParamSys is one of the set for all time (CORA's 'constParam') or
/// may change at every instant ('varParam').
enum class ParamType {
    /// The parameters are constant over time.
    constant,
    /// The parameters vary over time.
    varying,
};

/// What one step size makes of the system and its input (CORA keeps these in the system object:
/// mappingMatrixSet.zono and .int, F, Rinput, Rtrans and inputCorr).
struct LinParamMappings {
    sets::Zonotope mapping; ///< the series to its matrix-zonotope order, with the rest's center
    sets::Interval mapping_rest;     ///< the rest of the series around its center
    sets::Interval correction;       ///< F: the curvature between two time points
    sets::Zonotope input;            ///< Rinput: the input solution of one step
    sets::Zonotope translation;      ///< Rtrans: the part of the constant input
    sets::Zonotope input_correction; ///< inputCorr: the curvature of the constant input
};

/// One step of reach (CORA's Rfirst/Rnext): the set over the step, the set at its end if it is
/// computed, and the mappings of the step size.
struct LinParamStep {
    /// The solution over the step.
    sets::Zonotope time_interval;
    /// The solution at the end of the step, if requested.
    std::optional<sets::Zonotope> time_point;
    /// The mappings of the system's parameter sets.
    LinParamMappings mappings;
};

/// The linear system x' = A x + B u + c with A in a matrix set.
class LinParamSys {
  private:
    // Data ----------------------------------------------------------------------------------------

    sets::Zonotope A_;        ///< the matrix zonotope of the possible system matrices (n, n)
    std::optional<Tensor> B_; ///< the input matrix (n, m); none without inputs
    Tensor c_;                ///< the constant offset (n)
    ParamType type_; ///< whether a matrix of the set is constant over time or changes arbitrarily

  public:
    // Construction --------------------------------------------------------------------------------

    /// x' = A x + B u + c for the matrices A (n, n) of the set; B (n, m) and c (n) optional.
    explicit LinParamSys(sets::Zonotope A, std::optional<Tensor> B = std::nullopt,
                         std::optional<Tensor> c = std::nullopt,
                         ParamType type = ParamType::constant);


    // Basic ---------------------------------------------------------------------------------------

    /// The matrix set A of the system.
    const sets::Zonotope &A() const noexcept { return A_; }

    /// The input matrix B, if there is one.
    const std::optional<Tensor> &B() const noexcept { return B_; }

    /// The constant offset c.
    const Tensor &c() const noexcept { return c_; }

    /// Whether the parameters are constant or varying.
    ParamType type() const noexcept { return type_; }

    /// The number of states n, and of inputs (the columns of B, 0 without B).
    int64_t dim() const { return A_.center().size(-2); }

    /// The number of inputs.
    int64_t input_dim() const { return B_ ? B_->shape()[1] : 0; }


    // Reachability --------------------------------------------------------------------------------

    /// The first step from R_init for the inputs in U plus the constant u_trans (m); U should
    /// hold the origin, as reach makes it (CORA's initReach).
    LinParamStep init_reach(const sets::Zonotope &R_init, const sets::Zonotope &U,
                            const Tensor &u_trans, const alg::LinParamReach &alg) const;

    /// The step after R, with its mappings (CORA's post).
    LinParamStep post(const LinParamStep &R, const alg::LinParamReach &alg) const;

    /// The reachable sets from problem.initial_set over the steps of t_final / time_step, for
    /// every u(t) in problem.input_set (needs B) if there is one. time_point is empty if the
    /// algorithm does not compute it.
    ReachSet<> reach(const ReachProblem<> &problem, const alg::LinParamReach &alg) const;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
