// lin_param_sys - the class of linear systems with a matrix from a set
//
//           x' = A x + B u + c,   A in the matrix zonotope A
//
// A is a matrix zonotope (n, n): every matrix in it is a possible system matrix, constant over time
// (ParamType::constant) or changing arbitrarily (ParamType::varying). B (n, m) and c (n) are
// optional matrices of numbers. reach runs init_reach and post step by step; the mappings of one
// step size are computed once. Raises Error::wrong_input_in_constructor if A is not one square
// matrix zonotope (n, n), B has not the n rows of A, or c is not a vector (n).
//
// Syntax:
//           LinParamSys sys(A);
//           LinParamSys sys(A, B);
//           LinParamSys sys(A, B, c);
//           LinParamSys sys(A, B, c, type);
//
// Inputs:
//           A - the matrix zonotope of the possible system matrices, a square set (n, n)
//           B - the input matrix (n, m); optional, default: none
//           c - the constant offset (n); optional, default: 0
//           type - how the system matrix changes over time (optional): ParamType::constant
//             (default)   one fixed matrix of A for all times, the dependency of the powers is kept
//             ParamType::varying              a matrix of A that may change at every instant, the
//                                             powers are independent
//
// Outputs:
//           sys - the system x' = A x + B u + c with A in the matrix zonotope
//
// See also: cora/dynamics/linear_sys/linear_sys.h, cora/sets/zonotope/zonotope.h

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   08-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/linParamSys.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_reach.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/options_by_name.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>

namespace cora::dynamics {

/// Whether the matrix of a LinParamSys is one matrix of the set for all time or may change at
/// every instant.
enum class ParamType {
    /// The parameters are constant over time.
    constant,
    /// The parameters vary over time.
    varying,
};

/// The maps of the steps of one constant parameter, and a window whose box is apart (private).
struct LinParamOneMaps;
struct LinParamOneWindow;
struct LinParamOneCache;

/// What one step size makes of the system and its input: the series of e^{A dt} in two parts,
/// the curvature, the input solution, the constant part and the curvature of the constant input.
struct LinParamMappings {
    sets::Zonotope mapping; ///< the series to its matrix-zonotope order, with the rest's center
    sets::Interval mapping_rest;     ///< the rest of the series around its center
    sets::Interval correction;       ///< F: the curvature between two time points
    sets::Zonotope input;            ///< the input solution of one step
    sets::Zonotope translation;      ///< the part of the constant input
    sets::Zonotope input_correction; ///< the curvature of the constant input
    /// The maps of one constant parameter (one generator), else none.
    std::shared_ptr<const LinParamOneMaps> one_param = nullptr;
};

/// One step of reach: the set over the step, the set at its end if it is
/// computed, and the mappings of the step size.
struct LinParamStep {
    /// The solution over the step.
    sets::Zonotope time_interval;
    /// The solution at the end of the step, if requested.
    std::optional<sets::Zonotope> time_point;
    /// The mappings of the system's parameter sets.
    LinParamMappings mappings;
    /// The window with its box apart, for post, if time_interval holds a box; else none.
    std::shared_ptr<const LinParamOneWindow> window = nullptr;
};

/// The linear system x' = A x + B u + c with A in a matrix set.
class LinParamSys : public ContDynamics {
  private:
    // Data ----------------------------------------------------------------------------------------

    sets::Zonotope A_;        ///< the matrix zonotope of the possible system matrices (n, n)
    std::optional<Tensor> B_; ///< the input matrix (n, m); none without inputs
    Tensor c_;                ///< the constant offset (n)
    ParamType type_; ///< whether a matrix of the set is constant over time or changes arbitrarily
    std::shared_ptr<LinParamOneCache> one_param_cache_; ///< the series per step size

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


    // Operations ----------------------------------------------------------------------------------

    /// The linear system of one matrix of the set: x' = (C + sum_i p_i G_i) x + B u + c with the
    /// parameters p (h) in [-1, 1].
    LinearSys at(const Tensor &p) const;


    // Simulation ----------------------------------------------------------------------------------

    /// simulate from `num_samples` random points of initial_set (any set), inputs of input_set and
    /// parameters in [-1, 1], one constant parameter vector per run.
    Trajectory simulate_random(const ReachProblem<sets::Set> &problem, int64_t num_samples,
                               Rng &rng) const;

    /// The same from a fresh Rng(kSeed): the trajectories are the same at each call.
    Trajectory simulate_random(const ReachProblem<sets::Set> &problem, int64_t num_samples) const;


    // Reachability --------------------------------------------------------------------------------

    /// What every input v(t) in V (n) adds within one step of the algorithm.
    sets::Zonotope error_solution(const sets::Zonotope &V, const alg::LinParamReach &alg) const;


    /// The first step from R_init for the inputs in U plus the constant u_trans (m); U should
    /// hold the origin, as reach makes it.
    LinParamStep init_reach(const sets::Zonotope &R_init, const sets::Zonotope &U,
                            const Tensor &u_trans, const alg::LinParamReach &alg) const;

    /// The first step for the constant input u_const (n), whose generator i has the parameter of
    /// generator i of A, and the inputs v(t) in U: the states over the step and at its end.
    std::pair<sets::Zonotope, sets::Zonotope>
    init_reach_input_dependence(const sets::Zonotope &R_init, const sets::Zonotope &U,
                                const sets::Zonotope &u_const, const alg::LinParamReach &alg) const;

    /// The step after R, with its mappings.
    LinParamStep post(const LinParamStep &R, const alg::LinParamReach &alg) const;

    /// The reachable sets from problem.initial_set over the steps of t_final / time_step, for
    /// every u(t) in problem.input_set (needs B), by the algorithm (alg::LinParamStandard or one
    /// of one's own); time_point is empty if it computes none.
    ReachSet<> reach(const ReachProblem<> &problem, const alg::ReachOf<LinParamSys> &alg) const;

    /// The same with the algorithm named `name` (cora::choices("LinParamSys.reach", "alg")) and its
    /// options by name.
    ReachSet<> reach(const ReachProblem<> &problem, std::string_view name,
                     const Options &options = {}) const;

    /// Refuses an algorithm that does not fit this system, at compile time.
    template <alg::DoesNotFit<alg::ReachOf<LinParamSys>> AlgorithmThatDoesNotFitThisSystem>
    ReachSet<> reach(const ReachProblem<> &,
                     const AlgorithmThatDoesNotFitThisSystem &) const = delete;

  protected:
    // Implementation of ContDynamics --------------------------------------------------------------

    int64_t dim_impl() const override { return A_.center().size(-2); }
    int64_t input_dim_impl() const override { return B_ ? B_->shape()[1] : 0; }
    int64_t output_dim_impl() const override { return dim(); }
    Record record_impl() const override;
    Trajectory simulate_impl(const SimulationProblem &problem) const override;
    Tensor dynamics_impl(const Tensor &x, const std::optional<Tensor> &u) const override;
    Tensor flow_impl(const Tensor &x, const std::optional<Tensor> &u, double tau) const override;

  private:
    // Private -------------------------------------------------------------------------------------

    friend const std::shared_ptr<LinParamOneCache> &priv_one_param_cache(const LinParamSys &sys);
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
