// nonlin_param_sys - nonlinear systems with uncertain parameters
//
//           x' = f(x, u, p), y = g(x, u, p), p in P
//
// The parameters p lie in an interval P, which reach and the other operations take with the problem
// (parameter_set); they are constant over time or change arbitrarily. Two algorithms compute the
// reachable sets: "linearization" and "linearization_adaptive" of NonlinearSys on the system whose
// states (constant p) or inputs (varying p) include the parameters, and "param_linearization",
// which linearizes to a linear system with a matrix set.
//
// Syntax:
//           NonlinParamSys sys(f, n, m, q);
//           NonlinParamSys sys(f, n, m, q, type);
//           NonlinParamSys sys(f, n, m, q, g, r);
//           NonlinParamSys sys(f, n, m, q, g, r, type);
//
// Inputs:
//           f - the dynamics, n expressions f(x, u, p)
//           n - the number of states, at least 1
//           m - the number of inputs, at least 0
//           q - the number of parameters, at least 1
//           g - the output equation, r expressions g(x, u, p); optional, default: y = x
//           r - the number of outputs, at least 1; optional, default: n
//           type - whether p is constant or varies in time; optional, default: constant
//
// Outputs:
//           sys - the system
//
// See also: nonlinear_sys.h, lin_param_sys.h
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008, pp. 4042-4048.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@nonlinParamSys/nonlinParamSys.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/nonlin_param_sys/algorithms/param_linearization.h"
#include "cora/dynamics/nonlin_param_sys/algorithms/parameter_fit.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/options_by_name.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>
#include <vector>

namespace cora::dynamics {
// The dynamics and the results of its operations --------------------------------------------------

/// The right-hand side of x' = f(x, u, p), given the states, the inputs and the parameters.
using ParamVectorField = std::function<std::vector<tensor::Expr>(
    const std::vector<tensor::Expr> &x, const std::vector<tensor::Expr> &u,
    const std::vector<tensor::Expr> &p)>;

/// The linearization at (x_star, u_star) over the parameters:
/// f(x, u, p) = f0(p) + A(p) (x - x_star) + B(p) (u - u_star) plus the Lagrange remainder.
struct ParamLinearized {
    Tensor x_star;     ///< the expansion point (n)
    Tensor u_star;     ///< the expansion input (m)
    sets::Zonotope f0; ///< f at the point (n); generator i belongs to generator i of A
    sets::Zonotope A;  ///< the Jacobians by x (n, n): one generator per parameter, then the rest
    sets::Zonotope B;  ///< the Jacobians by u (n, m)
};

/// One step of alg::ParamLinearization: the set over the step and at its end, and the
/// linearization error that the next step starts from.
struct ParamStep {
    /// The set over the step.
    sets::Zonotope time_interval;
    /// The set at the end of the step.
    sets::Zonotope time_point;
    /// The linearization error.
    Tensor error;
};


// The System --------------------------------------------------------------------------------------

/// The nonlinear system x' = f(x, u, p) with the parameters p in an interval.
class NonlinParamSys : public ContDynamics {
  private:
    // Data ----------------------------------------------------------------------------------------

    int64_t n_;          ///< the number of states
    int64_t m_;          ///< the number of inputs
    int64_t q_;          ///< the number of parameters
    int64_t r_;          ///< the number of outputs
    ParamType type_;     ///< whether the parameters are constant or vary in time
    ParamVectorField f_; ///< the dynamics
    ParamVectorField g_; ///< the output equation; empty for y = x
    NonlinearSys joint_; ///< x' = f(x, (u, p)): the parameters as further inputs

  public:
    // Construction --------------------------------------------------------------------------------

    /// The system x' = f(x, u, p) with n states, m inputs and q parameters.
    NonlinParamSys(const ParamVectorField &f, int64_t n, int64_t m, int64_t q,
                   ParamType type = ParamType::constant);

    /// The same with the output equation y = g(x, u, p) of r components.
    NonlinParamSys(const ParamVectorField &f, int64_t n, int64_t m, int64_t q,
                   const ParamVectorField &g, int64_t r, ParamType type = ParamType::constant);


    // Basic ---------------------------------------------------------------------------------------

    /// The number q of parameters.
    int64_t param_dim() const noexcept { return q_; }

    /// Whether the parameters are constant or vary in time.
    ParamType type() const noexcept { return type_; }

    /// Whether the system has an output equation of its own (else y = x).
    bool has_output_equation() const noexcept { return static_cast<bool>(g_); }

    /// The system x' = f(x, (u, p)), whose inputs are those of this one, then the parameters.
    const NonlinearSys &joint() const noexcept { return joint_; }


    // Operations ----------------------------------------------------------------------------------

    /// The system x' = f(x, u, p) at the parameters p (q).
    NonlinearSys at(const Tensor &p) const;

    /// The parameters (q) that fit the states (and inputs) of trajectories best: the least squared
    /// error of the derivatives, or of the predicted states with alg.multi_step.
    Tensor estimate_parameter(const Trajectory &trajectories,
                              const alg::ParameterFit &alg = {}) const;

    /// The system without parameters: constant ones are further states z = (x, p), p' = 0; varying
    /// ones further inputs (u, p). Every run of this system is one of it.
    NonlinearSys nonlinear_sys() const;


    // Simulation ----------------------------------------------------------------------------------

    /// simulate from `num_samples` random points of initial_set (any set), inputs of input_set and
    /// parameters of parameter_set, constant over each run.
    Trajectory simulate_random(const ReachProblem<sets::Set> &problem, int64_t num_samples,
                               Rng &rng) const;

    /// The same from a fresh Rng(kSeed): the trajectories are the same at each call.
    Trajectory simulate_random(const ReachProblem<sets::Set> &problem, int64_t num_samples) const;


    // Reachability --------------------------------------------------------------------------------

    /// The first step of alg::ParamLinearization from R0 for the inputs U and the parameters P.
    ParamStep init_reach(const sets::Zonotope &R0, const std::optional<sets::Zonotope> &U,
                         const sets::Interval &P, const alg::ParamLinearization &alg) const;

    /// The linearization of a step from R over the parameters P: at the center of R moved by half
    /// a step of the flow at the centers of U and P, and at the center of U.
    ParamLinearized linearize(const sets::Zonotope &R, const std::optional<sets::Zonotope> &U,
                              const sets::Interval &P, double time_step) const;

    /// The outputs y = g(x, u, p) of the sets of R, for the inputs and the parameters of the
    /// problem; alg gives the order of the remainder (tensor_order_output).
    ReachSet<> output_set(const ReachSet<> &R, const ReachProblem<> &problem,
                          const alg::DiscreteLinearization &alg = {}) const;

    /// The step after `step`: as init_reach, then both sets are reduced.
    ParamStep post(const ParamStep &step, const std::optional<sets::Zonotope> &U,
                   const sets::Interval &P, const alg::ParamLinearization &alg) const;

    /// The reachable sets from problem.initial_set for the inputs of problem.input_set and the
    /// parameters of problem.parameter_set, by the algorithm: alg::Linearization or
    /// alg::LinearizationAdaptive on nonlinear_sys(), or alg::ParamLinearization.
    ReachSet<> reach(const ReachProblem<> &problem, const alg::ReachOf<NonlinParamSys> &alg) const;

    /// The same with the algorithm named `name` (cora::choices("NonlinParamSys.reach", "alg")) and
    /// its options by name.
    ReachSet<> reach(const ReachProblem<> &problem, std::string_view name,
                     const Options &options = {}) const;

    /// Refuses an algorithm that does not fit this system, at compile time.
    template <alg::DoesNotFit<alg::ReachOf<NonlinParamSys>> AlgorithmThatDoesNotFitThisSystem>
    ReachSet<> reach(const ReachProblem<> &,
                     const AlgorithmThatDoesNotFitThisSystem &) const = delete;

  protected:
    // Implementation of ContDynamics --------------------------------------------------------------

    int64_t dim_impl() const override { return n_; }
    int64_t input_dim_impl() const override { return m_; }
    int64_t output_dim_impl() const override { return r_; }
    Record record_impl() const override;
    Trajectory simulate_impl(const SimulationProblem &problem) const override;
    Tensor dynamics_impl(const Tensor &x, const std::optional<Tensor> &u) const override;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
