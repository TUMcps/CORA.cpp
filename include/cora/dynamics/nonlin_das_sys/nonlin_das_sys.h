// nonlin_das_sys - the class of nonlinear differential-algebraic systems
//
//           x' = f(x, y, u),   0 = g(x, y, u),   z = h(x, y, u)
//
// f and g are written on symbolic states x, algebraic variables y and inputs u (global/expr.h); the
// constructor differentiates them. The system has index 1: dg/dy is invertible along the reachable
// set. reach linearizes at the center of the set, eliminates y and bounds the linearization error
// by the Lagrange remainder of the second order. A decomposition into subsystems [Althoff, Krogh,
// TAC 2014] evaluates the remainder per subsystem on its own equations; the sign of the algebraic
// error and the coupling of the subsystems follow docs/cora-differences.md.
//
// Syntax:
//           NonlinDASys sys(f, g, n, m, p);
//           NonlinDASys sys(f, g, n, m, p, h, r);
//
// Inputs:
//           f - the dynamics of the states, written on symbolic states x[0..n-1], algebraic
//             variables y[0..p-1] and inputs u[0..m-1], returning one expression per state
//           g - the constraints, written on the same variables, returning one expression per
//             algebraic variable
//           n - the number of states
//           m - the number of inputs
//           p - the number of algebraic variables, and of constraints
//           h - the output equation, written on the same variables; default: the outputs are x
//           r - the number of outputs, at least 1
//
// Outputs:
//           sys - the differential-algebraic system x' = f(x, y, u), 0 = g(x, y, u) with n states,
//             m inputs and p algebraic variables
//
// See also: cora/dynamics/nonlinear_sys/nonlinear_sys.h, cora/global/expr.h

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   08-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/nonlinDASys.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/algorithms/nonlinear_simulate.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_reach.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/options_by_name.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace cora::dynamics {
// The dynamics and the results of its operations --------------------------------------------------

/// The right-hand side of f or g, given the symbolic x[0..n-1], y[0..p-1] and u[0..m-1].
using DaeDynamics = std::function<std::vector<tensor::Expr>(const std::vector<tensor::Expr> &x,
                                                            const std::vector<tensor::Expr> &y,
                                                            const std::vector<tensor::Expr> &u)>;

/// The affine system of a step with the algebraic variables eliminated: a Linearized, with f0 = f
/// at the point and u_const = f0 - C F^-1 g there, and what the algebraic variables add.
struct DaeLinearized : Linearized {
    Tensor y_star;              ///< the algebraic variables at the point (p)
    Tensor g_star;              ///< g at the point (p)
    Tensor D, E, F_inv, CF_inv; ///< dg/dx, dg/du, pinv(dg/dy) and df/dy * pinv(dg/dy)
};

/// The algebraic variables near an affine function of the state: y in y - S (x' - x) + w for the
/// states x'.
struct DaeRelation {
    Tensor x;         ///< the point of the states (n)
    Tensor y;         ///< the point of the algebraic variables (p)
    Tensor S;         ///< the slope (p, n)
    sets::Interval w; ///< the box about the affine function (p)
};

/// One step of reach: the sets over the step and at its end, the algebraic variables over the
/// step, and the bounds the next step starts from.
struct DaeStep {
    /// The reachable set over the step.
    sets::Zonotope time_interval;
    /// The reachable set at the end of the step.
    sets::Zonotope time_point;
    /// The set of the algebraic variables.
    sets::Zonotope algebraic;
    /// The linearization error of the states.
    Tensor error_x;
    /// The radius of the box of the algebraic variables about their linearization.
    Tensor error_y;
    /// The relation of the algebraic variables that holds over the step.
    DaeRelation relation;
};

struct DaeDecomposition; // after the class: it holds a decomposition into systems


// The System --------------------------------------------------------------------------------------

/// The differential-algebraic system x' = f(x, y, u), 0 = g(x, y, u).
class NonlinDASys : public ContDynamics {
  public:
    /// The system of n states, m inputs and p algebraic variables; f and g are called once, here.
    NonlinDASys(const DaeDynamics &f, const DaeDynamics &g, int64_t n, int64_t m, int64_t p);

    /// The same with the output equation z = h(x, y, u) of r components.
    NonlinDASys(const DaeDynamics &f, const DaeDynamics &g, int64_t n, int64_t m, int64_t p,
                const DaeDynamics &h, int64_t r);

    /// Whether the system has an output equation of its own (else the outputs are the states).
    bool has_output_equation() const noexcept { return output_ != nullptr; }

    /// The number p of constraints.
    int64_t constraint_dim() const { return p_; }

    /// The plain vector field f(x, u) of a continuous-time system does not exist here: the call
    /// with two arguments raises Error::not_supported.
    using ContDynamics::dynamics;

    /// f and g at the rows of x (N, n), y (N, p) and u (N, m) or one vector (m): (N, n) and
    /// (N, p); vectors x (n) and y (p) give vectors.
    Tensor dynamics(const Tensor &x, const Tensor &y, const Tensor &u) const;

    /// The value of the constraints g(x, y, u).
    Tensor constraints(const Tensor &x, const Tensor &y, const Tensor &u) const;

    /// The Jacobians of f and of g at the point x (n), y (p) and u (m): the blocks
    /// (f.x, f.u, f.y) and (g.x, g.u, g.y).
    std::pair<Jacobians, Jacobians> jacobian(const Tensor &x, const Tensor &y,
                                             const Tensor &u) const;

    /// The Hessians of f and g over the box x, y, u, derived by the first call that needs them.
    /// Error::out_of_domain unless f and g are twice differentiable on the box.
    std::pair<Hessians, Hessians> hessian_enclosure(const tensor::Range &x, const tensor::Range &y,
                                                    const tensor::Range &u) const;

    /// The algebraic variables y with g(x0, y, u0) = 0 by Newton's method from y0: the end point is
    /// the last Newton step, taken when its 2-norm is below 1e-10.
    Tensor consistent_initial_state(const Tensor &x0, const Tensor &y0, const Tensor &u0) const;

    /// The state and the algebraic variables with f = 0 and g = 0 at u0 by Newton's method on the
    /// stacked system from (x0, y0).
    std::pair<Tensor, Tensor> steady_state(const Tensor &x0, const Tensor &y0,
                                           const Tensor &u0) const;

    /// The affine system of a step from the point (x0, y0), the center of the set: expanded half a
    /// step along the flow with y made consistent.
    DaeLinearized linearize(const Tensor &x0, const Tensor &y0,
                            const std::optional<sets::Zonotope> &U, const Tensor &u_trans,
                            double time_step) const;

    /// The reachable sets from problem.initial_set with the piecewise constant inputs
    /// problem.input (a row per step), the input set and the guess y0_guess; the Lagrange remainder
    /// of a decomposition is that of its parts. `algebraic` is per step.
    ReachSet<> reach(const ReachProblem<> &problem, const alg::DaeReachOf &alg,
                     const DaeDecomposition *decomposition = nullptr) const;

    /// The same with the algorithm named `name` (cora::choices("NonlinDASys.reach", "alg")) and its
    /// options by name.
    ReachSet<> reach(const ReachProblem<> &problem, std::string_view name,
                     const DaeDecomposition *decomposition = nullptr,
                     const Options &options = {}) const;

    /// Refuses an algorithm that does not fit this system, at compile time.
    template <alg::DoesNotFit<alg::DaeReachOf> AlgorithmThatDoesNotFitThisSystem>
    ReachSet<> reach(const ReachProblem<> &, const AlgorithmThatDoesNotFitThisSystem &,
                     const DaeDecomposition * = nullptr) const = delete;

    /// The outputs h(x, y, u) of the sets of R and their algebraic variables, for the inputs of the
    /// problem; alg gives the order of the remainder (tensor_order_output).
    ReachSet<> output_set(const ReachSet<> &R, const ReachProblem<> &problem,
                          const alg::DiscreteLinearization &alg = {}) const;

    /// The first step of reach from R0; post continues from it.
    DaeStep init_reach(const ReachProblem<> &problem, const alg::DaeReach &alg,
                       const DaeDecomposition *decomposition = nullptr) const;

    /// The step after `step` with the input u_trans: as init_reach, then both sets
    /// are reduced.
    DaeStep post(const DaeStep &step, const ReachProblem<> &problem, const Tensor &u_trans,
                 const alg::DaeReach &alg, const DaeDecomposition *decomposition = nullptr) const;

    using Dynamics::simulate;

    /// A trajectory from the state x0 with the algebraic variables made consistent from y_guess,
    /// under the constant input u (vectors n, p, m): the classical Runge-Kutta method, y solved at
    /// every stage. The Trajectory holds the states x and, as y, the algebraic variables.
    Trajectory simulate(const Tensor &x0, const Tensor &y_guess, const Tensor &u, double t_final,
                        const alg::NonlinearSimulate &alg) const;

    /// The same with the algorithm named `name` (cora::choices("NonlinDASys.simulate", "alg")) and
    /// its options by name.
    Trajectory simulate(const Tensor &x0, const Tensor &y_guess, const Tensor &u, double t_final,
                        std::string_view name, const Options &options = {}) const;

    /// The same for an algorithm of one's own, whose run(sys, x0, y_guess, u, t_final) simulates.
    Trajectory
    simulate(const Tensor &x0, const Tensor &y_guess, const Tensor &u, double t_final,
             const alg::Algorithm<Trajectory(const NonlinDASys &, const Tensor &, const Tensor &,
                                             const Tensor &, double)> &alg) const;


    // The columns of CORA -------------------------------------------------------------------------

    /// The algebraic variables with g(x, y, u) = 0 by Newton's method from y, for one point (the
    /// columns (n, 1), (p, 1), (m, 1); more than one column is Error::dimension_mismatch); the last
    /// step is added if add_last (consistentInitialState), else not (priv_linearize's helper).
    Tensor newton_algebraic(const Tensor &x, const Tensor &y, const Tensor &u, bool add_last) const;

    /// f on columns: x (n, N), y (p, N) and u (m, N) or (m, 1), giving (n, N), unchecked.
    Tensor dynamics_columns(const Tensor &x, const Tensor &y, const Tensor &u) const;

    /// g on columns, as dynamics_columns, giving (p, N), unchecked.
    Tensor constraints_columns(const Tensor &x, const Tensor &y, const Tensor &u) const;

    /// The Jacobians of f and of g on columns, as dynamics_columns, unchecked.
    std::pair<Jacobians, Jacobians> jacobian_columns(const Tensor &x, const Tensor &y,
                                                     const Tensor &u) const;

    /// The check of a state x (n) and a guess y (p) of the operation `op`.
    void validate_state(const Tensor &x, const Tensor &y) const;


  protected:
    // Implementation of ContDynamics --------------------------------------------------------------

    int64_t dim_impl() const override { return n_; }
    int64_t input_dim_impl() const override { return m_; }
    /// The outputs are the states where the system has no output equation.
    int64_t output_dim_impl() const override { return output_ ? output_->output_dim() : n_; }
    Record record_impl() const override;
    Trajectory simulate_impl(const SimulationProblem &problem) const override;
    Tensor dynamics_impl(const Tensor &x, const std::optional<Tensor> &u) const override;

  private:
    // (f, g) as one system over (x, y) and u, derived on the first call
    friend const NonlinearSys &priv_dae_stacked(const NonlinDASys &sys);

    /// The variables of the expressions: the entries of x, then y, then u.
    std::vector<Tensor> variables(const Tensor &x, const Tensor &y, const Tensor &u) const;
    std::vector<tensor::Range> variables(const tensor::Range &x, const tensor::Range &y,
                                         const tensor::Range &u) const;

    struct Second; // the second derivatives, derived once on first use (nonlin_das_sys.cpp)

    int64_t n_, m_, p_;
    std::vector<tensor::Expr> f_, g_,
        jacobian_; ///< the rows of f then g; jacobian_ row-major (i, j)
    std::shared_ptr<Second> second_;
    /// h with the states (x, y) and the inputs u; none: the outputs are the states
    std::shared_ptr<const NonlinearSys> output_;
};


// The decomposition -----------------------------------------------------------------------------

/// One subsystem of a decomposition: its equations
/// on the states and constraints it owns, the other variables it reads as inputs. X, Y select its
/// states and constraints; Uy, Uu and Uv its inputs from y, from u and from the voltages v_gen.
struct DaeSubsystem {
    /// The system that the subsystem belongs to.
    NonlinDASys sys;
    /// The set X of the states.
    Tensor X;
    /// The set Y of the algebraic variables.
    Tensor Y;
    /// The set Uv of the inputs of the states.
    Tensor Uv;
    /// The set Uy of the inputs of the algebraic variables.
    Tensor Uy;
    /// The set Uu of the inputs.
    Tensor Uu;
};

/// A decomposition of the system into subsystems whose equations are the rows of f and g they own
///: the Lagrange remainder of the whole system is
/// the sum of the remainders of its parts.
struct DaeDecomposition {
    /// The subsystems of the partition.
    std::vector<DaeSubsystem> subsystems;
    Tensor v_gen; ///< the constant voltages (nv) the inputs of Uv read
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
