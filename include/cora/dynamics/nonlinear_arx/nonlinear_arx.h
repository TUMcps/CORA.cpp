// nonlinear_arx - the class of nonlinear ARX models
//
//           y(k) = f(y(k-p), ..., y(k-1), u(k-p), ..., u(k))
//
// f is written on symbolic expressions (cora/global/expr.h) of the window of the p past outputs and
// the p + 1 latest inputs; its derivatives are those of a NonlinearSys of q components. The first p
// outputs of a run are given. reach runs the state-space form whose state holds the window of
// outputs and the p past inputs, so that every input set enters once.
//
// Syntax:
//           NonlinearARX sys(f, q, m, p, dt);
//
// Inputs:
//           f - the equation, written on symbolic expressions of the window of the p past outputs
//             (p q, oldest first) and the p + 1 latest inputs ((p + 1) m, oldest first), returning
//             the q outputs
//           q - the number of outputs
//           m - the number of inputs
//           p - the order: the number of past outputs, at least 1
//           dt - the sampling time, positive and finite
//
// Outputs:
//           sys - the nonlinear ARX model of order p with q outputs and m inputs
//
// See also: linear_arx.h, nonlinear_sys_dt.h

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   08-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/nonlinearARX.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/algorithms/conform.h"
#include "cora/dynamics/dynamics/algorithms/conform_white.h"
#include "cora/dynamics/dynamics/algorithms/dmd.h"
#include "cora/dynamics/dynamics/algorithms/nonlinear_identify.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/options_by_name.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <string_view>

namespace cora::dynamics {

/// The nonlinear ARX model y(k) = f(y(k-p..k-1), u(k-p..k)).
class NonlinearARX : public DiscDynamics {
  private:
    // Data ----------------------------------------------------------------------------------------

    InputVectorField fun_; ///< the function f of the window and the inputs, as given
    NonlinearSys f_;       ///< f as a NonlinearSys of q components over the window and the inputs
    int64_t m_;            ///< the number of inputs
    int64_t p_;            ///< the order: the number of past time points

  public:
    // Construction --------------------------------------------------------------------------------

    /// The model y(k) = f(window, inputs) of q outputs, m inputs and order p; f is called once.
    NonlinearARX(const InputVectorField &f, int64_t q, int64_t m, int64_t p, double time_step);


    // Basic ---------------------------------------------------------------------------------------

    /// The order p of the model.
    int64_t order() const noexcept { return p_; }

    /// f as a NonlinearSys of the window (p q states) and the inputs ((p + 1) m) with q components.
    const NonlinearSys &equation() const noexcept { return f_; }

    /// f at the rows of windows (N, p q) and inputs (N, (p + 1) m): (N, q).
    Tensor next_output(const Tensor &window, const std::optional<Tensor> &inputs) const;


    // Operations ----------------------------------------------------------------------------------

    /// The model as a NonlinearSysDT: the state is the window, the input
    /// the p + 1 latest inputs, x+ = [the window without its oldest output; f(x, u)].
    NonlinearSysDT nonlinear_sys_dt() const;


    // Simulation ----------------------------------------------------------------------------------

    using Dynamics::simulate;

    /// Runs from the first p outputs y0 (M, p, q) (or (p, q)) over t_final / time_step steps under
    /// the inputs u ((m), (K, m) or (M, K, m), K = steps + 1): u and y.
    Trajectory simulate(const Tensor &y0, double t_final,
                        const std::optional<Tensor> &u = std::nullopt) const;


    // Reachability --------------------------------------------------------------------------------

    /// The reachable outputs: the window of the first p outputs problem.initial_set
    /// (p q) under u_nom + U, by the algorithm (alg::DiscreteLinearization or one of one's own):
    /// the outputs, in time_point.
    ReachSet<> reach(const ReachProblem<> &problem, const alg::ReachOf<NonlinearARX> &alg) const;

    /// The same with the algorithm named `name` (cora::choices("NonlinearARX.reach", "alg")) and
    /// its options by name.
    ReachSet<> reach(const ReachProblem<> &problem, std::string_view name,
                     const Options &options = {}) const;

    /// Refuses an algorithm that does not fit this system, at compile time.
    template <alg::DoesNotFit<alg::ReachOf<NonlinearARX>> AlgorithmThatDoesNotFitThisSystem>
    ReachSet<> reach(const ReachProblem<> &,
                     const AlgorithmThatDoesNotFitThisSystem &) const = delete;

    /// The state-space form [window; u(k-p..k-1)] of the model, with the input u(k): a
    /// discrete-time nonlinear system of n + p m states, whose reach is that of the model.
    NonlinearSysDT state_space() const;


    // Conformance and identification --------------------------------------------------------------

    /// Reachset conformance synthesis: R0 (the window) and U (V
    /// entering with the output) scaled so that the measured outputs lie in the reachable outputs
    /// of the model linearized along every test case; the centers stay (CORA).
    ConformResult conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                          const alg::Conform &alg = alg::ConformWhite{}) const;

    /// The same with the algorithm named `name` (cora::choices("NonlinearARX.conform", "alg")) and
    /// its options by name.
    ConformResult conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                          std::string_view name, const Options &options = {}) const;

    /// The same for an algorithm of one's own, whose run(sys, test_suite, problem) decides.
    ConformResult
    conform(const Trajectory &test_suite, const ReachProblem<> &problem,
            const alg::Algorithm<ConformResult(const NonlinearARX &, const Trajectory &,
                                               const ReachProblem<> &)> &alg) const;

    /// The general output model of `steps` time points of the model linearized along the run from
    /// y0 (p, q) under u (K, m): C, D as LinearARX::general_output_model, E (K, K, q, q) and F (K,
    /// K, p q, q) the maps of the linearization errors l(j), the nominal outputs y (1, K, q).
    GeneralOutputModel general_output_model(int64_t steps, const Tensor &y0,
                                            const std::optional<Tensor> &u) const;

    /// The model y(k) = Theta phi(window, inputs) of order p fit to the outputs (else the states)
    /// of trajectories resampled at time_step (default: the mean step); CORA identifies the model
    /// by genetic programming, here by the algorithms of NonlinearSysDT::identify.
    static NonlinearARX identify(const Trajectory &trajectories,
                                 const alg::NonlinearIdentify &alg = alg::Dmd{}, int64_t order = 2,
                                 const IdentifyBasis &basis = {},
                                 std::optional<double> time_step = std::nullopt);

    /// The same with the algorithm named `name` (cora::choices("NonlinearARX.identify", "alg")) and
    /// its options by name.
    static NonlinearARX identify(const Trajectory &trajectories, std::string_view name,
                                 int64_t order = 2, const IdentifyBasis &basis = {},
                                 std::optional<double> time_step = std::nullopt,
                                 const Options &options = {});

    /// The same for an algorithm of one's own, whose run(trajectories, order, basis, time_step)
    /// fits.
    static NonlinearARX
    identify(const Trajectory &trajectories,
             const alg::Algorithm<NonlinearARX(const Trajectory &, int64_t, const IdentifyBasis &,
                                               std::optional<double>)> &alg,
             int64_t order = 2, const IdentifyBasis &basis = {},
             std::optional<double> time_step = std::nullopt);

  protected:
    // Implementation of DiscDynamics --------------------------------------------------------------

    /// The window p q of past outputs.
    int64_t dim_impl() const override { return p_ * output_dim(); }
    int64_t input_dim_impl() const override { return m_; }
    /// The number q of outputs.
    int64_t output_dim_impl() const override { return f_.output_dim(); }
    Record record_impl() const override;
    /// The runs from the window problem.initial_state, as simulate(y0, t_final, u).
    Trajectory simulate_impl(const SimulationProblem &problem) const override;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
