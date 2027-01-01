// nonlinear_sys - the class of nonlinear systems
//
//           x' = f(x, u)
//
// f is written on symbolic states and inputs (cora/global/expr.h) and called once, by the
// constructor, which differentiates it: the Jacobians and the Hessians that reach needs are exact,
// the third-order tensor is derived on its first use. A system has one initial set and no batches.
// Everything is computed on tensors, so gradients flow through reach and simulate with respect to
// the initial set; the decisions (which generators a reduction keeps, how often the linearization
// error is enlarged) are made on the values.
//
// Syntax:
//           NonlinearSys sys(f, n);
//           NonlinearSys sys(f, n, m);
//           NonlinearSys sys(f, n, m, r);
//
// Inputs:
//           f - the dynamics, written on symbolic states x[0..n-1] and inputs u[0..m-1]: f(x), or
//             f(x, u) returning one expression per component
//           n - the number of states
//           m - the number of inputs
//           r - the number of components of f, if not n (the output equation y = f(x, u) of a
//             discrete-time system)
//
// Outputs:
//           sys - the nonlinear system x' = f(x, u) with n states, m inputs and r components of f
//
// See also: linear_sys.h, algorithms.h, expr.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/nonlinearSys.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/algorithms/dmd.h"
#include "cora/dynamics/dynamics/algorithms/nonlinear_identify.h"
#include "cora/dynamics/dynamics/algorithms/nonlinear_simulate.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_minkdiff.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_parallelotope.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_projection.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_scaling.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/nonlinear_reach.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization_adaptive.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/options_by_name.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cora::specification {
class Stl;
} // namespace cora::specification

namespace cora::dynamics {
struct ProvenModel; // the trees the steps of reach evaluate (private/priv_domain.h)


// The dynamics and the results of its operations --------------------------------------------------

/// The right-hand side of x' = f(x): the n components, given the states x[0], ..., x[n-1].
using VectorField = std::function<std::vector<tensor::Expr>(const std::vector<tensor::Expr> &x)>;

/// The right-hand side of x' = f(x, u), given the states x[0..n-1] and the inputs u[0..m-1].
using InputVectorField = std::function<std::vector<tensor::Expr>(
    const std::vector<tensor::Expr> &x, const std::vector<tensor::Expr> &u)>;

/// Raises if the kind of basis functions is none of the four (unless the templates are the user's).
inline void check_basis_kind(const std::string &kind, bool has_phi) {
    if (!(has_phi || kind == "quad" || kind == "cubic" || kind == "trig" || kind == "all")) {
        CORA_FAIL(Error::wrong_value,
                  "basis.kind must be 'quad', 'cubic', 'trig' or 'all', got '" + kind + "'");
    }
}

/// The template functions phi(x, u) of identify: the factors x, cos x,
/// sin x ("trig", "all"; and u unless input_affine), their products of two (and of three for
/// "cubic", "all"), then 1 and, if input_affine, u; or phi, the user's own.
struct IdentifyBasis {
    std::string kind = "trig";                          ///< "quad", "cubic", "trig" or "all"
    bool input_affine = true;                           ///< the inputs enter linearly
    std::optional<InputVectorField> phi = std::nullopt; ///< the templates of the user

    /// Refuses invalid values of the options.
    void validate() const {
        // check inputs
        Validation checks;
        if (checks.on()) {
            check_basis_kind(kind, phi.has_value());
        }
    }
};

/// The affine system of a step: x' = A x + u
/// with u in U + u_const, expanded at (x_star, u_star).
struct Linearized {
    Tensor x_star;    ///< the expansion point (n)
    Tensor u_star;    ///< the expansion input (m)
    Tensor f0;        ///< f at the expansion point (n)
    LinearSys sys;    ///< x' = A x with the input u in the state space (B = I)
    sets::Zonotope U; ///< B (U - u_star) without its center
    Tensor u_const;   ///< f0 plus that center (n)
};

/// One step of reach: the set over the step and at its end, and the linearization error that
/// the next step starts from.
struct NonlinearStep {
    /// The set over the step.
    sets::Zonotope time_interval;
    /// The set at the end of the step.
    sets::Zonotope time_point;
    /// The linearization error.
    Tensor error;
};


// The polynomial zonotopes of alg poly ------------------------------------------------------------

/// The sets of reach with alg::Polynomialization: the same fields as NonlinearStep.
struct PolyNonlinearStep {
    /// The polynomial set over the step.
    sets::PolyZonotope time_interval;
    /// The polynomial set at the end of the step.
    sets::PolyZonotope time_point;
    /// The linearization error.
    Tensor error;
};


// The System --------------------------------------------------------------------------------------

/// The nonlinear system x' = f(x, u).
class NonlinearSys : public ContDynamics {
  private:
    struct ThirdOrder; // the third-order tensor, derived once on first use (nonlinear_sys.cpp)


    // Data ----------------------------------------------------------------------------------------

    int64_t n_;                   ///< the number of states
    int64_t m_;                   ///< the number of inputs
    int64_t r_;                   ///< the number of components of f (the rows of the derivatives)
    std::vector<tensor::Expr> f_; ///< the dynamics, one expression per component
    std::vector<tensor::Expr> jacobian_; ///< the Jacobian, row-major over (i, j)
    std::vector<tensor::Expr> hessian_;  ///< the Hessians, row-major over (i, j, k)
    std::shared_ptr<ThirdOrder> third_;  ///< the third-order derivatives, derived on first use
    std::shared_ptr<const ProvenModel> model_; ///< what the steps of reach evaluate

  public:
    // Construction --------------------------------------------------------------------------------

    /// The system x' = f(x) of dimension n; f is called once, here.
    NonlinearSys(const VectorField &f, int64_t n);

    /// The system x' = f(x, u) with n states and m inputs; f is called once, here.
    NonlinearSys(const InputVectorField &f, int64_t n, int64_t m);

    /// The system x' = f(x, u) read through r components, as the output equation y = g(x, u) of a
    /// discrete-time system: the derivatives have r rows; f is called once, here.
    NonlinearSys(const InputVectorField &f, int64_t n, int64_t m, int64_t r);


    // Basic ---------------------------------------------------------------------------------------

    /// Whether all second derivatives of f vanish identically.
    bool is_affine() const;
    /// The components of f, as written on the symbolic states and inputs.
    const std::vector<tensor::Expr> &expressions() const { return f_; }


    // Operators -----------------------------------------------------------------------------------

    /// isequal at the default tolerance.
    bool operator==(const NonlinearSys &other) const { return isequal(other); }

    /// The negation of operator==.
    bool operator!=(const NonlinearSys &other) const { return !isequal(other); }


    // Operations ----------------------------------------------------------------------------------

    /// The Hessians of the components over z = (x, u) at the point: n matrices
    /// (n + m, n + m); x (n) and u (m).
    std::vector<Tensor> hessian(const Tensor &x,
                                const std::optional<Tensor> &u = std::nullopt) const;

    /// Whether the two are equal up to tol (the default tolerance), see the file isequal.cpp.
    bool isequal(const NonlinearSys &other, Tol tol = std::nullopt) const;

    /// The same against a linear system, as functions.
    bool isequal(const LinearSys &other, Tol tol = std::nullopt) const;

    /// The Jacobians at the point x (n) and the input u (m): x holds A, u holds B, y is empty.
    Jacobians jacobian(const Tensor &x, const std::optional<Tensor> &u = std::nullopt) const;


    // Simulation ----------------------------------------------------------------------------------

    /// Trajectories from the points initial_state (N, n) at the times k*time_step, k = 0..steps,
    /// with the constant input `input` (N, m) or (m); one trajectory per start point. Without a
    /// time_step, every integration step.
    Trajectory simulate(const SimulationProblem &problem, const alg::NonlinearSimulate &alg) const;

    /// The simulate of every system (the default algorithm), beside those with an algorithm.
    // NOLINTBEGIN(clones): the one line that every system with its own simulate has
    using Dynamics::simulate;
    // NOLINTEND(clones)

    /// The same with the algorithm named `name` (cora::choices("NonlinearSys.simulate", "alg")) and
    /// its options by name.
    Trajectory simulate(const SimulationProblem &problem, std::string_view name,
                        const Options &options = {}) const;

    /// The same for an algorithm of one's own, whose run(sys, problem) computes the trajectories;
    /// the problem and the options are checked as for a built-in algorithm.
    Trajectory
    simulate(const SimulationProblem &problem,
             const alg::AlgorithmOf<Trajectory, NonlinearSys, SimulationProblem> &alg) const;

    /// simulate from `num_samples` random points of initial_set (any set) and inputs of input_set,
    /// drawn as alg samples them (alg::RungeKutta4: uniform, constant inputs); the problem is that
    /// of reach. rng is a fresh Rng(kSeed) if left out; a time_step of 0 gives every step.
    Trajectory simulate_random(const ReachProblem<sets::Set> &problem,
                               const alg::NonlinearSimulateRandom &alg, int64_t num_samples,
                               Rng &rng) const;

    /// The same from a fresh Rng(kSeed): the trajectories are the same at each call.
    Trajectory simulate_random(const ReachProblem<sets::Set> &problem,
                               const alg::NonlinearSimulateRandom &alg, int64_t num_samples) const;

    /// The default algorithm, dense output, with the generator rng.
    Trajectory simulate_random(const ReachProblem<sets::Set> &problem, int64_t num_samples,
                               Rng &rng) const;

    /// The default algorithm and a fresh Rng(kSeed).
    Trajectory simulate_random(const ReachProblem<sets::Set> &problem, int64_t num_samples) const;

    /// The same with the algorithm named `name` (cora::choices("NonlinearSys.simulate_random",
    /// "alg")) and its options by name.
    Trajectory simulate_random(const ReachProblem<sets::Set> &problem, std::string_view name,
                               int64_t num_samples, Rng &rng, const Options &options = {}) const;

    /// The same for an algorithm of one's own: its run(sys, problem) simulates from the points.
    Trajectory
    simulate_random(const ReachProblem<sets::Set> &problem,
                    const alg::AlgorithmOf<Trajectory, NonlinearSys, SimulationProblem> &alg,
                    int64_t num_samples, Rng &rng) const;

    /// The same from a fresh Rng(kSeed).
    Trajectory
    simulate_random(const ReachProblem<sets::Set> &problem,
                    const alg::AlgorithmOf<Trajectory, NonlinearSys, SimulationProblem> &alg,
                    int64_t num_samples) const;


    // Reachability --------------------------------------------------------------------------------

    /// f over the box x (bounds (n, 1)) and u (bounds (m, 1)): a range of shape (n, 1).
    tensor::Range enclosure(const tensor::Range &x,
                            const std::optional<tensor::Range> &u = std::nullopt) const;

    /// The Hessian d2f_i/dz_j dz_k over the box, row-major (i, j, k), each a range of shape (1, 1),
    /// empty if identically 0. Error::out_of_domain unless f is twice differentiable on the box.
    Hessians hessian_enclosure(const tensor::Range &x,
                               const std::optional<tensor::Range> &u = std::nullopt) const;

    /// The affine system of a step from R with the input set U: expanded at
    /// the center of R moved by half a step of the flow, and at the center of U.
    Linearized linearize(const sets::Zonotope &R, const std::optional<sets::Zonotope> &U,
                         double time_step) const;

    /// linearize from the center (n) of a set of any class, unchecked (the algorithms check).
    Linearized linearize_impl(const Tensor &center, const std::optional<sets::Zonotope> &U,
                              double time_step) const;

    /// The reachable sets from problem.initial_set with the input set problem.input_set, by the
    /// algorithm: a built-in one (alg::Linearization, alg::LinearizationAdaptive) or one of one's
    /// own with run(sys, problem) or start(sys, problem).
    ReachSet<> reach(const ReachProblem<> &problem, const alg::ReachOf<NonlinearSys> &alg) const;

    /// The same with the algorithm named `name` (cora::choices("NonlinearSys.reach", "alg")) and
    /// its options by name.
    ReachSet<> reach(const ReachProblem<> &problem, std::string_view name,
                     const Options &options = {}) const;

    /// Refuses an algorithm that does not fit this system, at compile time.
    template <alg::DoesNotFit<alg::ReachOf<NonlinearSys>> AlgorithmThatDoesNotFitThisSystem>
    ReachSet<> reach(const ReachProblem<> &,
                     const AlgorithmThatDoesNotFitThisSystem &) const = delete;

    /// The first step of reach from R0; post continues from it.
    NonlinearStep init_reach(const sets::Zonotope &R0, const std::optional<sets::Zonotope> &U,
                             const alg::NonlinearReach &alg) const;

    /// The step after `step`: as init_reach, then both sets are reduced.
    NonlinearStep post(const NonlinearStep &step, const std::optional<sets::Zonotope> &U,
                       const alg::NonlinearReach &alg) const;

    /// The reachable sets from a polynomial zonotope by the algorithm: alg::Polynomialization,
    /// alg::Linearization (keeps the dependency through the linear part only),
    /// alg::PolynomializationAdaptive (tunes the steps; their times are in `time`), or your own.
    ReachSet<sets::PolyZonotope>
    reach(const ReachProblem<sets::PolyZonotope> &problem,
          const alg::ReachOf<NonlinearSys, sets::PolyZonotope> &alg) const;

    /// The same with the algorithm named `name` (cora::choices("ReachSet<sets.reach", "alg")) and
    /// its options by name.
    ReachSet<sets::PolyZonotope> reach(const ReachProblem<sets::PolyZonotope> &problem,
                                       std::string_view name, const Options &options = {}) const;

    /// Refuses an algorithm that does not fit this system, at compile time.
    template <alg::DoesNotFit<alg::ReachOf<NonlinearSys, sets::PolyZonotope>>
                  AlgorithmThatDoesNotFitThisSystem>
    ReachSet<sets::PolyZonotope> reach(const ReachProblem<sets::PolyZonotope> &,
                                       const AlgorithmThatDoesNotFitThisSystem &) const = delete;

    /// An inner approximation of the reachable set from a polytope by alg::InnerMinkdiff,
    /// InnerScaling, InnerProjection, InnerParallelotope (or one of one's own): time_point[k] holds
    /// states that the system reaches at k time_step of the result; sets over steps where noted.
    ReachSet<sets::Set> reach(const ReachProblem<sets::Polytope> &problem,
                              const alg::InnerReachOf &alg) const;

    /// The same with the algorithm named `name` (cora::choices("NonlinearSys.reach", "alg")) and
    /// its options by name.
    ReachSet<sets::Set> reach(const ReachProblem<sets::Polytope> &problem, std::string_view name,
                              const Options &options = {}) const;

    /// Refuses an algorithm that does not fit this system, at compile time.
    template <alg::DoesNotFit<alg::InnerReachOf> AlgorithmThatDoesNotFitThisSystem>
    ReachSet<sets::Set> reach(const ReachProblem<sets::Polytope> &,
                              const AlgorithmThatDoesNotFitThisSystem &) const = delete;

    /// The first step of that reach; post continues from it.
    PolyNonlinearStep init_reach(const sets::PolyZonotope &R0,
                                 const std::optional<sets::Zonotope> &U,
                                 const alg::Polynomialization &alg) const;

    /// The step after `step`: as init_reach, then both sets are reduced.
    PolyNonlinearStep post(const PolyNonlinearStep &step, const std::optional<sets::Zonotope> &U,
                           const alg::Polynomialization &alg) const;

    /// The same two steps for alg "lin" from a polynomial zonotope.
    PolyNonlinearStep init_reach(const sets::PolyZonotope &R0,
                                 const std::optional<sets::Zonotope> &U,
                                 const alg::Linearization &alg) const;

    /// The next polynomial step from a step, with the input set U.
    PolyNonlinearStep post(const PolyNonlinearStep &step, const std::optional<sets::Zonotope> &U,
                           const alg::Linearization &alg) const;

    /// The checks of the sets of the operation `op`: R one zonotope of the states, U one of the
    /// inputs, as for reach, linearize, init_reach and post.
    void validate_sets(const sets::Zonotope &R, const std::optional<sets::Zonotope> &U) const;

    /// The checks of the input set U of the operation `op`: only for a system with inputs, one
    /// zonotope of them.
    void validate_inputs(const std::optional<sets::Zonotope> &U) const;

    /// The checks of the sets of the operation `op` on polynomial zonotopes: R of the dimension of
    /// the system, and the input set U.
    void validate_poly_sets(const sets::PolyZonotope &R,
                            const std::optional<sets::Zonotope> &U) const;

    /// The checks of a step of the operation `op` on polynomial zonotopes for either algorithm:
    /// the set R, the input set U, the algorithm alg and the error of the step (post only).
    template <class Alg>
    void validate_poly_step(const sets::PolyZonotope &R, const std::optional<Tensor> &error,
                            const std::optional<sets::Zonotope> &U, const Alg &alg) const;

    /// The third derivatives d3f_i/dz_j dz_k dz_l over the box, row-major (i, j, k, l), empty where
    /// identically 0.
    std::vector<std::optional<tensor::Range>>
    third_order_enclosure(const tensor::Range &x,
                          const std::optional<tensor::Range> &u = std::nullopt) const;


    // Verification --------------------------------------------------------------------------------

    /// Whether the formula spec holds for every run of problem: the reachable set by alg, model
    /// checked by method ("rtl", "signals" or "incremental"); false if it is not shown.
    bool verify(const ReachProblem<> &problem, const specification::Stl &spec,
                const alg::ReachOf<NonlinearSys> &alg, const std::string &method = "rtl") const;


    // Conformance and identification --------------------------------------------------------------

    /// The system x' = Theta phi(x, u) fit to the states (and inputs) of trajectories: the template
    /// functions of basis, Theta by alg from the derivatives of the data.
    static NonlinearSys identify(const Trajectory &trajectories,
                                 const alg::NonlinearIdentify &alg = alg::Dmd{},
                                 const IdentifyBasis &basis = {});

    /// The same with the algorithm named `name` (cora::choices("NonlinearSys.identify", "alg")) and
    /// its options by name.
    static NonlinearSys identify(const Trajectory &trajectories, std::string_view name,
                                 const IdentifyBasis &basis = {}, const Options &options = {});

    /// The same for an algorithm of one's own, whose run(trajectories, basis) fits the system.
    static NonlinearSys
    identify(const Trajectory &trajectories,
             const alg::Algorithm<NonlinearSys(const Trajectory &, const IdentifyBasis &)> &alg,
             const IdentifyBasis &basis = {});

  protected:
    // Implementation of ContDynamics --------------------------------------------------------------

    int64_t dim_impl() const override { return n_; }
    int64_t input_dim_impl() const override { return m_; }
    /// The number of components of f (n, but the r of the output equation of a NonlinearSysDT).
    int64_t output_dim_impl() const override { return r_; }
    Record record_impl() const override;
    Trajectory simulate_impl(const SimulationProblem &problem) const override;
    Tensor dynamics_impl(const Tensor &x, const std::optional<Tensor> &u) const override;

  private:
    // Private -------------------------------------------------------------------------------------

    /// The points of simulate per time point, each (N, n).
    std::vector<Tensor> simulate_points(const SimulationProblem &problem,
                                        const alg::NonlinearSimulate &alg) const;

    /// dynamics on the columns of CORA: x (n, N) and u (m, N) or (m, 1), giving (n, N).
    Tensor dynamics_columns(const Tensor &x, const std::optional<Tensor> &u) const;

    /// The Jacobians at the column x (n, 1) and the input column u (m, 1), unchecked.
    Jacobians jacobian_columns(const Tensor &x, const std::optional<Tensor> &u) const;

    /// The variables of the expressions: the entries of x, then those of u.
    std::vector<Tensor> variables(const Tensor &x, const std::optional<Tensor> &u) const;
    std::vector<tensor::Range> variables(const tensor::Range &x,
                                         const std::optional<tensor::Range> &u) const;

    /// The checks of a point x (n) and an input u (m) of the derivatives.
    void validate_vectors(const Tensor &x, const std::optional<Tensor> &u) const;

    /// The checks of the boxes (n, 1) and (m, 1) of the ranges.
    void validate_point(const Tensor &x, const std::optional<Tensor> &u) const;

    // the steps of reach read model_
    friend const ProvenModel &priv_model(const NonlinearSys &sys);
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
