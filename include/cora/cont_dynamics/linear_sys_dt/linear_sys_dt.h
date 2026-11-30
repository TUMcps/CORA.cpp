// linear_sys_dt - the discrete-time linear system x(k+1) = A x + B u + c + E w, as linearSysDT
//
// The output is y(k) = C x + D u + k + F v. Every matrix but A is optional: B, D absent mean no
// input, c, k zero, C the identity, E, F no disturbance and no noise. The uncertain quantities of
// reach and of conformance are sets of deviations from a nominal run (CORA's convention): x(0) in
// x0 + R0, u(k) in u_nom(k) + U, w(k) in W, v(k) in V. All arrays are Tensors, so a system, its
// simulation, its reachable sets and its conformance cost run on any backend and device, and on
// torch gradients flow from the measurements and the matrices to the result.
//
// Syntax:     LinearSysDT sys(A, dt);   LinearSysDT sys(A, B, c, C, D, k, E, F, dt);
//             Trajectory T = sys.simulate(x0, t_final, u);
//             ConformResult r = sys.conform(suite, {.initial_set = R0, .input_set = U});
// Operations: the constructors (linear_sys_dt.cpp), simulate, reach, output_set, compute_go,
//             identify, conform, isconform, linear_arx (one file each); the private algorithms of
//             conform and identify in private/
// See also:   cora/cont_dynamics/trajectory/trajectory.h,
// cora/cont_dynamics/linear_sys/linear_sys.h
//
// CORA: contDynamics/@linearSysDT/linearSysDT.m
// CORA authors: Matthias Althoff, Mark Wetzlinger
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/cont_set/zonotope/zonotope.h"

#include <optional>
#include <string>
#include <vector>

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora {

class LinearARX;

// Problems and Results ----------------------------------------------------------------------------

/// The uncertain sets of a discrete-time linear system (CORA's params), the nominal input of reach
/// and the horizon (conformance: 0 is the whole suite, infinity asks isconform for every horizon).
struct DiscreteProblem {
    std::optional<Zonotope> initial_set = std::nullopt;     ///< R0 (CORA's R0), required
    std::optional<Zonotope> input_set = std::nullopt;       ///< U (CORA's U)
    std::optional<Zonotope> disturbance_set = std::nullopt; ///< W (CORA's W)
    std::optional<Zonotope> noise_set = std::nullopt;       ///< V (CORA's V)
    std::optional<Tensor> input = std::nullopt;             ///< u_nom of reach (CORA's uTransVec)
    double t_final = 0;                                     ///< the horizon (CORA's tFinal)

    static constexpr auto fields() {
        return std::make_tuple(field("initial_set", &DiscreteProblem::initial_set),
                               field("input_set", &DiscreteProblem::input_set),
                               field("disturbance_set", &DiscreteProblem::disturbance_set),
                               field("noise_set", &DiscreteProblem::noise_set),
                               field("input", &DiscreteProblem::input),
                               field("t_final", &DiscreteProblem::t_final));
    }
};

/// The GO model (CORA's p_GO) of K time points: A (K, n, n), B (K, K, n, m), C (K, p, n) and
/// D (K, K, p, m) as compute_go.cpp states them, and the nominal run x (M, K + 1, n), y (M, K, p).
struct GOModel {
    Tensor A, B, C, D;
    std::optional<Tensor> x = std::nullopt, y = std::nullopt;
    /// The maps (K, K, ., q) of the linearization errors l(j) to the states and the outputs of a
    /// nonlinear ARX model (CORA's F and E); none for a linear model.
    std::optional<Tensor> F = std::nullopt, E = std::nullopt;
};

/// What conform returns: the conformant sets, the cost (with the gradient of the optimal value on
/// torch), the scaling factors, the deviations y - y_nom (M, S, K, p) of the new centers, and
/// whether a solution exists.
struct ConformResult {
    DiscreteProblem sets;
    Tensor cost, scaling, deviations;
    bool feasible = false;
};

/// What isconform returns: whether every measurement lies in its reachable output set, the
/// deviations (M, S, K, p) and the flags (M, S, K), 1 inside (NaN measurements count as inside).
struct ConformCheck {
    bool conform = false;
    Tensor deviations, inside;
};

// The System --------------------------------------------------------------------------------------

class LinearSysDT {
  public:
    /// The autonomous system x(k+1) = A x(k), y = x, with the sampling time time_step.
    LinearSysDT(Tensor A, double time_step);

    /// The full system; an absent matrix is described above (CORA's argument order).
    LinearSysDT(Tensor A, std::optional<Tensor> B, std::optional<Tensor> c, std::optional<Tensor> C,
                std::optional<Tensor> D, std::optional<Tensor> k, std::optional<Tensor> E,
                std::optional<Tensor> F, double time_step);

    const Tensor &A() const noexcept { return A_; }
    const std::optional<Tensor> &B() const noexcept { return B_; }
    const std::optional<Tensor> &c() const noexcept { return c_; }
    const std::optional<Tensor> &C() const noexcept { return C_; }
    const std::optional<Tensor> &D() const noexcept { return D_; }
    const std::optional<Tensor> &k() const noexcept { return k_; }
    const std::optional<Tensor> &E() const noexcept { return E_; }
    const std::optional<Tensor> &F() const noexcept { return F_; }
    double time_step() const noexcept { return time_step_; }
    int64_t dim() const { return A_.shape().back(); } ///< n
    int64_t input_dim() const;                        ///< m (0 without B and D)
    int64_t output_dim() const;                       ///< p
    int64_t disturbance_dim() const;                  ///< r (0 without E)
    int64_t noise_dim() const;                        ///< s (0 without F)

    /// Runs from the rows of x0 (M, n) over t_final / time_step steps under the inputs u, the
    /// disturbances w and the noise v: each one vector, (steps, .) or (steps + 1, .) per step, or
    /// with a leading M per run (CORA's simulate). The runs as a Trajectory with x and y.
    Trajectory simulate(const Tensor &x0, double t_final,
                        const std::optional<Tensor> &u = std::nullopt,
                        const std::optional<Tensor> &w = std::nullopt,
                        const std::optional<Tensor> &v = std::nullopt) const;

    /// The reachable states and outputs at the multiples of the sampling time (CORA's reach,
    /// linAlg "standard"): from problem.initial_set under u_nom + U, W and V.
    ReachSetDT reach(const DiscreteProblem &problem, const alg::LinearDiscreteReach &alg) const;

    /// The outputs C R + D (U + u) + k + F V of the states R at step `step` (CORA's outputSet).
    Zonotope output_set(const Zonotope &R, const DiscreteProblem &problem, int64_t step = 0) const;

    /// The GO matrices of `steps` time points and, given the nominal initial states x0 (M, n) and
    /// inputs u (M, K_u, m), the nominal run (CORA's computeGO).
    GOModel compute_go(int64_t steps, const std::optional<Tensor> &x0 = std::nullopt,
                       const std::optional<Tensor> &u = std::nullopt) const;

    /// The system [A c B] fit to the trajectories (CORA's identify): the states of every
    /// trajectory, resampled at time_step (default: their mean step).
    static LinearSysDT identify(const Trajectory &trajectories, const alg::LinearIdentify &alg,
                                std::optional<double> time_step = std::nullopt);

    /// Reachset conformance synthesis (CORA's conform, white box): the sets of problem scaled and
    /// moved so that the reachable outputs hold every measurement of the test suite at least cost.
    ConformResult conform(const Trajectory &test_suite, const DiscreteProblem &problem,
                          const alg::Conform &alg = alg::ConformWhite{}) const;

    /// The equivalent linear ARX model of the input [u; w; v] (CORA's linearARX): "observer" of the
    /// least order (the observability index) or "cayley_hamilton" of order n; E, F the identity
    /// where the system has none; the offsets c and k must be absent.
    LinearARX linear_arx(const std::string &method = "observer") const;

    /// Reachset conformance checking (CORA's isconform "dyn"): whether every measurement lies in
    /// its reachable output set, up to tol (default: the repository tolerance); t_final infinity
    /// checks every horizon by Corollary 1 of [Liu et al.], which needs the measured states.
    ConformCheck isconform(const Trajectory &test_suite, const DiscreteProblem &problem,
                           Tol tol = std::nullopt) const;

  private:
    Tensor A_;
    std::optional<Tensor> B_, c_, C_, D_, k_, E_, F_;
    double time_step_;
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
