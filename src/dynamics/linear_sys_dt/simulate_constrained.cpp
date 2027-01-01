// simulate_constrained - a run that an input from U keeps in the given sets
//
// From x(0) = x0, each step draws a disturbance w(k) from W and chooses the input u(k) = c_U + G_U
// beta in U of least |beta|_1 such that the next state A x(k) + B u(k) + c + E w(k) lies in the
// zonotope targets[k] (a linear program in beta and the factors of the target), so x(k+1) is in
// targets[k]. The sets are typically a backward reachable set, the set of states from which the
// target can be reached for every disturbance. The outputs carry noise from V; the last one an
// input drawn from U. Raises Error::special_error if no input of U reaches a target (the sets do
// not fit the system); Error::dimension_mismatch if x0 or a set does not fit the system;
// Error::wrong_value if the system has no B.
//
// Syntax:
//           Trajectory T = sys.simulate_constrained(x0, targets, U, W, V, rng);
//
// Inputs:
//           sys - a linear discrete-time system with B
//           x0 - the initial state (n)
//           targets - the zonotopes that hold x(1), ..., x(K) (n)
//           U - the input set, a zonotope (m)
//           W - the disturbance set, a zonotope (r), or none
//           V - the noise set, a zonotope (s), or none
//           rng - the source of the disturbances, the noise and the last input
//
// Outputs:
//           T - one run of K steps: u (K+1, m), x and y (1, 1, K+1, .)
//
// See also: simulate, reach

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/simulateConstrained.m
// CORA: contDynamics/@contDynamics/private/priv_simulateConstrainedRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/dynamics/private/priv_simulate_random.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using sets::Zonotope;


// The input of a step -----------------------------------------------------------------------------

/// The factors beta (m_U) of least |beta|_1 with B G_U beta - G_Z z = rhs, |beta|, |z| <= 1:
/// beta = p - q with p, q in [0, 1], the cost sum(p + q). None if there is none.
std::optional<std::vector<double>> aux_factors(const Tensor &BGu, const Tensor &Gz,
                                               const Tensor &rhs) {
    const int64_t n = BGu.shape()[0], mu = BGu.shape()[1], mz = Gz.shape()[1];
    const std::vector<double> bg = BGu.data(), gz = Gz.data();
    LinProg lp;
    lp.n = int(2 * mu + mz);
    lp.f.assign(std::size_t(lp.n), 0.0);
    lp.lb.assign(std::size_t(lp.n), 0.0);
    lp.ub.assign(std::size_t(lp.n), 1.0);
    // the costs and bounds: p, q in [0, 1] at cost 1, z in [-1, 1] at none
    for (int64_t j = 0; j < 2 * mu; ++j) {
        lp.f[std::size_t(j)] = 1.0;
    }
    for (int64_t j = 2 * mu; j < lp.n; ++j) {
        lp.lb[std::size_t(j)] = -1.0;
    }
    // the rows [B G_U, -B G_U, -G_Z] (p, q, z) = rhs
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < mu; ++j) {
            lp.Aeq.push_back(bg[std::size_t(i * mu + j)]);
        }
        for (int64_t j = 0; j < mu; ++j) {
            lp.Aeq.push_back(-bg[std::size_t(i * mu + j)]);
        }
        for (int64_t j = 0; j < mz; ++j) {
            lp.Aeq.push_back(-gz[std::size_t(i * mz + j)]);
        }
    }
    lp.beq = rhs.data();
    const LinProgResult res = linprog(lp, false);
    if (res.status != LinProgResult::Status::optimal) {
        return std::nullopt;
    }
    std::vector<double> beta(static_cast<std::size_t>(mu));
    for (int64_t j = 0; j < mu; ++j) {
        beta[std::size_t(j)] = res.x[std::size_t(j)] - res.x[std::size_t(mu + j)];
    }
    return beta;
}

/// The point of an optional set (none: the zero vector of length dim), mapped by M if given.
Tensor aux_draw(const std::optional<Zonotope> &S, const std::optional<Tensor> &M, int64_t dim,
                const Tensor &like, Rng &rng) {
    if (!S) {
        return like.zeros_like(Shape{dim});
    }
    const Tensor p = S->rand_point(1, rng).reshape(Shape{S->dim()});
    return M ? M->matmul(p.reshape(Shape{S->dim(), 1})).reshape(Shape{dim}) : p;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if a set does not have the dimension dim.
void aux_check_dim(int64_t got, int64_t dim, const std::string &what) {
    if (got != dim) {
        CORA_FAIL(Error::dimension_mismatch, what + " must have dimension " + std::to_string(dim) +
                                                 ", got " + std::to_string(got));
    }
}

/// Raises if the inputs of LinearSysDT::simulate_constrained are wrong.
void aux_check_inputs(const LinearSysDT &sys, const Tensor &x0,
                      const std::vector<Zonotope> &targets, const Zonotope &U,
                      const std::optional<Zonotope> &W, const std::optional<Zonotope> &V) {
    if (!sys.B()) {
        CORA_FAIL(Error::wrong_value, std::string("simulate_constrained needs the input matrix B"));
    }
    const int64_t n = sys.dim();
    aux_check_dim(x0.ndim() == 1 ? x0.shape()[0] : -1, n, "x0");
    for (const Zonotope &Z : targets) {
        aux_check_dim(Z.dim(), n, "every target");
    }
    aux_check_dim(U.dim(), sys.input_dim(), "U");
    if (W) {
        aux_check_dim(W->dim(), sys.E() ? sys.E()->shape()[1] : n, "W");
    }
    if (V) {
        aux_check_dim(V->dim(), sys.F() ? sys.F()->shape()[1] : sys.output_dim(), "V");
    }
}

/// The output C x + D u + k + F v of the state x under the input u, with noise from V.
Tensor aux_output(const LinearSysDT &sys, const Tensor &x, const Tensor &u,
                  const std::optional<Zonotope> &V, Rng &rng) {
    const int64_t n = sys.dim(), p = sys.output_dim(), m = sys.input_dim();
    Tensor y = sys.C() ? sys.C()->matmul(x.reshape(Shape{n, 1})).reshape(Shape{p}) : x;
    if (sys.D()) {
        y = y + sys.D()->matmul(u.reshape(Shape{m, 1})).reshape(Shape{p});
    }
    if (sys.k()) {
        y = y + *sys.k();
    }
    return y + aux_draw(V, sys.F(), p, x, rng);
}

/// The run so far: the states, the inputs, the outputs and the current state.
struct Run {
    std::vector<Tensor> xs, us, ys;
    Tensor x;
};

/// The known part B c_U + c of a step.
Tensor aux_known(const LinearSysDT &sys, const Zonotope &U, const Tensor &x0) {
    const int64_t n = sys.dim(), m = sys.input_dim();
    const Tensor Bc = sys.B()->matmul(U.center().reshape(Shape{m, 1})).reshape(Shape{n});
    return Bc + (sys.c() ? *sys.c() : x0.zeros_like(Shape{n}));
}

/// One step into the target Z: the disturbance, then the input of U of least deviation that
/// reaches Z (BGu = B G_U, known = B c_U + c); raises if no input does.
void aux_step(const LinearSysDT &sys, const Zonotope &Z, const Zonotope &U, const Tensor &BGu,
              const Tensor &known, const std::optional<Zonotope> &W,
              const std::optional<Zonotope> &V, Run &run, Rng &rng) {
    const int64_t n = sys.dim(), m = sys.input_dim();
    const Tensor drift = sys.A().matmul(run.x.reshape(Shape{n, 1})).reshape(Shape{n}) + known +
                         aux_draw(W, sys.E(), n, run.x, rng);
    const std::optional<std::vector<double>> beta =
        aux_factors(BGu, Z.generators().matrix_transpose(), Z.center() - drift);
    if (!beta) {
        CORA_FAIL(Error::special_error, "no input of U moves the state into the target of step " +
                                            std::to_string(run.xs.size()));
    }
    const Tensor b = Tensor::like(run.x, *beta, {int64_t(beta->size())})
                         .reshape(Shape{int64_t(beta->size()), 1});
    const Tensor u = U.center() + U.generators().matrix_transpose().matmul(b).reshape(Shape{m});
    run.ys.push_back(aux_output(sys, run.x, u, V, rng));
    run.us.push_back(u);
    run.x = drift + BGu.matmul(b).reshape(Shape{n});
    run.xs.push_back(run.x);
}


// The random runs ---------------------------------------------------------------------------------

/// Raises if the arguments of simulate_random "constrained" are wrong.
void aux_check_random_inputs(const ReachProblem<> &problem, int64_t num_samples, double frac_vert) {
    if (!problem.initial_set || !problem.input_set) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the problem needs an initial_set and an input_set"));
    }
    if (num_samples < 1 || !(frac_vert >= 0 && frac_vert <= 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("num_samples must be positive and frac_vert in [0, 1]"));
    }
}

/// The runs of simulate_random "constrained".
Trajectory aux_random_runs(const LinearSysDT &sys, const ReachProblem<> &problem,
                           const std::vector<sets::Zonotope> &targets, int64_t num_samples,
                           Rng &rng, double frac_vert) {
    // 1. the start points: extreme ones first
    const auto extreme = static_cast<int64_t>(std::ceil(double(num_samples) * frac_vert));
    const sets::Set R0(*problem.initial_set);
    std::vector<Tensor> x0;
    if (extreme > 0) {
        x0.push_back(priv::priv_set_points(R0, extreme, true, rng));
    }
    if (num_samples > extreme) {
        x0.push_back(priv::priv_set_points(R0, num_samples - extreme, false, rng));
    }
    const Tensor starts = Tensor::concat(x0, 0);
    // 2. one run per start point
    std::vector<Tensor> u, x, y;
    for (int64_t i = 0; i < num_samples; ++i) {
        const Trajectory T = sys.simulate_constrained(starts.slice(0, i, i + 1).squeeze(0), targets,
                                                      *problem.input_set, problem.disturbance_set,
                                                      problem.noise_set, rng);
        u.push_back(*T.u());
        x.push_back(*T.x());
        y.push_back(*T.y());
    }
    // 3. the runs as one trajectory
    return Trajectory(Tensor::concat(u, 0), Tensor::concat(x, 0), Tensor::concat(y, 0), {},
                      sys.time_step());
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory
LinearSysDT::simulate_constrained(const Tensor &x0, const std::vector<sets::Zonotope> &targets,
                                  const sets::Zonotope &U, const std::optional<sets::Zonotope> &W,
                                  const std::optional<sets::Zonotope> &V, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x0, targets, U, W, V);
    }
    // 1. the input generators mapped by B and the known part B c_U + c of a step
    const Tensor BGu = B_->matmul(U.generators().matrix_transpose());
    const Tensor known = aux_known(*this, U, x0);
    // 2. the run so far: the initial state
    Run run{{x0}, {}, {}, x0};
    // 3. each step: the disturbance, the input of least deviation that reaches the target
    for (const sets::Zonotope &Z : targets) {
        aux_step(*this, Z, U, BGu, known, W, V, run, rng);
    }
    // 4. the last output, under an input drawn from U
    run.us.push_back(U.rand_point(1, rng).reshape(Shape{input_dim()}));
    run.ys.push_back(aux_output(*this, run.x, run.us.back(), V, rng));
    // 5. the run as a trajectory
    return Trajectory(Tensor::stack(run.us, 0), Tensor::stack(run.xs, 0), Tensor::stack(run.ys, 0),
                      {}, time_step());
}

Trajectory LinearSysDT::simulate_random(const ReachProblem<> &problem,
                                        const std::vector<sets::Zonotope> &targets,
                                        int64_t num_samples, Rng &rng, double frac_vert) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_random_inputs(problem, num_samples, frac_vert);
    }

    // 1. the start points and one run per point
    return aux_random_runs(*this, problem, targets, num_samples, rng, frac_vert);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
