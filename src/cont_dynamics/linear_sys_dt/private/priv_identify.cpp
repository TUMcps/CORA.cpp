// priv_identify - the algorithms of identify: dynamic mode decomposition and the simulation fit
//
// priv_dmd_candidates is the dynamic mode decomposition [1]: with the regressors X1 = [x; 1; u] =
// V S W^T, the candidate of rank r is X2 W_r S_r^-1 V_r^T; all ranks at once, as a running sum of
// rank-one terms. priv_simulation_error simulates every candidate from the first state of every
// trajectory, and sums over the trajectories the mean over the time points of the squared error.
// priv_simulation_fit minimizes the sum of squared errors of the simulated states by
// Levenberg-Marquardt: the Jacobian comes from the sensitivity recursion S(k+1) = dM z(k) + A_d
// S(k) of x(k+1) = M z(k), and the parameters map to M by `discretize` (the identity in discrete
// time, an exponential in continuous time). Every step is a batched tensor operation, so it runs
// on the device of the data. The ranks end at the numerical rank of X1: a singular value below it
// is rounding, and dividing by it gives a candidate of noise that may simulate best by chance,
// differently on every backend.
//
// Syntax:
//           Tensor C = priv_dmd_candidates(x, next, u);
//           Tensor e = priv_simulation_error(C, trajectories);
//           Tensor M = priv_simulation_fit(M0, trajectories, iterations, discretize);
//
// Inputs:
//           x - the states of the data points, one per row (N, n)
//           next - the states that follow, one per row (N, n)
//           u - the inputs of the data points, one per row (N, m); undefined for none
//           C - candidates (R, n, q)
//           trajectories - the measured trajectories, of one realization
//           M0 - the start of the fit [A c B] (n, q)
//           iterations - the iterations at most
//           discretize - maps the parameters to the discrete-time matrix
//
// Outputs:
//           C - the candidates of every rank (R, n, n + 1 + m)
//           e - the error of every candidate (R)
//           M - the fit [A c B] (n, q)
//
// See also: identify
//
// References:
//    [1] J. L. Proctor, S. L. Brunton, J. N. Kutz. "Dynamic mode decomposition with control", SIAM
//        Journal on Applied Dynamical Systems 15(1), 2016, pp. 142-161.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSysDT/private/priv_identifyDMD.m
// CORA: contDynamics/@linearSysDT/private/priv_identifyOpt.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The regressors z = [x, 1, u] as rows (..., q) of states x (..., n) and inputs u (..., m).
Tensor aux_regressors(const Tensor &x, const std::optional<Tensor> &u) {
    std::vector<int64_t> shape = x.shape();
    shape.back() = 1;
    std::vector<Tensor> parts{x, x.ones_like(Shape(shape))};
    if (u) {
        parts.push_back(*u);
    }
    return Tensor::concat(parts, -1);
}

/// The inputs of the trajectories at time point k (M, m), or none.
std::optional<Tensor> aux_input(const Trajectory &T, int64_t k) {
    if (!T.u() || T.u()->shape()[2] == 0) {
        return std::nullopt;
    }
    const int64_t last = std::min(k, T.u()->shape()[1] - 1);
    return T.u()->slice(1, last, last + 1).squeeze(1);
}

/// The measured states (M, K, n) of trajectories of one realization.
Tensor aux_states(const Trajectory &T) {
    const Tensor &x = *T.x();
    return x.reshape(Shape{T.num_trajectories(), T.num_steps(), x.shape()[3]});
}

/// The numerical rank: the singular values above max(q, N) eps max(s), the bound of pinv.
int64_t aux_numerical_rank(const Tensor &z, const Tensor &S) {
    const std::vector<double> s = S.data();
    const double bound =
        s.empty() ? 0.0
                  : s[0] * machine_eps(z.dtype()) * double(std::max(z.shape()[0], z.shape()[1]));
    int64_t rank = 0;
    for (const double v : s) {
        rank += v > bound ? 1 : 0;
    }
    return rank;
}


// The simulation ----------------------------------------------------------------------------------

/// One step of the simulation of all candidates and trajectories at once: x moves to the next
/// state, and the squared error against the measured state k joins the error.
void aux_simulate_step(Tensor &x, Tensor &error, const Tensor &A, const Tensor &rest,
                       const Tensor &X, const Trajectory &trajectories, int64_t k) {
    const int64_t R = x.shape()[0], Mt = x.shape()[1], n = x.shape()[2];
    // the input of the step, the same for every candidate
    std::optional<Tensor> u = aux_input(trajectories, k - 1);
    if (u) {
        u = u->expand_dims(0).broadcast_to(Shape{R, Mt, u->shape()[1]});
    }
    const Tensor z = aux_regressors(x, u);
    x = x.matmul(A.matrix_transpose()) +
        z.slice(2, n, z.shape()[2]).matmul(rest.matrix_transpose());
    const Tensor d = x - X.slice(1, k, k + 1).squeeze(1).expand_dims(0);
    error = error + d.square().sum(2).sum(1);
}

/// The residuals of all simulated states by the parameters, and their Jacobian if asked for.
Tensor aux_residuals(const Tensor &theta, Tensor *jacobian, const Tensor &X,
                     const Trajectory &trajectories,
                     const std::function<Discretized(const Tensor &)> &discretize, int64_t n,
                     int64_t P, int64_t q) {
    const int64_t Mt = X.shape()[0], K = X.shape()[1];
    const Discretized d = discretize(theta);
    const Tensor A = d.M.slice(1, 0, n);
    Tensor x = X.slice(1, 0, 1).squeeze(1), S = X.zeros_like(Shape{Mt, n, P});
    std::vector<Tensor> residuals, rows;
    for (int64_t k = 1; k < K; ++k) {
        const Tensor z = aux_regressors(x, aux_input(trajectories, k - 1)); // (Mt, q)
        // S(k+1) = dM z(k) + A S(k), the old state entering through z
        const Tensor dz = d.derivative.reshape(Shape{P * n, q}).matmul(z.matrix_transpose());
        S = dz.reshape(Shape{P, n, Mt}).permute_dims({2, 1, 0}) + A.matmul(S);
        x = z.matmul(d.M.matrix_transpose());
        const Tensor r = x - X.slice(1, k, k + 1).squeeze(1);
        // unmeasured states (NaN) leave the sum
        const Tensor nan = r.detach().isnan();
        residuals.push_back(Tensor::where(nan, r.zeros_like(), r).reshape(Shape{Mt * n}));
        if (jacobian) {
            rows.push_back(
                Tensor::where(nan.expand_dims(2), S.zeros_like(), S).reshape(Shape{Mt * n, P}));
        }
    }
    if (jacobian) {
        *jacobian = Tensor::concat(rows, 0);
    }
    return Tensor::concat(residuals, 0);
}

/// The state of the Levenberg-Marquardt iteration: the parameters, their residuals and Jacobian,
/// the cost and the damping.
struct LmState {
    Tensor theta, r, J;
    double cost;
    double damping;
};

/// The step of the damped normal equations (J^T J + damping diag(J^T J)) step = -J^T r.
Tensor aux_damped_step(const LmState &lm, int64_t P) {
    const Tensor JtJ = lm.J.matrix_transpose().matmul(lm.J);
    const Tensor g = lm.J.matrix_transpose().matmul(lm.r.reshape(Shape{lm.r.shape()[0], 1}));
    const Tensor diag =
        JtJ.diagonal().add(JtJ.diagonal().full_like(JtJ.diagonal().shape(), numerics::kTiny));
    return (JtJ + diag.multiply(diag.eye_like(P)) * lm.damping).solve(g.negative());
}

/// One iteration: the step is kept if it lowers the cost, else the damping grows; false when the
/// iteration has converged (the gain is small, or the damping is out of range).
bool aux_lm_iterate(LmState &lm, const std::function<Tensor(const Tensor &, Tensor *)> &evaluate,
                    const Shape &shape, int64_t P) {
    const Tensor step = aux_damped_step(lm, P);
    const Tensor trial = lm.theta + step.reshape(shape);
    Tensor J_trial;
    // the step is kept if it lowers the cost, else the damping grows
    const Tensor r_trial = evaluate(trial, &J_trial);
    const double trial_cost = r_trial.square().sum().item();
    if (std::isfinite(trial_cost) && trial_cost < lm.cost) {
        const double gain = (lm.cost - trial_cost) / std::max(lm.cost, numerics::kTiny);
        lm.theta = trial;
        lm.r = r_trial;
        lm.J = J_trial;
        lm.cost = trial_cost;
        lm.damping = std::max(lm.damping / 10, numerics::kTiny);
        return !(gain < numerics::kLevenbergStop);
    }
    lm.damping *= 10;
    return !(lm.damping > 1 / numerics::kLevenbergStop);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Dynamic Mode Decomposition ----------------------------------------------------------------------

Tensor priv_dmd_candidates(const Tensor &x, const Tensor &next, const Tensor &u) {
    // 1. the inputs, if there are any
    const std::optional<Tensor> inputs = u.defined() ? std::optional<Tensor>(u) : std::nullopt;
    // 2. the candidates of the regressors z = [x, 1, u]
    return priv_dmd_candidates_of(aux_regressors(x, inputs), next);
}

Tensor priv_dmd_candidates_of(const Tensor &z, const Tensor &next) {
    // 1. X1 = V S W^T, V (q, r), W (N, r)
    const auto [V, S, W] = z.matrix_transpose().svd();
    // 2. the numerical rank: the singular values above max(q, N) eps max(s)
    const int64_t rank = aux_numerical_rank(z, S);
    // 3. data points that are all zero have no candidate
    if (rank == 0) {
        CORA_FAIL(Error::wrong_value, "identify: the data points are all zero");
    }
    // 4. the factors of the rank
    const Tensor Vr = V.slice(1, 0, rank), Wr = W.slice(1, 0, rank);
    // 5. the singular values of the rank
    const Tensor Sr = S.reshape(Shape{S.numel()}).slice(0, 0, rank);
    // 6. the rank-one terms (X2 w_i / s_i) v_i^T, (r, n, q), summed up to every rank
    const Tensor T = next.matrix_transpose().matmul(Wr).divide(Sr); // (n, r)
    // 7. the terms as matrices
    const Tensor terms = T.matrix_transpose().expand_dims(2).matmul(
        Vr.matrix_transpose().expand_dims(1)); // (r, n, q)
    // 8. the candidate of every rank
    return terms.cumsum(0);
}

Tensor priv_simulation_error(const Tensor &M, const Trajectory &trajectories) {
    // 1. the measured states (Mt, K, n), and their dimensions
    const Tensor X = aux_states(trajectories);
    const int64_t n = X.shape()[2], K = trajectories.num_steps();
    // 2. the state matrices of the candidates, and the rest of their rows
    const Tensor A = M.slice(2, 0, n), rest = M.slice(2, n, M.shape()[2]);
    // 3. all candidates and trajectories at once: x (R, Mt, n)
    const int64_t R = M.shape()[0], Mt = X.shape()[0];
    Tensor x = X.slice(1, 0, 1).squeeze(1).expand_dims(0).broadcast_to(Shape{R, Mt, n});
    // 4. the squared errors summed over the trajectories, per candidate
    Tensor error = M.zeros_like(Shape{R});
    // 5. every step: the simulated states against the measured ones
    for (int64_t k = 1; k < K; ++k) {
        aux_simulate_step(x, error, A, rest, X, trajectories, k);
    }
    // 6. the mean over the time points, the first of which has no error
    return error / double(K);
}


// The Simulation Fit ------------------------------------------------------------------------------

Tensor priv_simulation_fit(const Tensor &M0, const Trajectory &trajectories, int max_iterations,
                           const std::function<Discretized(const Tensor &)> &discretize) {
    // 1. the measured states (Mt, K, n), and the dimensions of the fit
    const Tensor X = aux_states(trajectories);
    const int64_t n = X.shape()[2], q = M0.shape()[1];
    // 2. the number of parameters
    const int64_t P = n * q;
    // 3. the residuals of all simulated states and their Jacobian by the parameters
    const auto evaluate = [&](const Tensor &theta, Tensor *jacobian) {
        return aux_residuals(theta, jacobian, X, trajectories, discretize, n, P, q);
    };
    // 4. the parameters that minimize the sum of squared residuals
    return priv_levenberg_marquardt(M0, max_iterations, evaluate);
}

Tensor priv_levenberg_marquardt(const Tensor &theta0, int max_iterations,
                                const std::function<Tensor(const Tensor &, Tensor *)> &evaluate) {
    // 1. the shape and the number of the parameters
    const Shape shape = theta0.shape();
    const int64_t P = theta0.numel();
    // 2. the start: the residuals and the Jacobian, the cost, the damping
    LmState lm{theta0, Tensor(), Tensor(), 0.0, numerics::kLevenbergStart};
    lm.r = evaluate(lm.theta, &lm.J);
    lm.cost = lm.r.square().sum().item();
    // 3. iterations until the gain is small or the damping is out of range
    for (int it = 0; it < max_iterations; ++it) {
        if (!aux_lm_iterate(lm, evaluate, shape, P)) {
            break;
        }
    }
    // 4. the parameters
    return lm.theta;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
