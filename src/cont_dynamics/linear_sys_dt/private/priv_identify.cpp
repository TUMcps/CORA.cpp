// priv_identify - the algorithms of identify: dynamic mode decomposition and the simulation fit
//
// priv_dmd_candidates is CORA's aux_dynamicModeDecomposition [1]: with the regressors X1 = [x; 1;
// u] = V S W^T, the candidate of rank r is X2 W_r S_r^-1 V_r^T; all ranks at once, as a running sum
// of rank-one terms. priv_simulation_error is CORA's computeError for every candidate at once: each
// is simulated from the first state of every trajectory, and the mean over the time points of the
// squared error is summed over the trajectories. priv_simulation_fit minimizes the sum of squared
// errors of the simulated states (CORA's identify "opt") by Levenberg-Marquardt: the Jacobian
// comes from the sensitivity recursion S(k+1) = dM z(k) + A_d S(k) of x(k+1) = M z(k), and the
// parameters map to M by `discretize` (the identity in discrete time, an exponential in continuous
// time). Every step is a batched tensor operation, so it runs on the device of the data.
// The ranks end at the numerical rank of X1 (CORA: every singular value above zero): a singular
// value below it is rounding, and dividing by it gives a candidate of noise that may simulate best
// by chance, differently on every backend.
//
// Syntax:
//           Tensor C = priv_dmd_candidates(x, next, u);
//           Tensor e = priv_simulation_error(C, trajectories);
//           Tensor M = priv_simulation_fit(M0, trajectories, iterations, discretize);
//
// Inputs:
//           x, next, u - the data points as rows, C - candidates (R, n, q), trajectories - uniform
//
// Outputs:
//           candidates (R, n, n + 1 + m), errors (R), the fit [A c B] (n, q)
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

} // namespace


// ===========================================  MAIN  =========================================== //

// Dynamic Mode Decomposition ----------------------------------------------------------------------

Tensor priv_dmd_candidates(const Tensor &x, const Tensor &next, const Tensor &u) {
    const std::optional<Tensor> inputs = u.defined() ? std::optional<Tensor>(u) : std::nullopt;
    return priv_dmd_candidates_of(aux_regressors(x, inputs), next);
}

Tensor priv_dmd_candidates_of(const Tensor &z, const Tensor &next) {
    const Tensor X1 = z.matrix_transpose(); // (q, N)
    const auto [V, S, W] = X1.svd();        // V (q, r), W (N, r)
    // the numerical rank: the singular values above max(q, N) eps max(s), the bound of pinv
    const std::vector<double> s = S.data();
    const double bound =
        s.empty() ? 0.0
                  : s[0] * machine_eps(X1.dtype()) * double(std::max(X1.shape()[0], X1.shape()[1]));
    int64_t rank = 0;
    for (const double v : s) {
        rank += v > bound ? 1 : 0;
    }
    if (rank == 0) {
        CORA_FAIL(Error::wrong_value, "identify: the data points are all zero");
    }
    const Tensor Vr = V.slice(1, 0, rank), Wr = W.slice(1, 0, rank);
    const Tensor Sr = S.reshape(Shape{int64_t(s.size())}).slice(0, 0, rank);
    // the rank-one terms (X2 w_i / s_i) v_i^T, (r, n, q), summed up to every rank
    const Tensor T = next.matrix_transpose().matmul(Wr).divide(Sr); // (n, r)
    const Tensor terms = T.matrix_transpose().expand_dims(2).matmul(
        Vr.matrix_transpose().expand_dims(1)); // (r, n, q)
    return terms.cumsum(0);
}

Tensor priv_simulation_error(const Tensor &M, const Trajectory &trajectories) {
    const Tensor X = aux_states(trajectories); // (Mt, K, n)
    const int64_t n = X.shape()[2], K = trajectories.num_steps();
    const Tensor A = M.slice(2, 0, n), rest = M.slice(2, n, M.shape()[2]);
    // all candidates and trajectories at once: x (R, Mt, n)
    const int64_t R = M.shape()[0], Mt = X.shape()[0];
    Tensor x = X.slice(1, 0, 1).squeeze(1).expand_dims(0).broadcast_to(Shape{R, Mt, n});
    Tensor error = M.zeros_like(Shape{R});
    for (int64_t k = 1; k < K; ++k) {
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
    // the mean over the time points, the first of which has no error
    return error / double(K);
}


// The Simulation Fit ------------------------------------------------------------------------------

Tensor priv_simulation_fit(const Tensor &M0, const Trajectory &trajectories, int max_iterations,
                           const std::function<Discretized(const Tensor &)> &discretize) {
    const Tensor X = aux_states(trajectories); // (Mt, K, n)
    const int64_t Mt = X.shape()[0], K = X.shape()[1], n = X.shape()[2], q = M0.shape()[1];
    const int64_t P = n * q;
    // the residuals of all simulated states and their Jacobian by the parameters
    const auto evaluate = [&](const Tensor &theta, Tensor *jacobian) {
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
    };
    return priv_levenberg_marquardt(M0, max_iterations, evaluate);
}

Tensor priv_levenberg_marquardt(const Tensor &theta0, int max_iterations,
                                const std::function<Tensor(const Tensor &, Tensor *)> &evaluate) {
    const Shape shape = theta0.shape();
    const int64_t P = theta0.numel();
    Tensor theta = theta0, J;
    Tensor r = evaluate(theta, &J);
    double cost = r.square().sum().item();
    double damping = numerics::kLevenbergStart;
    for (int it = 0; it < max_iterations; ++it) {
        // the damped normal equations (J^T J + damping diag(J^T J)) step = -J^T r
        const Tensor JtJ = J.matrix_transpose().matmul(J);
        const Tensor g = J.matrix_transpose().matmul(r.reshape(Shape{r.shape()[0], 1}));
        const Tensor diag =
            JtJ.diagonal().add(JtJ.diagonal().full_like(JtJ.diagonal().shape(), numerics::kTiny));
        const Tensor step = (JtJ + diag.multiply(diag.eye_like(P)) * damping).solve(g.negative());
        const Tensor trial = theta + step.reshape(shape);
        Tensor J_trial;
        // the step is kept if it lowers the cost, else the damping grows
        const Tensor r_trial = evaluate(trial, &J_trial);
        const double trial_cost = r_trial.square().sum().item();
        if (std::isfinite(trial_cost) && trial_cost < cost) {
            const double gain = (cost - trial_cost) / std::max(cost, numerics::kTiny);
            theta = trial;
            r = r_trial;
            J = J_trial;
            cost = trial_cost;
            damping = std::max(damping / 10, numerics::kTiny);
            if (gain < numerics::kLevenbergStop) {
                break;
            }
        } else {
            damping *= 10;
            if (damping > 1 / numerics::kLevenbergStop) {
                break;
            }
        }
    }
    return theta;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
