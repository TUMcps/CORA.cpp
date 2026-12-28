// falsify - violations of specifications by linearizing sampled systems
//
// Every system gives a step (the next state and its Jacobians) and an output with its Jacobians.
// Along the run of a linearization point z = (x0, w_0, ..., w_{N-1}) the states and outputs are
// affine in z, which gives one linear program per step and specification (priv_falsify_solve); the
// run of its solution is simulated by the steps alone (priv_falsify_candidate). A linear system
// needs one program per grid, a nonlinear one repeats about the solution while the simulated
// robustness falls. A continuous-time system steps by Runge-Kutta, its Jacobians the exponential of
// those at the state. Raises Error::wrong_value, Error::not_supported or Error::dimension_mismatch
// for wrong input.
//
// Syntax:
//           FalsifyResult r = falsify(linear_dt_sys, problem, specs);
//           FalsifyResult r = falsify(linear_dt_sys, problem, specs, options);
//           FalsifyResult r = falsify(nonlinear_dt_sys, problem, specs, options);
//           FalsifyResult r = falsify(nonlinear_sys, problem, specs, options);
//           FalsifyResult r = falsify(sys, problem, specs);
//
// Inputs:
//           sys - a LinearSysDT, NonlinearSysDT or NonlinearSys
//           problem - the sets, the horizon and the nominal input (see linear_sys/falsify.h)
//           specs - safe and unsafe sets on the output
//           options - algorithm "single_opt", max_time, n_const_inp, time_step (NonlinearSys);
//             optional, default: {}
//
// Outputs:
//           r - whether a violation was found, the least robustness, the intervals and the run
//
// See also: cora/dynamics/linear_sys/falsify.h
//
// References: none (the method is a linear program per step)

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSysDT/falsify.m
// CORA: contDynamics/@nonlinearSys/falsify.m
// CORA: contDynamics/@nonlinearSysDT/falsify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/falsify.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/set.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::specification;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The systems -------------------------------------------------------------------------------------

/// A step from x with the input u: the next state and, if asked, its Jacobians A (n, n), B (n, m).
struct Step {
    std::vector<double> next;
    FalsifyMat A, B;
};

/// The output at x with the input u and, if asked, its Jacobians C (q, n), D (q, m).
struct Output {
    std::vector<double> y;
    FalsifyMat C, D;
};

/// What a system contributes: its sizes, the step length, the step and the output.
struct Sampled {
    int64_t n = 0, m = 0, q = 0;
    double dt = 0;
    bool linear = false;
    std::function<Step(const std::vector<double> &, const std::vector<double> &, bool)> step;
    std::function<Output(const std::vector<double> &, const std::vector<double> &, bool)> output;
};

/// A tensor (rows, cols) as a matrix on the host.
FalsifyMat aux_mat(const Tensor &t, int64_t rows, int64_t cols) {
    FalsifyMat M(rows, cols);
    if (rows * cols > 0) {
        M.a = t.data();
    }
    return M;
}

/// The vector as a tensor like the given one.
Tensor aux_vec(const Tensor &like, const std::vector<double> &v) {
    return Tensor::like(like, v, {int64_t(v.size())});
}

/// M x + b over the rows of M (b empty: 0).
std::vector<double> aux_times(const FalsifyMat &M, const std::vector<double> &x,
                              std::vector<double> b = {}) {
    b.resize(std::size_t(M.rows), 0.0);
    for (int64_t i = 0; i < M.rows; ++i) {
        for (int64_t k = 0; k < M.cols; ++k) {
            b[std::size_t(i)] += M.at(i, k) * x[std::size_t(k)];
        }
    }
    return b;
}

/// The linear discrete-time system: x+ = A x + B u + c, y = C x + D u + k.
Sampled aux_sampled(const LinearSysDT &sys) {
    const int64_t n = sys.dim(), m = sys.input_dim(), q = sys.output_dim();
    const FalsifyMat A = aux_mat(sys.A(), n, n);
    const FalsifyMat B = sys.B() ? aux_mat(*sys.B(), n, m) : FalsifyMat(n, m);
    FalsifyMat C(q, n), D(q, m);
    if (sys.C()) {
        C = aux_mat(*sys.C(), q, n);
    } else {
        for (int64_t i = 0; i < n; ++i) {
            C.at(i, i) = 1.0;
        }
    }
    if (sys.D()) {
        D = aux_mat(*sys.D(), q, m);
    }
    const std::vector<double> c = sys.c() ? sys.c()->data() : std::vector<double>();
    const std::vector<double> k = sys.k() ? sys.k()->data() : std::vector<double>();
    // the step and the output are affine: one linearization serves every point
    Sampled s{n, m, q, sys.time_step(), true, {}, {}};
    s.step = [=](const std::vector<double> &x, const std::vector<double> &u, bool) {
        return Step{aux_times(B, u, aux_times(A, x, c)), A, B};
    };
    s.output = [=](const std::vector<double> &x, const std::vector<double> &u, bool) {
        return Output{aux_times(D, u, aux_times(C, x, k)), C, D};
    };
    return s;
}

/// The input of a nonlinear system as the optional argument it takes.
std::optional<Tensor> aux_input(const Tensor &like, const std::vector<double> &u) {
    return u.empty() ? std::nullopt : std::optional<Tensor>(aux_vec(like, u));
}


// The Nonlinear Systems ---------------------------------------------------------------------------

/// The nonlinear discrete-time system.
Sampled aux_sampled(const NonlinearSysDT &sys, const Tensor &like) {
    // next_state and output are the system's, the Jacobians those of f and g
    const int64_t n = sys.dim(), m = sys.input_dim(), q = sys.output_dim();
    Sampled s{n, m, q, sys.time_step(), false, {}, {}};
    // a step, with the Jacobians of f if asked
    s.step = [&sys, like, n, m](const std::vector<double> &x, const std::vector<double> &u,
                                bool jacobians) {
        const Tensor xt = aux_vec(like, x);
        const std::optional<Tensor> ut = aux_input(like, u);
        Step out{sys.next_state(xt, ut).data(), {}, {}};
        if (jacobians) {
            const Jacobians J = sys.state_equation().jacobian(xt, ut);
            out.A = aux_mat(J.x, n, n);
            out.B = m > 0 ? aux_mat(J.u, n, m) : FalsifyMat(n, 0);
        }
        return out;
    };
    // the output, with the Jacobians of g if asked
    s.output = [&sys, like, n, m, q](const std::vector<double> &x, const std::vector<double> &u,
                                     bool jacobians) {
        const Tensor xt = aux_vec(like, x);
        const std::optional<Tensor> ut = aux_input(like, u);
        Output out{sys.output(xt, ut).data(), {}, {}};
        if (jacobians) {
            const Jacobians J = sys.output_equation().jacobian(xt, ut);
            out.C = aux_mat(J.x, q, n);
            out.D = m > 0 ? aux_mat(J.u, q, m) : FalsifyMat(q, 0);
        }
        return out;
    };
    return s;
}

/// The exponential of [J_x J_u; 0 0] dt: the Jacobians of a step of the linearization.
void aux_discretize(const Jacobians &J, double dt, int64_t n, int64_t m, Step &out) {
    const int64_t d = n + m;
    std::vector<double> M(std::size_t(d * d), 0.0);
    const std::vector<double> A = J.x.data();
    const std::vector<double> B = m > 0 ? J.u.data() : std::vector<double>();
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            M[std::size_t(i * d + j)] = A[std::size_t(i * n + j)] * dt;
        }
        for (int64_t j = 0; j < m; ++j) {
            M[std::size_t(i * d + n + j)] = B[std::size_t(i * m + j)] * dt;
        }
    }
    const std::vector<double> E = Tensor::like(J.x, M, {d, d}).expm().data();
    out.A = FalsifyMat(n, n);
    out.B = FalsifyMat(n, m);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            out.A.at(i, j) = E[std::size_t(i * d + j)];
        }
        for (int64_t j = 0; j < m; ++j) {
            out.B.at(i, j) = E[std::size_t(i * d + n + j)];
        }
    }
}

/// The continuous-time nonlinear system with the step dt, by the classical Runge-Kutta method.
Sampled aux_sampled(const NonlinearSys &sys, double dt, const Tensor &like) {
    // the step is one Runge-Kutta step, the output the state
    const int64_t n = sys.dim(), m = sys.input_dim();
    Sampled s{n, m, n, dt, false, {}, {}};
    s.step = [&sys, like, dt, n, m](const std::vector<double> &x, const std::vector<double> &u,
                                    bool jacobians) {
        const Tensor xt = aux_vec(like, x);
        const std::optional<Tensor> ut = aux_input(like, u);
        const Tensor k1 = sys.dynamics(xt, ut);
        const Tensor k2 = sys.dynamics(xt + k1 * (dt / 2), ut);
        const Tensor k3 = sys.dynamics(xt + k2 * (dt / 2), ut);
        const Tensor k4 = sys.dynamics(xt + k3 * dt, ut);
        Step out{(xt + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6)).data(), {}, {}};
        if (jacobians) {
            aux_discretize(sys.jacobian(xt, ut), dt, n, m, out);
        }
        return out;
    };
    s.output = [n, m](const std::vector<double> &x, const std::vector<double> &, bool) {
        Output out{x, FalsifyMat(n, n), FalsifyMat(n, m)};
        for (int64_t i = 0; i < n; ++i) {
            out.C.at(i, i) = 1.0;
        }
        return out;
    };
    return s;
}


// The grid ----------------------------------------------------------------------------------------

/// The number K of steps of the horizon.
int64_t aux_steps(const FalsifyProblem &p, double dt) {
    const double T = p.t_final - p.t_start;
    const double K = std::round(T / dt);
    if (!(K >= 1) || std::abs(K * dt - T) > numerics::kStepMultiple * T) {
        CORA_FAIL(Error::wrong_value,
                  "the horizon must be a multiple of the step " + std::to_string(dt));
    }
    return int64_t(K);
}

/// The nominal input of step k (m).
std::vector<double> aux_nominal(const FalsifyProblem &p, int64_t m, int64_t k, int64_t K) {
    std::vector<double> u(std::size_t(m), 0.0);
    if (!p.input || m == 0) {
        return u;
    }
    const std::vector<double> v = p.input->data();
    const int64_t pieces = p.input->shape().size() > 1 ? p.input->shape()[0] : 1;
    const int64_t piece = std::min(pieces - 1, (2 * k + 1) * pieces / (2 * K));
    for (int64_t j = 0; j < m; ++j) {
        u[std::size_t(j)] = v[std::size_t(piece * m + j)];
    }
    return u;
}

/// The input of step k from the unknowns: nominal plus the deviation of its interval.
std::vector<double> aux_u(const Sampled &s, const FalsifyProblem &p, const std::vector<double> &z,
                          int64_t N, int64_t k, int64_t K) {
    std::vector<double> u = aux_nominal(p, s.m, k, K);
    const int64_t i = k * N / K;
    for (int64_t j = 0; j < s.m; ++j) {
        u[std::size_t(j)] += z[std::size_t(s.n + i * s.m + j)];
    }
    return u;
}

/// L R + the block `add` in the columns from `first` (none: 0).
FalsifyMat aux_chain(const FalsifyMat &L, const FalsifyMat &R, const FalsifyMat &add,
                     int64_t first) {
    FalsifyMat out(L.rows, R.cols);
    for (int64_t i = 0; i < L.rows; ++i) {
        for (int64_t k = 0; k < L.cols; ++k) {
            for (int64_t j = 0; j < R.cols; ++j) {
                out.at(i, j) += L.at(i, k) * R.at(k, j);
            }
        }
        for (int64_t j = 0; j < add.cols; ++j) {
            out.at(i, first + j) += add.at(i, j);
        }
    }
    return out;
}

/// value + A (c - x_bar) + B (u_nom - u_bar): the constant of an affine map about the run.
std::vector<double> aux_offset(const std::vector<double> &value, const FalsifyMat &A,
                               std::vector<double> c, const std::vector<double> &x_bar,
                               const FalsifyMat &B, std::vector<double> u,
                               const std::vector<double> &u_bar) {
    for (std::size_t i = 0; i < c.size(); ++i) {
        c[i] -= x_bar[i];
    }
    for (std::size_t i = 0; i < u.size(); ++i) {
        u[i] -= u_bar[i];
    }
    return aux_times(B, u, aux_times(A, c, value));
}

/// The outputs at the K + 1 step times, affine in z, about the run of z_bar.
FalsifyGrid aux_grid(const Sampled &s, const FalsifyProblem &p, const std::vector<double> &z_bar,
                     int64_t N, int64_t K) {
    const int64_t vars = s.n + N * s.m;
    // x(k) = P z + c along the run of z_bar, from x(0) = x0: P = [I 0], c = 0
    FalsifyMat P(s.n, vars);
    std::vector<double> c(std::size_t(s.n), 0.0);
    for (int64_t i = 0; i < s.n; ++i) {
        P.at(i, i) = 1.0;
    }
    std::vector<double> x(z_bar.begin(), z_bar.begin() + s.n);
    FalsifyGrid grid{{}, vars};
    for (int64_t k = 0; k <= K; ++k) {
        // the output at the time, the last one with the input of the last step
        const int64_t j = std::min(k, K - 1);
        const std::vector<double> u = aux_u(s, p, z_bar, N, j, K),
                                  u_nom = aux_nominal(p, s.m, j, K);
        const Output o = s.output(x, u, true);
        const int64_t first = s.n + (j * N / K) * s.m;
        grid.outputs.push_back({p.t_start + double(k) * s.dt, aux_chain(o.C, P, o.D, first),
                                aux_offset(o.y, o.C, c, x, o.D, u_nom, u)});
        if (k == K) {
            break;
        }
        // the next state
        const Step step = s.step(x, u, true);
        c = aux_offset(step.next, step.A, c, x, step.B, u_nom, u);
        P = aux_chain(step.A, P, step.B, first);
        x = step.next;
    }
    return grid;
}


// The replay and the programs ---------------------------------------------------------------------

/// The run of the unknowns: the initial state and the input of every step.
FalsifyRun aux_run(const Sampled &s, const FalsifyProblem &p, const Tensor &like,
                   const std::vector<double> &z, int64_t N, int64_t K) {
    std::vector<double> u, tu;
    for (int64_t k = 0; k < K; ++k) {
        const std::vector<double> uk = aux_u(s, p, z, N, k, K);
        u.insert(u.end(), uk.begin(), uk.end());
        tu.push_back(p.t_start + double(k) * s.dt);
    }
    return {aux_vec(like, {z.begin(), z.begin() + s.n}), Tensor::like(like, u, {K, s.m}),
            aux_vec(like, tu)};
}

/// The least robustness of the run at the step times, by the steps and outputs alone.
double aux_replay(const Sampled &s, const FalsifyProblem &p, const std::vector<FalsifySpec> &specs,
                  const FalsifyRun &run, int64_t K) {
    const double eps = numerics::kStepCount * (p.t_final - p.t_start);
    std::vector<double> x = run.x0.data();
    const std::vector<double> u = run.u.data();
    double least = std::numeric_limits<double>::infinity();
    for (int64_t k = 0; k <= K; ++k) {
        const int64_t j = std::min(k, K - 1);
        const std::vector<double> uk(u.begin() + std::ptrdiff_t(j * s.m),
                                     u.begin() + std::ptrdiff_t((j + 1) * s.m));
        least = std::min(least, priv_falsify_robustness(specs, p.t_start + double(k) * s.dt, eps,
                                                        s.output(x, uk, false).y));
        if (k < K) {
            x = s.step(x, uk, false).next;
        }
    }
    return least;
}

/// The unknowns at the centers of the sets, or those of `from` (with M intervals) spread over N.
std::vector<double> aux_point(const Sampled &s, const FalsifyProblem &p, int64_t N,
                              const std::vector<double> &from, int64_t M) {
    std::vector<double> z(std::size_t(s.n + N * s.m), 0.0);
    if (!from.empty()) {
        std::copy(from.begin(), from.begin() + s.n, z.begin());
        for (int64_t i = 0; i < N; ++i) {
            for (int64_t j = 0; j < s.m; ++j) {
                z[std::size_t(s.n + i * s.m + j)] = from[std::size_t(s.n + (i * M / N) * s.m + j)];
            }
        }
        return z;
    }
    const std::vector<double> x = (*p.initial_set)->center().data();
    std::copy(x.begin(), x.end(), z.begin());
    if (s.m > 0 && p.input_set) {
        const std::vector<double> u = (*p.input_set)->center().data();
        for (int64_t i = 0; i < N * s.m; ++i) {
            z[std::size_t(s.n + i)] = u[std::size_t(i % s.m)];
        }
    }
    return z;
}

/// The linearization point carried from one grid to the next.
struct Warm {
    std::vector<double> z;
    int64_t N = 0;
};

/// The candidate of the grid of N intervals: programs about the last solution while the simulated
/// robustness falls (a linear system: one program).
FalsifyCandidate aux_solve_grid(const Sampled &s, const FalsifyProblem &p,
                                const std::vector<FalsifySpec> &specs, const Tensor &like,
                                int64_t N, int64_t K, Warm &warm) {
    const FalsifyModel model{
        s.n, s.m,
        [&](const std::vector<double> &z, int64_t M) { return aux_run(s, p, like, z, M, K); },
        [&](const FalsifyRun &run) { return aux_replay(s, p, specs, run, K); }};
    const double eps = numerics::kStepCount * (p.t_final - p.t_start);
    std::vector<double> z = aux_point(s, p, N, warm.z, warm.N);
    FalsifyCandidate best;
    // each program is linearized about the solution of the one before
    for (int i = 0; i < (s.linear ? 1 : 10); ++i) {
        const FalsifyGrid grid = aux_grid(s, p, z, N, K);
        const FalsifySolution sol = priv_falsify_solve(s.n, s.m, eps, p, grid, specs, N);
        if (!sol.found) {
            break;
        }
        FalsifyCandidate c = priv_falsify_candidate(model, p, sol.z, N);
        z = sol.z;
        const bool better =
            !best.found || c.robustness < best.robustness - numerics::kInternalConsistency;
        if (c.violates || better) {
            best = std::move(c);
            warm = {z, N};
        }
        if (best.violates || !better) {
            break;
        }
    }
    return best;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the problem, the options or the sizes of the sets do not fit the system.
void aux_check_inputs(int64_t n, int64_t m, const FalsifyProblem &p, const FalsifyOptions &o) {
    if (!p.initial_set) {
        CORA_FAIL(Error::wrong_value, std::string("the problem needs an initial set"));
    }
    if (!(p.t_final > p.t_start) || !std::isfinite(p.t_final)) {
        CORA_FAIL(Error::wrong_value, std::string("t_final must be finite and after t_start"));
    }
    if (o.algorithm != "single_opt") {
        CORA_FAIL(Error::not_supported,
                  "the algorithm '" + o.algorithm + "' is not supported; only 'single_opt'");
    }
    if (!(o.max_time >= 0) || (o.n_const_inp && *o.n_const_inp < 1)) {
        CORA_FAIL(Error::wrong_value, std::string("max_time must be >= 0 and n_const_inp >= 1"));
    }
    if ((*p.initial_set)->dim() != n || (p.input_set && m > 0 && (*p.input_set)->dim() != m) ||
        (p.input && m > 0 && p.input->shape().back() != m)) {
        CORA_FAIL(Error::dimension_mismatch, "the initial set must have " + std::to_string(n) +
                                                 " dimensions, the inputs " + std::to_string(m));
    }
}

/// The halfspaces and windows of the specifications on the q outputs.
std::vector<FalsifySpec> aux_specs(const std::vector<Specification> &specs, const FalsifyProblem &p,
                                   int64_t q) {
    std::vector<FalsifySpec> out;
    out.reserve(specs.size());
    for (const Specification &s : specs) {
        out.push_back(priv_falsify_spec(s, p.t_start, p.t_final));
        if (int64_t(out.back().rows.front().a.size()) != q) {
            CORA_FAIL(Error::dimension_mismatch, "a specification must have " + std::to_string(q) +
                                                     " dimensions, the output's");
        }
    }
    return out;
}

/// The falsification of a sampled system.
FalsifyResult aux_falsify(const Sampled &s, const FalsifyProblem &p,
                          const std::vector<Specification> &specs, const FalsifyOptions &o,
                          const Tensor &like) {
    const std::vector<FalsifySpec> sets = aux_specs(specs, p, s.q);
    const int64_t K = aux_steps(p, s.dt);
    Warm warm;
    return priv_falsify_refine(
        [&](int64_t N) { return aux_solve_grid(s, p, sets, like, std::min(N, K), K, warm); }, o, K);
}

/// Raises if a discrete-time system gets a time_step, which is its own.
void aux_check_step(const FalsifyOptions &o) {
    if (o.time_step) {
        CORA_FAIL(Error::not_supported,
                  std::string("time_step is the sampling time of a discrete-time system"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

FalsifyResult falsify(const LinearSysDT &sys, const FalsifyProblem &problem,
                      const std::vector<Specification> &specs, const FalsifyOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(sys.dim(), sys.input_dim(), problem, options);
        aux_check_step(options);
    }
    // 1. the steps of the system, and the grids of input intervals
    return aux_falsify(aux_sampled(sys), problem, specs, options, sys.A());
}

FalsifyResult falsify(const NonlinearSysDT &sys, const FalsifyProblem &problem,
                      const std::vector<Specification> &specs, const FalsifyOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(sys.dim(), sys.input_dim(), problem, options);
        aux_check_step(options);
    }
    // 1. the steps of the system, and the grids of input intervals
    const Tensor like = (*problem.initial_set)->center();
    return aux_falsify(aux_sampled(sys, like), problem, specs, options, like);
}

FalsifyResult falsify(const NonlinearSys &sys, const FalsifyProblem &problem,
                      const std::vector<Specification> &specs, const FalsifyOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(sys.dim(), sys.input_dim(), problem, options);
        if (!options.time_step || !(*options.time_step > 0)) {
            CORA_FAIL(Error::wrong_value,
                      std::string("a continuous-time system needs a positive time_step"));
        }
    }
    // 1. the steps of the system, and the grids of input intervals
    const Tensor like = (*problem.initial_set)->center();
    return aux_falsify(aux_sampled(sys, *options.time_step, like), problem, specs, options, like);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
