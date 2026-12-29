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
//           FalsifyResult r = falsify(sys, problem, specs);
//           FalsifyResult r = falsify(nonlinear_dt_sys, problem, specs, options);
//           FalsifyResult r = falsify(nonlinear_sys, problem, specs, options);
//           FalsifyResult r = falsify(sys_nonlinear_sys, problem, specs, options);
//           FalsifyResult r = falsify(HA, problem, specs);
//           FalsifyResult r = falsify(HA, problem, specs, options);
//           FalsifyResult r = falsify(HA, problem, specs, options, start_location);
//           FalsifyResult r = falsify(sys_linear_sys, problem, specs, options);
//
// Inputs:
//           sys - a LinearSysDT, NonlinearSysDT or NonlinearSys
//           problem - the sets, the horizon and the nominal input (see linear_sys/falsify.h)
//           specs - safe and unsafe sets on the output
//           options - algorithm "single_opt", max_time, n_const_inp, time_step (NonlinearSys);
//             optional, default: {}
//           sys_nonlinear_sys - the continuous-time system, stepped by Runge-Kutta
//           HA - the automaton whose runs are searched
//           start_location - the location of the initial set; optional, default: 0
//           sys_linear_sys - a linear system, discretized exactly for the random algorithms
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
// CORA: hybridDynamics/@hybridAutomaton/falsify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/falsify.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/set.h"
#include "cora/specification/specification.h"
#include "dynamics/dynamics/private/priv_falsify_mix_int.h"
#include "dynamics/dynamics/private/priv_linear_terms.h"
#include "dynamics/dynamics/private/priv_refuted_run.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <variant>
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

/// What a system contributes: its sizes, the step length, the step k and the output.
struct Sampled {
    int64_t n = 0, m = 0, q = 0;
    double dt = 0;
    bool linear = false;
    std::function<Step(int64_t, const std::vector<double> &, const std::vector<double> &, bool)>
        step;
    std::function<Output(const std::vector<double> &, const std::vector<double> &, bool)> output;
    /// Whether the run to step k is proved to violate the set; none: not proved.
    std::function<bool(const FalsifyRun &, std::size_t k, const RefutedSet &)> prove = nullptr;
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

/// The affine system x+ = A x + B u + c with the output y = C x + D u + k of a linear system of
/// either class, whose C, D and k it reads.
template <class Sys>
Sampled aux_affine(const Sys &sys, double dt, const FalsifyMat &A, const FalsifyMat &B,
                   const std::vector<double> &c) {
    const int64_t n = sys.dim(), m = sys.input_dim(), q = sys.output_dim();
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
    const std::vector<double> k = sys.k() ? sys.k()->data() : std::vector<double>();
    // the step and the output are affine: one linearization serves every point
    Sampled s{n, m, q, dt, true, {}, {}};
    s.step = [=](int64_t, const std::vector<double> &x, const std::vector<double> &u, bool) {
        return Step{aux_times(B, u, aux_times(A, x, c)), A, B};
    };
    s.output = [=](const std::vector<double> &x, const std::vector<double> &u, bool) {
        return Output{aux_times(D, u, aux_times(C, x, k)), C, D};
    };
    return s;
}

/// The run in discrete time to step k: its first inputs and that of the output.
HeldRun aux_held(const FalsifyRun &run, std::size_t k) {
    const std::vector<double> u = run.u.data();
    const auto pieces = std::size_t(run.u.size(0)), m = std::size_t(run.u.size(1));
    HeldRun held{run.x0, {}};
    for (std::size_t i = 0; i <= k; ++i) {
        const std::size_t j = std::min(i, pieces - 1);
        held.u.emplace_back(u.begin() + std::ptrdiff_t(j * m),
                            u.begin() + std::ptrdiff_t((j + 1) * m));
    }
    return held;
}

/// The linear discrete-time system.
Sampled aux_sampled(const LinearSysDT &sys) {
    const int64_t n = sys.dim(), m = sys.input_dim();
    const FalsifyMat A = aux_mat(sys.A(), n, n);
    const FalsifyMat B = sys.B() ? aux_mat(*sys.B(), n, m) : FalsifyMat(n, m);
    const std::vector<double> c = sys.c() ? sys.c()->data() : std::vector<double>();
    Sampled s = aux_affine(sys, sys.time_step(), A, B, c);
    s.prove = [&sys](const FalsifyRun &run, std::size_t k, const RefutedSet &set) {
        return priv_refuted_run(sys, aux_held(run, k), set);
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
    s.step = [&sys, like, n, m](int64_t, const std::vector<double> &x, const std::vector<double> &u,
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
    // the proof by the boxes of the run
    s.prove = [&sys](const FalsifyRun &run, std::size_t k, const RefutedSet &set) {
        return priv_refuted_run(sys.state_equation().expressions(),
                                sys.output_equation().expressions(), aux_held(run, k), set);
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
    s.step = [&sys, like, dt, n, m](int64_t, const std::vector<double> &x,
                                    const std::vector<double> &u, bool jacobians) {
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
    // the proof by the reach from the initial state, or with finer steps
    s.prove = [&sys, dt](const FalsifyRun &run, std::size_t k, const RefutedSet &set) {
        const std::vector<double> tu = run.tu.data();
        const double end = tu.front() + double(k) * dt;
        const std::vector<cora::tensor::Expr> x =
            priv_affine_rows(std::nullopt, std::nullopt, std::nullopt, sys.dim(), 0);
        const auto shown = [&](int finer) {
            const HeldRun held =
                priv_held_run(sys, run.x0, tu, run.u.data(), tu.front(), end, finer);
            return priv_refuted_run(sys, x, held, set);
        };
        return shown(1) || shown(4);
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
    FalsifyGrid grid{{}, vars, s.dt};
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
        const Step step = s.step(k, x, u, true);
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
    std::vector<double> times, ys;
    for (int64_t k = 0; k <= K; ++k) {
        const int64_t j = std::min(k, K - 1);
        const std::vector<double> uk(u.begin() + std::ptrdiff_t(j * s.m),
                                     u.begin() + std::ptrdiff_t((j + 1) * s.m));
        const std::vector<double> y = s.output(x, uk, false).y;
        times.push_back(p.t_start + double(k) * s.dt);
        ys.insert(ys.end(), y.begin(), y.end());
        least = std::min(least, priv_falsify_robustness(specs, times.back(), eps, y));
        if (k < K) {
            x = s.step(k, x, uk, false).next;
        }
    }
    return std::min(least, priv_falsify_formulas(specs, p.t_start, s.dt, times, ys));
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
FalsifyCandidate aux_solve_grid(const FalsifyPrograms &s, const FalsifyProblem &p,
                                const std::vector<FalsifySpec> &specs, int64_t N, Warm &warm) {
    std::vector<double> z = warm.z;
    int64_t M = warm.N;
    FalsifyCandidate best;
    // each program is linearized about the solution of the one before
    for (int i = 0; i < (s.linear ? 1 : 10); ++i) {
        const FalsifyGrid grid = s.grid(N, z, M);
        const FalsifySolution sol = priv_falsify_solve(s.n, s.m, s.eps, p, grid, specs, N);
        if (!sol.found) {
            break;
        }
        FalsifyCandidate c = s.candidate(sol.z, N);
        z = sol.z;
        M = N;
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

/// single_opt or multi_opt of a system given as programs.
FalsifyResult aux_optimize(const FalsifyPrograms &s, const FalsifyProblem &p,
                           const std::vector<FalsifySpec> &specs, const FalsifyOptions &o) {
    if (o.algorithm == "multi_opt") {
        return priv_falsify_multi(s, p, specs, o);
    }
    Warm warm;
    return priv_falsify_refine(
        [&](int64_t N) { return aux_solve_grid(s, p, specs, std::min(N, s.max_N), warm); }, o,
        s.max_N);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises for a disturbance or a noise, which have no set here.
void aux_check_noise(const std::optional<Tensor> &E, const std::optional<Tensor> &F) {
    if (!priv_zero_term(E) || !priv_zero_term(F)) {
        CORA_FAIL(Error::not_supported,
                  std::string("falsify has no set of a disturbance or a noise; make them inputs, "
                              "with the matrices [B E] and [D F]"));
    }
}

/// Raises if the problem, the options or the sizes of the sets do not fit the system.
void aux_check_inputs(int64_t n, int64_t m, const FalsifyProblem &p, const FalsifyOptions &o,
                      bool hybrid = false) {
    if (!p.initial_set) {
        CORA_FAIL(Error::wrong_value, std::string("the problem needs an initial set"));
    }
    if (!(p.t_final > p.t_start) || !std::isfinite(p.t_final)) {
        CORA_FAIL(Error::wrong_value, std::string("t_final must be finite and after t_start"));
    }
    priv_falsify_check_algorithm(o);
    if (o.dynamics != "lin" && !(hybrid && o.dynamics == "mix_int")) {
        CORA_FAIL(Error::not_supported,
                  "dynamics must be 'lin', for a HybridAutomaton also 'mix_int', not '" +
                      o.dynamics + "'");
    }
    if (!(o.big_m > 0 && std::isfinite(o.big_m))) {
        CORA_FAIL(Error::wrong_value, std::string("big_m must be positive and finite"));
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
                                   int64_t q, double big_m) {
    std::vector<FalsifySpec> out;
    out.reserve(specs.size());
    for (const Specification &s : specs) {
        out.push_back(priv_falsify_spec(s, p.t_start, p.t_final));
        out.back().big_m = big_m;
        priv_falsify_check_dim(out.back(), q);
    }
    return out;
}


// The Random and the Cell Algorithms --------------------------------------------------------------

/// The outputs of the simulated run at the step times, as a trajectory.
Trajectory aux_trace(const Sampled &s, const FalsifyProblem &p, const FalsifyRun &run, int64_t K) {
    // the outputs of the run, step by step
    std::vector<double> x = run.x0.data(), y, t;
    const std::vector<double> u = run.u.data();
    for (int64_t k = 0; k <= K; ++k) {
        const int64_t j = std::min(k, K - 1);
        const std::vector<double> uk(u.begin() + std::ptrdiff_t(j * s.m),
                                     u.begin() + std::ptrdiff_t((j + 1) * s.m));
        const std::vector<double> yk = s.output(x, uk, false).y;
        y.insert(y.end(), yk.begin(), yk.end());
        t.push_back(p.t_start + double(k) * s.dt);
        if (k < K) {
            x = s.step(k, x, uk, false).next;
        }
    }
    return Trajectory(std::nullopt, Tensor::like(run.x0, y, {K + 1, s.q}), std::nullopt, t);
}

/// monte_carlo or koopman of a sampled system of K steps.
FalsifyResult aux_random(const Sampled &s, const FalsifyProblem &p,
                         const std::vector<Specification> &specs, const FalsifyOptions &o,
                         const Tensor &like, int64_t K) {
    // the runs of the unknowns and their traces
    const FalsifyBlackBox box{
        s.n, s.m,
        [&](const std::vector<double> &z, int64_t N) { return aux_run(s, p, like, z, N, K); },
        [&](const FalsifyRun &run) { return aux_trace(s, p, run, K); }};
    // no more input intervals than steps
    FalsifyOptions options = o;
    options.n_const_inp = std::min(o.n_const_inp.value_or(10), K);
    return priv_falsify_random(box, p, specs, options);
}

/// Whether a violation by the run is proved, where the system has a proof.
bool aux_proved(const Sampled &s, const FalsifyProblem &p, const std::vector<FalsifySpec> &specs,
                const FalsifyRun &run, int64_t K) {
    const Trajectory T = aux_trace(s, p, run, K);
    const FalsifySamples samples{T.t(), T.x()->data()};
    return !s.prove ||
           priv_falsify_proved(
               specs, numerics::kStepCount * (p.t_final - p.t_start), samples,
               [&](double, std::size_t k, const RefutedSet &set) { return s.prove(run, k, set); });
}

/// The falsification of a sampled system.
FalsifyResult aux_falsify(const Sampled &s, const FalsifyProblem &p,
                          const std::vector<Specification> &specs, const FalsifyOptions &o,
                          const Tensor &like) {
    // the random algorithms simulate the runs, the others solve programs on the grids
    const int64_t K = aux_steps(p, s.dt);
    if (priv_falsify_is_random(o)) {
        return aux_random(s, p, specs, o, like, K);
    }
    const std::vector<FalsifySpec> sets = aux_specs(specs, p, s.q, o.big_m);
    const FalsifyModel model{
        s.n, s.m,
        [&](const std::vector<double> &z, int64_t N) { return aux_run(s, p, like, z, N, K); },
        [&](const FalsifyRun &run) { return aux_replay(s, p, sets, run, K); },
        [&](const FalsifyRun &run) { return aux_proved(s, p, sets, run, K); }};
    const FalsifyPrograms programs{s.n,
                                   s.m,
                                   s.linear,
                                   K,
                                   numerics::kStepCount * (p.t_final - p.t_start),
                                   [&](int64_t N, const std::vector<double> &from, int64_t M) {
                                       return aux_grid(s, p, aux_point(s, p, N, from, M), N, K);
                                   },
                                   [&](const std::vector<double> &z, int64_t N) {
                                       return priv_falsify_candidate(model, p, z, N);
                                   }};
    return aux_optimize(programs, p, sets, o);
}

/// Raises if the problem does not fit, the locations differ in their inputs or there is no start
/// location.
void aux_check_hybrid(const HybridAutomaton &HA, const FalsifyProblem &p, const FalsifyOptions &o,
                      int64_t start) {
    const int64_t m = HA.locations().front().input_dim();
    aux_check_inputs(HA.dim(), m, p, o, true);
    for (const Location &location : HA.locations()) {
        if (location.input_dim() != m) {
            CORA_FAIL(Error::not_supported,
                      std::string("falsify takes one input set for all locations"));
        }
    }
    if (start < 0 || start >= int64_t(HA.locations().size())) {
        CORA_FAIL(Error::wrong_value, "no location " + std::to_string(start));
    }
}


// The Discrete Systems ----------------------------------------------------------------------------

/// Raises if a discrete-time system gets a time_step, which is its own.
void aux_check_step(const FalsifyOptions &o) {
    if (o.time_step) {
        CORA_FAIL(Error::not_supported,
                  std::string("time_step is the sampling time of a discrete-time system"));
    }
}

/// The linear continuous-time system with the step dt, discretized exactly: x+ = A x + B u + c,
/// y = C x + D u + k.
Sampled aux_sampled(const LinearSys &sys, double dt) {
    const int64_t n = sys.dim(), m = sys.input_dim();
    // the inputs of the flow: u, then 1 for the offset c; an input of D alone moves no state
    std::vector<Tensor> columns;
    if (m > 0) {
        columns.push_back(
            sys.B() ? *sys.B()
                    : Tensor::like(sys.A(), std::vector<double>(std::size_t(n * m), 0.0), {n, m}));
    }
    if (sys.c()) {
        columns.push_back(sys.c()->expand_dims(-1));
    }
    const int64_t wide = m + (sys.c() ? 1 : 0);
    Step d;
    aux_discretize({sys.A(), wide > 0 ? Tensor::concat(columns, 1) : Tensor(), Tensor()}, dt, n,
                   wide, d);
    // the step is affine: its inputs and its offset
    const FalsifyMat A = d.A;
    FalsifyMat B(n, m);
    std::vector<double> c(std::size_t(sys.c() ? n : 0));
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < m; ++j) {
            B.at(i, j) = d.B.at(i, j);
        }
        if (sys.c()) {
            c[std::size_t(i)] = d.B.at(i, m);
        }
    }
    return aux_affine(sys, dt, A, B, c);
}


// The Hybrid Automaton ----------------------------------------------------------------------------

/// The system of one location with the step dt.
Sampled aux_flow(const Location &location, double dt, const Tensor &like) {
    if (const auto *linear = std::get_if<LinearSys>(&location.flow())) {
        aux_check_noise(linear->E(), linear->F());
        if (linear->C() || !priv_zero_term(linear->D()) || !priv_zero_term(linear->k())) {
            CORA_FAIL(Error::not_supported,
                      std::string("falsify reads the states, not an output of a location"));
        }
        return aux_sampled(*linear, dt);
    }
    if (const auto *nonlinear = std::get_if<NonlinearSys>(&location.flow())) {
        return aux_sampled(*nonlinear, dt, like);
    }
    CORA_FAIL(Error::not_supported,
              std::string("falsify takes locations with linear or nonlinear dynamics"));
}

/// The state after the jump from `from` to `to`, with its Jacobians chained to those of the step.
Step aux_jump(const Location &from, int64_t to, Step step, const std::vector<double> &u,
              const Tensor &like, bool jacobians) {
    for (const Transition &transition : from.transitions()) {
        if (transition.target() != to) {
            continue;
        }
        // the state before the jump
        const Tensor x = aux_vec(like, step.next);
        const std::optional<Tensor> ut = aux_input(like, u);
        // the reset and its Jacobians
        Jacobians J;
        Tensor next;
        if (const auto *linear = std::get_if<LinearReset>(&transition.reset())) {
            const bool with = linear->input_dim() > 0;
            next = linear->evaluate(x, with ? ut : std::nullopt);
            J.x = linear->A();
            J.u = with ? *linear->B() : Tensor();
        } else {
            const auto &nonlinear = std::get<NonlinearReset>(transition.reset());
            const bool with = nonlinear.input_dim() > 0;
            next = nonlinear.evaluate(x, with ? ut : std::nullopt);
            J = nonlinear.jacobian(x, with ? ut : std::nullopt);
        }
        step.next = next.data();
        // the Jacobians of reset and step, chained
        if (!jacobians) {
            return step;
        }
        const int64_t n = int64_t(step.next.size()), m = int64_t(u.size());
        const FalsifyMat R = aux_mat(J.x, n, step.A.rows);
        const bool input = J.u.defined() && J.u.numel() > 0;
        const FalsifyMat direct = input ? aux_mat(J.u, n, m) : FalsifyMat(n, m);
        step.B = aux_chain(R, step.B, direct, 0);
        step.A = aux_chain(R, step.A, FalsifyMat(n, 0), 0);
        return step;
    }
    return step;
}

/// The automaton along the locations of a run, one per step time: the flow of the location of each
/// step, and the reset where the location changes.
Sampled aux_hybrid(const HybridAutomaton &HA, const std::vector<int64_t> &locations, double dt,
                   const Tensor &like) {
    // the flow of every visited location, and a step that looks its location up
    const int64_t n = HA.dim(), m = HA.locations().front().input_dim();
    std::vector<std::optional<Sampled>> flows(HA.locations().size());
    for (const int64_t l : locations) {
        if (!flows[std::size_t(l)]) {
            flows[std::size_t(l)] = aux_flow(HA.locations()[std::size_t(l)], dt, like);
        }
    }
    Sampled s{n, m, n, dt, false, {}, {}};
    s.step = [&HA, like, locations, flows](int64_t k, const std::vector<double> &x,
                                           const std::vector<double> &u, bool jacobians) {
        const std::size_t l = std::size_t(locations[std::size_t(k)]);
        Step step = flows[l]->step(k, x, u, jacobians);
        const int64_t to = locations[std::size_t(k + 1)];
        if (to == int64_t(l)) {
            return step;
        }
        return aux_jump(HA.locations()[l], to, std::move(step), u, like, jacobians);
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


// The Runs of the Automaton -----------------------------------------------------------------------

/// A simulated run of the automaton: its trace until the run stops, and the location at every step
/// time (the last one repeated).
struct HybridTrace {
    Trajectory trace;
    std::vector<int64_t> locations;
};

/// The simulation of a run of K steps from the start location.
HybridTrace aux_simulate_run(const HybridAutomaton &HA, const FalsifyProblem &p, int64_t start,
                             const FalsifyRun &run, int64_t K) {
    HybridSimulationProblem problem;
    problem.initial_state = run.x0;
    problem.start_location = start;
    problem.t_start = p.t_start;
    problem.t_final = p.t_final;
    if (run.u.shape()[1] > 0) {
        problem.input = run.u;
    }
    problem.time_step = (p.t_final - p.t_start) / double(K);
    const Trajectory T = HA.simulate(problem);
    // the points until the run stops
    const std::vector<double> x = T.x()->data(), where = T.locations()->data();
    const int64_t n = HA.dim();
    std::vector<double> states, times;
    std::vector<int64_t> locations;
    for (std::size_t k = 0; k < where.size() && where[k] >= 0; ++k) {
        states.insert(states.end(), x.begin() + std::ptrdiff_t(int64_t(k) * n),
                      x.begin() + std::ptrdiff_t(int64_t(k + 1) * n));
        times.push_back(T.t()[k]);
        locations.push_back(int64_t(where[k]));
    }
    const int64_t kept = int64_t(times.size());
    locations.resize(std::size_t(K + 1), locations.empty() ? start : locations.back());
    return {Trajectory(std::nullopt, Tensor::like(run.x0, states, {kept, n}), std::nullopt, times),
            locations};
}

/// The least robustness of a trace of states over the halfspaces.
double aux_trace_robustness(const std::vector<FalsifySpec> &specs, const FalsifyProblem &p,
                            const Trajectory &T, double dt) {
    const std::vector<double> x = T.x()->data();
    const int64_t n = T.x()->shape().back();
    const double eps = numerics::kStepCount * (p.t_final - p.t_start);
    double least = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < T.t().size(); ++k) {
        const std::vector<double> y(x.begin() + std::ptrdiff_t(int64_t(k) * n),
                                    x.begin() + std::ptrdiff_t(int64_t(k + 1) * n));
        least = std::min(least, priv_falsify_robustness(specs, T.t()[k], eps, y));
    }
    return std::min(least, priv_falsify_formulas(specs, p.t_start, dt, T.t(), x));
}

/// The unknowns of the best of 20 random runs, the first linearization of the programs.
Warm aux_first_runs(const Sampled &sizes, const FalsifyProblem &p, const FalsifyModel &model,
                    int64_t N) {
    Rng rng(kSeed);
    Warm best{{}, N};
    double least = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 20; ++i) {
        std::vector<double> z = (*p.initial_set)->rand_point(1, rng).data();
        if (sizes.m > 0 && p.input_set) {
            const std::vector<double> w = (*p.input_set)->rand_point(N, rng).data();
            z.insert(z.end(), w.begin(), w.end());
        }
        z.resize(std::size_t(sizes.n + N * sizes.m), 0.0);
        const double r = model.replay(model.run(z, N));
        if (best.z.empty() || r < least) {
            least = r;
            best.z = std::move(z);
        }
    }
    return best;
}

/// The falsification of a hybrid automaton, its inputs checked.
FalsifyResult aux_falsify_hybrid(const HybridAutomaton &HA, const FalsifyProblem &problem,
                                 const std::vector<Specification> &specs,
                                 const FalsifyOptions &options, int64_t start_location) {
    const int64_t m = HA.locations().front().input_dim();
    // 1. the step of the runs: time_step, by default 0.01, fitted to the horizon
    const double T = problem.t_final - problem.t_start;
    const int64_t K =
        int64_t(std::ceil(T / options.time_step.value_or(0.01) - numerics::kStepCount));
    const Tensor like = (*problem.initial_set)->center();
    const Sampled sizes{HA.dim(), m, HA.dim(), T / double(K), false, {}, {}};
    const auto run = [&](const std::vector<double> &z, int64_t N) {
        return aux_run(sizes, problem, like, z, N, K);
    };
    const auto trace = [&](const FalsifyRun &r) {
        return aux_simulate_run(HA, problem, start_location, r, K).trace;
    };
    // 2. the random algorithms simulate the automaton
    if (priv_falsify_is_random(options)) {
        FalsifyOptions o = options;
        o.n_const_inp = std::min(options.n_const_inp.value_or(10), K);
        return priv_falsify_random({HA.dim(), m, run, trace}, problem, specs, o);
    }
    // 3. the mixed-integer encoding chooses the locations, its runs judged by simulation
    const std::vector<FalsifySpec> sets = aux_specs(specs, problem, HA.dim(), options.big_m);
    if (options.dynamics == "mix_int") {
        return priv_falsify_mix_int(HA, problem, sets, options, start_location, [&](int64_t N) {
            // the simulation's steps, a multiple of the N of the encoding
            const int64_t fine = N * ((K + N - 1) / N);
            return FalsifyModel{
                HA.dim(), m,
                [&, fine](const std::vector<double> &z, int64_t M) {
                    return aux_run(Sampled{HA.dim(), m, HA.dim(), T / double(fine), false, {}, {}},
                                   problem, like, z, M, fine);
                },
                [&, fine](const FalsifyRun &r) {
                    return aux_trace_robustness(
                        sets, problem, aux_simulate_run(HA, problem, start_location, r, fine).trace,
                        T / double(fine));
                }};
        });
    }
    // 4. else the programs linearize along the locations of a run
    const FalsifyModel model{HA.dim(), m, run, [&](const FalsifyRun &r) {
                                 return aux_trace_robustness(sets, problem, trace(r),
                                                             T / double(K));
                             }};
    const int64_t first = std::min<int64_t>(options.n_const_inp.value_or(5), K);
    const Warm start = aux_first_runs(sizes, problem, model, first);
    const FalsifyPrograms programs{
        HA.dim(),
        m,
        false,
        K,
        numerics::kStepCount * T,
        [&](int64_t N, const std::vector<double> &from, int64_t M) {
            // without a solution yet: about the best random run
            const std::vector<double> z = aux_point(
                sizes, problem, N, from.empty() ? start.z : from, from.empty() ? start.N : M);
            const HybridTrace along = aux_simulate_run(HA, problem, start_location, run(z, N), K);
            return aux_grid(aux_hybrid(HA, along.locations, T / double(K), like), problem, z, N, K);
        },
        [&](const std::vector<double> &z, int64_t N) {
            return priv_falsify_candidate(model, problem, z, N);
        }};
    return aux_optimize(programs, problem, sets, options);
}

/// Raises if the sets and the horizon do not fit, or the algorithm needs the equations.
void aux_check_black_box(const FalsifyProblem &p, const FalsifyOptions &o) {
    priv_falsify_check_algorithm(o);
    if (!priv_falsify_is_random(o)) {
        CORA_FAIL(Error::not_supported,
                  "'" + o.algorithm +
                      "' needs the equations of the system; a black box takes "
                      "'monte_carlo' or 'koopman'");
    }
    if (!p.initial_set || !(p.t_final > p.t_start) || !std::isfinite(p.t_final)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the problem needs an initial set and a finite t_final after "
                              "t_start"));
    }
    if (!(o.max_time >= 0) || (o.n_const_inp && *o.n_const_inp < 1) || o.time_step) {
        CORA_FAIL(Error::wrong_value,
                  std::string("max_time must be >= 0, n_const_inp >= 1; time_step is not read"));
    }
}

/// The falsification of a black box: its runs on equal pieces of both input grids.
FalsifyResult aux_black_box(const FalsifySimulation &simulate, const FalsifyProblem &problem,
                            const std::vector<Specification> &specs,
                            const FalsifyOptions &options) {
    // 1. the sizes and the pieces, so that both grids of the input start on one
    const Tensor like = (*problem.initial_set)->center();
    const int64_t n = (*problem.initial_set)->dim();
    const int64_t m = problem.input_set ? (*problem.input_set)->dim()
                      : problem.input   ? problem.input->shape().back()
                                        : 0;
    const int64_t pieces = priv_falsify_nominal_pieces(problem);
    // 2. the run of the unknowns: the input of each piece and its start
    const auto run = [&](const std::vector<double> &z, int64_t N) {
        const int64_t P = std::lcm(N, pieces);
        const std::vector<double> nominal =
            problem.input ? problem.input->data() : std::vector<double>();
        std::vector<double> u, tu;
        for (int64_t k = 0; k < P; ++k) {
            for (int64_t j = 0; j < m; ++j) {
                const double base =
                    nominal.empty() ? 0.0 : nominal[std::size_t((k * pieces / P) * m + j)];
                u.push_back(base + z[std::size_t(n + (k * N / P) * m + j)]);
            }
            tu.push_back(problem.t_start +
                         (problem.t_final - problem.t_start) * double(k) / double(P));
        }
        return FalsifyRun{Tensor::like(like, {z.begin(), z.begin() + n}, {n}),
                          Tensor::like(like, u, {P, m}), Tensor::like(like, tu, {P})};
    };
    // 3. the random runs or the surrogates
    const FalsifyBlackBox box{n, m, run, [&](const FalsifyRun &r) { return simulate(r.x0, r.u); }};
    return priv_falsify_random(box, problem, specs, options);
}

} // namespace


// ===========================================  MAIN  =========================================== //

FalsifyResult priv_falsify_linear_random(const LinearSys &sys, const FalsifyProblem &problem,
                                         const std::vector<Specification> &specs,
                                         const FalsifyOptions &options) {
    // check inputs
    InputChecks checks;

    // 1. a grid of at least 100 steps that every input interval of both grids starts on
    const int64_t pieces =
        std::lcm(options.n_const_inp.value_or(10), priv_falsify_nominal_pieces(problem));
    const int64_t K = pieces * ((99 + pieces) / pieces);
    // 2. the random algorithm on the sampled system
    const Sampled s = aux_sampled(sys, (problem.t_final - problem.t_start) / double(K));
    return aux_random(s, problem, specs, options, sys.A(), K);
}

FalsifyResult falsify(const LinearSysDT &sys, const FalsifyProblem &problem,
                      const std::vector<Specification> &specs, const FalsifyOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(sys.dim(), sys.input_dim(), problem, options);
        aux_check_step(options);
        aux_check_noise(sys.E(), sys.F());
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

FalsifyResult falsify(const HybridAutomaton &HA, const FalsifyProblem &problem,
                      const std::vector<Specification> &specs, const FalsifyOptions &options,
                      int64_t start_location) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_hybrid(HA, problem, options, start_location);
    }

    // 1. random runs, or programs along the locations of a run
    return aux_falsify_hybrid(HA, problem, specs, options, start_location);
}

FalsifyResult falsify(const FalsifySimulation &simulate, const FalsifyProblem &problem,
                      const std::vector<Specification> &specs, const FalsifyOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_black_box(problem, options);
    }

    // 1. random runs or surrogates of the simulation
    return aux_black_box(simulate, problem, specs, options);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
