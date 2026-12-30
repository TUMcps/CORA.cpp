// priv_falsify_grid - the outputs of a linear system at a time grid as affine maps of the unknowns
//
// The state at the end of each piece of a piecewise constant input is x+ = Ad x + Bd (u_nom + w)
// from the exponential of [A B; 0 0] dt; the pieces are split where the nominal input changes, and
// the deviation w of the input interval that holds the piece is the variable. The state is kept as
// x = P z + c in the unknowns z = (x0, w_0, ..., w_{N-1}), the output is C x.
//
// The replay simulates a run (the initial state and the input pieces) on its own, without the
// affine maps and the program that found it, and evaluates the specifications on its output.
//
// Syntax:
//           FalsifyGrid grid = priv_falsify_grid(sys, problem, N, extra_times);
//           double robustness = priv_falsify_replay(sys, problem, run, specs, grid);
//
// Inputs:
//           sys - the system
//           problem - the horizon [t_start, t_final] and the nominal input
//           N - the number of equal input intervals
//           extra_times - the times added to the grid of the N + 1 points
//           run - the initial state and the input of each piece
//           specs - the windows and halfspaces of the specifications
//
// Outputs:
//           grid - the output of every time of the grid as y = P z + c
//           robustness - the least robustness of the run at the times of the grid in the windows
//
// See also: priv_falsify_solve

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/falsify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The times ---------------------------------------------------------------------------------------

/// The sorted times with the ones closer than tol dropped.
std::vector<double> aux_sorted(std::vector<double> t, double tol) {
    std::sort(t.begin(), t.end());
    std::vector<double> out;
    for (const double v : t) {
        if (out.empty() || v - out.back() > tol) {
            out.push_back(v);
        }
    }
    return out;
}

/// The grid times: the N + 1 equal points of the horizon and the extra ones, sorted.
std::vector<double> aux_times(const LinearSys &sys, const FalsifyProblem &p, int64_t N,
                              const std::vector<double> &extra) {
    const double T = p.t_final - p.t_start;
    std::vector<double> t;
    for (int64_t i = 0; i <= N; ++i) {
        t.push_back(p.t_start + T * double(i) / double(N));
    }
    t.insert(t.end(), extra.begin(), extra.end());
    return aux_sorted(std::move(t), priv_time_tol(sys, p));
}

/// The number of equal pieces of the nominal input.
int64_t aux_pieces(const FalsifyProblem &p) {
    return p.input && p.input->shape().size() > 1 ? p.input->shape()[0] : 1;
}

/// The cuts of the interval [a, b]: its ends and the switching times of the nominal input in it.
std::vector<double> aux_cuts(const LinearSys &sys, const FalsifyProblem &p, double a, double b) {
    const double T = p.t_final - p.t_start, eps = priv_time_tol(sys, p);
    const int64_t K = aux_pieces(p);
    std::vector<double> cuts{a, b};
    for (int64_t k = 1; k < K; ++k) {
        const double s = p.t_start + T * double(k) / double(K);
        if (s > a + eps && s < b - eps) {
            cuts.push_back(s);
        }
    }
    return aux_sorted(std::move(cuts), 0.0);
}


// The pieces --------------------------------------------------------------------------------------

/// The matrices of the piece of length dt.
CORA_FROM_NUMBERS FalsifyDiscrete aux_discretize(const LinearSys &sys, double dt) {
    const int64_t n = sys.dim(), m = sys.input_dim();
    // 1. the augmented matrix [A B; 0 0] dt
    const std::vector<double> A = sys.A().data();
    std::vector<double> B;
    if (m > 0) {
        // an input that enters by D alone does not move the state
        B = sys.B() ? sys.B()->data() : std::vector<double>(size_t(n * m), 0.0);
    }
    const std::vector<double> c = sys.c() ? sys.c()->data() : std::vector<double>();
    const int64_t d = n + m + (c.empty() ? 0 : 1);
    std::vector<double> M(size_t(d * d), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            M[size_t(i * d + j)] = A[size_t(i * n + j)] * dt;
        }
        for (int64_t j = 0; j < m; ++j) {
            M[size_t(i * d + n + j)] = B[size_t(i * m + j)] * dt;
        }
        if (!c.empty()) {
            M[size_t(i * d + n + m)] = c[size_t(i)] * dt;
        }
    }
    // 2. its exponential
    const std::vector<double> E = Tensor::from_data(M, Shape{d, d}).expm().data();
    // 3. the blocks
    FalsifyDiscrete out{FalsifyMat(n, n), FalsifyMat(n, m), {}};
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            out.Ad.at(i, j) = E[size_t(i * d + j)];
        }
        for (int64_t j = 0; j < m; ++j) {
            out.Bd.at(i, j) = E[size_t(i * d + n + j)];
        }
        if (!c.empty()) {
            out.cd.push_back(E[size_t(i * d + n + m)]);
        }
    }
    return out;
}

/// The nominal input of the piece with the midpoint `mid` (m), the K rows spread over the horizon.
std::vector<double> aux_nominal(const FalsifyProblem &p, int64_t m, double mid) {
    std::vector<double> u(size_t(m), 0.0);
    if (!p.input || m == 0) {
        return u;
    }
    const std::vector<double> v = p.input->data();
    const int64_t K = aux_pieces(p);
    const double T = p.t_final - p.t_start;
    const int64_t k =
        std::clamp<int64_t>(int64_t(std::floor((mid - p.t_start) / T * double(K))), 0, K - 1);
    for (int64_t j = 0; j < m; ++j) {
        u[size_t(j)] = v[size_t(k * m + j)];
    }
    return u;
}

/// The affine state: x = P z + c over the unknowns.
struct State {
    FalsifyMat P;
    std::vector<double> c;
};

/// The state after one piece with the nominal input u_nom and the deviation of interval s.
void aux_advance(State &x, const FalsifyDiscrete &D, const std::vector<double> &u_nom, int64_t n,
                 int64_t m, int64_t s) {
    const int64_t vars = x.P.cols;
    FalsifyMat P(n, vars);
    std::vector<double> c(size_t(n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t k = 0; k < n; ++k) {
            const double a = D.Ad.at(i, k);
            for (int64_t j = 0; j < vars; ++j) {
                P.at(i, j) += a * x.P.at(k, j);
            }
            c[size_t(i)] += a * x.c[size_t(k)];
        }
        for (int64_t k = 0; k < m; ++k) {
            P.at(i, n + s * m + k) += D.Bd.at(i, k);
            c[size_t(i)] += D.Bd.at(i, k) * u_nom[size_t(k)];
        }
        c[size_t(i)] += D.cd.empty() ? 0.0 : D.cd[size_t(i)];
    }
    x.P = std::move(P);
    x.c = std::move(c);
}

/// The output y = C x of the state.
FalsifyOutput aux_output(const LinearSys &sys, const State &x, double t, int64_t n) {
    FalsifyOutput out;
    out.t = t;
    if (!sys.C()) {
        out.P = x.P;
        out.c = x.c;
        return out;
    }
    const std::vector<double> C = sys.C()->data();
    const int64_t q = sys.C()->shape()[0];
    out.P = FalsifyMat(q, x.P.cols);
    out.c.assign(size_t(q), 0.0);
    for (int64_t i = 0; i < q; ++i) {
        for (int64_t k = 0; k < n; ++k) {
            const double w = C[size_t(i * n + k)];
            for (int64_t j = 0; j < x.P.cols; ++j) {
                out.P.at(i, j) += w * x.P.at(k, j);
            }
            out.c[size_t(i)] += w * x.c[size_t(k)];
        }
    }
    return out;
}


// The outputs -------------------------------------------------------------------------------------

/// The interval of the deviation that the time `mid` lies in, of N equal ones.
int64_t aux_interval(const FalsifyProblem &p, int64_t N, double mid) {
    const double T = p.t_final - p.t_start;
    return std::clamp<int64_t>(int64_t(std::floor((mid - p.t_start) / T * double(N))), 0, N - 1);
}

/// Adds D u + k to the output, u the input of the piece with the midpoint `mid`.
void aux_add_terms(FalsifyOutput &out, const LinearSys &sys, const FalsifyProblem &p, int64_t N,
                   double mid) {
    const std::vector<double> k = sys.k() ? sys.k()->data() : std::vector<double>();
    for (size_t i = 0; i < k.size(); ++i) {
        out.c[i] += k[i];
    }
    if (!sys.D()) {
        return;
    }
    const int64_t n = sys.dim(), m = sys.input_dim(), s = aux_interval(p, N, mid);
    const std::vector<double> D = sys.D()->data(), u_nom = aux_nominal(p, m, mid);
    for (int64_t i = 0; i < out.P.rows; ++i) {
        for (int64_t j = 0; j < m; ++j) {
            const double w = D[size_t(i * m + j)];
            out.P.at(i, n + s * m + j) += w;
            out.c[size_t(i)] += w * u_nom[size_t(j)];
        }
    }
}

/// The state at t_start: x = x0.
State aux_start(int64_t n, int64_t vars) {
    State x{FalsifyMat(n, vars), std::vector<double>(size_t(n), 0.0)};
    for (int64_t i = 0; i < n; ++i) {
        x.P.at(i, i) = 1.0;
    }
    return x;
}

/// The state advanced over [a, b], split where the nominal input switches.
void aux_advance_interval(State &x, const LinearSys &sys, const FalsifyProblem &p, int64_t N,
                          double a, double b) {
    const int64_t n = sys.dim(), m = sys.input_dim();
    const std::vector<double> cuts = aux_cuts(sys, p, a, b);
    for (size_t i = 0; i + 1 < cuts.size(); ++i) {
        // 1. the piece's midpoint decides which deviation and nominal input hold on it
        const double mid = 0.5 * (cuts[i] + cuts[i + 1]);
        const int64_t s = aux_interval(p, N, mid);
        // 2. the state after the piece
        aux_advance(x, aux_discretize(sys, cuts[i + 1] - cuts[i]), aux_nominal(p, m, mid), n, m, s);
    }
}

/// The outputs at the times, the state advanced from one time to the next.
FalsifyGrid aux_outputs(const LinearSys &sys, const FalsifyProblem &p, int64_t N,
                        const std::vector<double> &t) {
    const int64_t n = sys.dim(), m = sys.input_dim();
    State x = aux_start(n, n + N * m);
    FalsifyGrid grid{{aux_output(sys, x, t.front(), n)}, n + N * m};
    for (size_t j = 0; j + 1 < t.size(); ++j) {
        // the input at a grid time is that of the piece that starts there
        const std::vector<double> cuts = aux_cuts(sys, p, t[j], t[j + 1]);
        aux_add_terms(grid.outputs.back(), sys, p, N, 0.5 * (cuts[0] + cuts[1]));
        aux_advance_interval(x, sys, p, N, t[j], t[j + 1]);
        grid.outputs.push_back(aux_output(sys, x, t[j + 1], n));
        // at the end of the horizon it is that of the last piece
        if (j + 2 == t.size()) {
            aux_add_terms(grid.outputs.back(), sys, p, N,
                          0.5 * (cuts[cuts.size() - 2] + cuts.back()));
        }
    }
    return grid;
}


// The replay --------------------------------------------------------------------------------------

/// The state x (n) after the time dt with the constant input u (m).
std::vector<double> aux_step(const FalsifyDiscrete &D, const std::vector<double> &x,
                             const double *u) {
    std::vector<double> next(x.size(), 0.0);
    for (int64_t i = 0; i < D.Ad.rows; ++i) {
        for (int64_t k = 0; k < D.Ad.cols; ++k) {
            next[size_t(i)] += D.Ad.at(i, k) * x[size_t(k)];
        }
        for (int64_t k = 0; k < D.Bd.cols; ++k) {
            next[size_t(i)] += D.Bd.at(i, k) * u[k];
        }
        next[size_t(i)] += D.cd.empty() ? 0.0 : D.cd[size_t(i)];
    }
    return next;
}

/// Adds M x to y, row by row.
void aux_add_product(std::vector<double> &y, const std::optional<Tensor> &M, const double *x) {
    if (!M) {
        return;
    }
    const std::vector<double> m = M->data();
    const size_t cols = m.size() / y.size();
    for (size_t i = 0; i < y.size(); ++i) {
        for (size_t j = 0; j < cols; ++j) {
            y[i] += m[i * cols + j] * x[j];
        }
    }
}

/// The output C x + D u + k of a state under the input u.
std::vector<double> aux_output_of(const LinearSys &sys, const std::vector<double> &x,
                                  const double *u) {
    std::vector<double> y = sys.C() ? std::vector<double>(size_t(sys.output_dim()), 0.0) : x;
    aux_add_product(y, sys.C(), x.data());
    aux_add_product(y, sys.D(), u);
    const std::vector<double> k = sys.k() ? sys.k()->data() : std::vector<double>();
    for (size_t i = 0; i < k.size(); ++i) {
        y[i] += k[i];
    }
    return y;
}

/// The input of the run at the time t: that of the piece which starts there or holds it.
std::vector<double> aux_input_at(const FalsifyRun &run, double t) {
    const std::vector<double> tu = run.tu.data(), u = run.u.data();
    const size_t m = u.size() / tu.size();
    size_t piece = 0;
    while (piece + 1 < tu.size() && tu[piece + 1] <= t) {
        ++piece;
    }
    return {u.begin() + std::ptrdiff_t(piece * m), u.begin() + std::ptrdiff_t((piece + 1) * m)};
}

/// The state of the run x at the time t, simulated to the time `end`, cut where the input changes.
std::vector<double> aux_simulate(const LinearSys &sys, const FalsifyRun &run, std::vector<double> x,
                                 double t, double end) {
    const std::vector<double> tu = run.tu.data(), u = run.u.data();
    const int64_t m = sys.input_dim();
    size_t piece = 0;
    while (t < end) {
        while (piece + 1 < tu.size() && tu[piece + 1] <= t) {
            ++piece;
        }
        const double next = piece + 1 < tu.size() ? std::min(tu[piece + 1], end) : end;
        x = aux_step(aux_discretize(sys, next - t), x, u.data() + piece * size_t(m));
        t = next;
    }
    return x;
}

/// The points between two times of the grid at which a violated formula is judged again.
constexpr int64_t kBetween = 16;

/// The least robustness of the formulas on the samples s of the run. A violation at the grid times
/// alone does not count: then the run is judged again on a finer grid.
double aux_formulas(const LinearSys &sys, const FalsifyProblem &p, const FalsifyRun &run,
                    const std::vector<FalsifySpec> &specs, double step, const FalsifySamples &s) {
    const double least = priv_falsify_formulas(specs, p.t_start, step, s.times, s.ys);
    if (least >= 0) {
        return least;
    }
    // the same run at kBetween times as many points
    const double fine = step / double(kBetween);
    const auto K = int64_t(std::llround((p.t_final - p.t_start) / fine));
    FalsifyGrid grid;
    for (int64_t k = 0; k <= K; ++k) {
        FalsifyOutput o;
        o.t = p.t_start + double(k) * fine;
        grid.outputs.push_back(std::move(o));
    }
    const FalsifySamples between = priv_falsify_samples(sys, p, run, grid);
    return priv_falsify_formulas(specs, p.t_start, fine, between.times, between.ys);
}

} // namespace


// ===========================================  MAIN  =========================================== //

FalsifyDiscrete priv_falsify_discretize(const LinearSys &sys, double dt) {
    // 1. the exponential of the flow over the step
    return aux_discretize(sys, dt);
}


FalsifyGrid priv_falsify_grid(const LinearSys &sys, const FalsifyProblem &problem, int64_t N,
                              const std::vector<double> &extra_times) {
    // 1. the grid times: the N + 1 equal points of the horizon and the extra ones
    const std::vector<double> t = aux_times(sys, problem, N, extra_times);
    // 2. the outputs at the times, as affine maps of the unknowns (x0, w_0, ..., w_{N-1})
    FalsifyGrid grid = aux_outputs(sys, problem, N, t);
    // 3. the step of the horizon
    grid.step = (problem.t_final - problem.t_start) / double(N);
    // 4. the grid
    return grid;
}

FalsifySamples priv_falsify_samples(const LinearSys &sys, const FalsifyProblem &problem,
                                    const FalsifyRun &run, const FalsifyGrid &grid) {
    // 1. the initial state and the start of the horizon
    std::vector<double> x = run.x0.data();
    double t = problem.t_start; // the time of x
    // 2. the outputs, from one time of the grid to the next
    FalsifySamples out;
    // 3. each after the one before
    for (const FalsifyOutput &o : grid.outputs) {
        // a. the simulation to the time
        x = aux_simulate(sys, run, x, t, o.t);
        t = std::max(t, o.t);
        // b. the output there
        const std::vector<double> y = aux_output_of(sys, x, aux_input_at(run, o.t).data());
        out.times.push_back(o.t);
        out.ys.insert(out.ys.end(), y.begin(), y.end());
    }
    // 4. the outputs
    return out;
}

double priv_falsify_replay(const LinearSys &sys, const FalsifyProblem &problem,
                           const FalsifyRun &run, const std::vector<FalsifySpec> &specs,
                           const FalsifyGrid &grid) {
    // 1. the outputs of the run
    const FalsifySamples s = priv_falsify_samples(sys, problem, run, grid);
    // 2. how far a time may be off its interval
    const double eps = priv_time_tol(sys, problem);
    // 3. the least robustness of the sets that are active at each time
    double least = std::numeric_limits<double>::infinity();
    // 4. over the times
    for (std::size_t k = 0; k < s.times.size(); ++k) {
        // the outputs of the time
        const std::size_t q = s.ys.size() / s.times.size();
        const std::vector<double> y(s.ys.begin() + std::ptrdiff_t(k * q),
                                    s.ys.begin() + std::ptrdiff_t((k + 1) * q));
        least = std::min(least, priv_falsify_robustness(specs, s.times[k], eps, y));
    }
    // 5. the formulas on the whole run
    return std::min(least, aux_formulas(sys, problem, run, specs, grid.step, s));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
