// priv_falsify_refine - what every falsification shares: robustness, admissibility, refinement
//
// A candidate counts only if the simulation of its run violates a specification and its initial
// state and inputs lie in their sets without a tolerance; a program's optimum lies on their
// boundaries, so a candidate outside by rounding is moved slightly to the centers. The grids of
// input intervals double from 5 until a violation is found, the optimum has converged (the
// estimate of its limit), or max_time has passed.
//
// Syntax:
//           double r = priv_falsify_robustness(specs, t, eps, y);
//           FalsifyCandidate c = priv_falsify_candidate(model, problem, z, N);
//           FalsifyResult res = priv_falsify_refine(solve_grid, options, max_N);
//
// See also: priv_falsify.h

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/falsify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/mask.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Candidates ----------------------------------------------------------------------------------

/// The robustness of the output y for one specification.
double aux_robustness(const FalsifySpec &spec, const std::vector<double> &y) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    double r = spec.unsafe ? -kInf : kInf;
    for (const FalsifyRow &row : spec.rows) {
        double ay = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            ay += row.a[i] * y[i];
        }
        r = spec.unsafe ? std::max(r, ay - row.b) : std::min(r, row.b - ay);
    }
    return r;
}

/// Whether the initial state and the deviations of the input in z lie in their sets, without a
/// tolerance; with a nominal input also the deviations as the run has them, (u + w) - u.
CORA_FROM_NUMBERS bool aux_admissible(int64_t n, int64_t m, const FalsifyProblem &p,
                                      const std::vector<double> &z, int64_t N) {
    const auto inside = [](const sets::Set &S, const std::vector<double> &x, int64_t cols) {
        const Shape shape{int64_t(x.size()) / cols, cols};
        return S->contains(Tensor::from_data(x, shape), "exact", Tol(0.0)).all();
    };
    if (!inside(*p.initial_set, {z.begin(), z.begin() + n}, n)) {
        return false;
    }
    if (m == 0 || !p.input_set) {
        return true;
    }
    std::vector<double> w(z.begin() + n, z.begin() + n + N * m);
    const std::vector<double> nominal = p.input ? p.input->data() : std::vector<double>();
    for (std::size_t k = 0; k < nominal.size(); k += std::size_t(m)) {
        for (std::size_t i = 0; i < std::size_t(N * m); ++i) {
            const double base = nominal[k + i % std::size_t(m)];
            const double sum = base + z[std::size_t(n) + i];
            w.push_back(sum - base);
        }
    }
    return inside(*p.input_set, w, m);
}

/// The unknowns z with the initial state and the deviations moved by the factor s of their way to
/// the centers of their sets.
CORA_FROM_NUMBERS std::vector<double> aux_moved_in(int64_t n, int64_t m, const FalsifyProblem &p,
                                                   std::vector<double> z, int64_t N, double s) {
    const std::vector<double> x = (*p.initial_set)->center().data();
    for (int64_t i = 0; i < n; ++i) {
        z[std::size_t(i)] += s * (x[std::size_t(i)] - z[std::size_t(i)]);
    }
    if (m == 0 || !p.input_set) {
        return z;
    }
    const std::vector<double> u = (*p.input_set)->center().data();
    for (int64_t i = 0; i < N * m; ++i) {
        double &w = z[std::size_t(n + i)];
        w += s * (u[std::size_t(i % m)] - w);
    }
    return z;
}

/// The points (k, n) of z from the entry `first` on as center plus factors times the generators, so
/// that rounding leaves no point beside a flat zonotope.
CORA_FROM_NUMBERS void aux_onto(const sets::Set &S, int64_t first, int64_t k, int64_t n,
                                std::vector<double> &z) {
    if (!S.is<sets::Zonotope>() || S.as<sets::Zonotope>().generators().size(0) == 0) {
        return;
    }
    const sets::Zonotope &Z = S.as<sets::Zonotope>();
    const auto from = z.begin() + std::ptrdiff_t(first);
    const Tensor x = Tensor::from_data({from, from + std::ptrdiff_t(k * n)}, Shape{k, n});
    // the factors of least squares, kept in [-1, 1]
    const Tensor beta = (x - Z.center()).matmul(Z.generators().pinv()).clip(-1.0, 1.0);
    const std::vector<double> on = (Z.center() + beta.matmul(Z.generators())).data();
    std::copy(on.begin(), on.end(), from);
}

/// The initial state and the deviations of z on their zonotopes.
std::vector<double> aux_on_sets(int64_t n, int64_t m, const FalsifyProblem &p,
                                std::vector<double> z, int64_t N) {
    aux_onto(*p.initial_set, 0, 1, n, z);
    if (m > 0 && p.input_set) {
        aux_onto(*p.input_set, n, N, m, z);
    }
    return z;
}

/// Whether a violation that the simulation shows counts: while results are checked it is proved.
bool aux_accepted(const FalsifyModel &model, const FalsifyRun &run) {
    return !linprog_checked() || !model.proved || model.proved(run);
}

/// A violating candidate that is admissible, moved slightly into the sets if needed; else out.
FalsifyCandidate aux_confirm(const FalsifyModel &model, const FalsifyProblem &problem,
                             const std::vector<double> &z, int64_t N, FalsifyCandidate out) {
    // as they are, then moved in; then again on the generators of their zonotopes
    for (const bool snap : {false, true}) {
        for (const double s : {0.0, 0x1p-40, 0x1p-30, 0x1p-20}) {
            std::vector<double> inner =
                s == 0 ? z : aux_moved_in(model.n, model.m, problem, z, N, s);
            if (snap) {
                inner = aux_on_sets(model.n, model.m, problem, std::move(inner), N);
            }
            if (!aux_admissible(model.n, model.m, problem, inner, N)) {
                continue;
            }
            const FalsifyRun run = model.run(inner, N);
            const double robustness = model.replay(run);
            if (robustness < 0 && aux_accepted(model, run)) {
                return {true, true, robustness, run};
            }
        }
    }
    return out;
}


// The Refinement ----------------------------------------------------------------------------------

/// Whether the candidate ends the refinement: a violation, no program, a given or the last grid, a
/// converged optimum (which it records) or the time is up.
bool aux_done(const FalsifyCandidate &best, const FalsifyOptions &options,
              std::vector<double> &optima, std::chrono::steady_clock::time_point start, bool last) {
    optima.push_back(best.robustness);
    const double spent =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return !best.found || best.violates || options.n_const_inp || last ||
           priv_check_convergence(optima) || spent > options.max_time;
}

} // namespace


// ===========================================  MAIN  =========================================== //

double priv_falsify_robustness(const std::vector<FalsifySpec> &specs, double t, double eps,
                               const std::vector<double> &y) {
    // 1. nothing is violated yet
    double least = std::numeric_limits<double>::infinity();
    // 2. every specification whose window holds t
    for (const FalsifySpec &spec : specs) {
        if (t >= spec.t_lo - eps && t <= spec.t_hi + eps) {
            least = std::min(least, aux_robustness(spec, y));
        }
    }
    // 3. the least of them
    return least;
}

FalsifyCandidate priv_falsify_candidate(const FalsifyModel &model, const FalsifyProblem &problem,
                                        const std::vector<double> &z, int64_t N) {
    // 1. the run, simulated and evaluated
    FalsifyCandidate out{true, false, 0, model.run(z, N)};
    out.robustness = model.replay(out.run);
    // 2. a violation counts if it is admissible
    return out.robustness < 0 ? aux_confirm(model, problem, z, N, std::move(out)) : out;
}

FalsifyResult priv_falsify_refine(const std::function<FalsifyCandidate(int64_t N)> &solve_grid,
                                  const FalsifyOptions &options, int64_t max_N) {
    // 1. the grids of 5 intervals, then doubled, until aux_done
    int64_t N = options.n_const_inp.value_or(std::min<int64_t>(5, max_N));
    std::vector<double> optima;
    const auto start = std::chrono::steady_clock::now();
    // 2. the first grid
    FalsifyCandidate best = solve_grid(N);
    // 3. the next grid while none is an end
    while (!aux_done(best, options, optima, start, N >= max_N)) {
        N = std::min(2 * N, max_N);
        best = solve_grid(N);
    }
    // 4. the result of the last grid
    return {best.violates, best.robustness, N, best.run};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
