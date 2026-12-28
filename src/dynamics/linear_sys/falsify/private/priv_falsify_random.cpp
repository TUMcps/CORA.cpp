// priv_falsify_random - random runs and Koopman surrogates of a black box
//
// "monte_carlo" simulates random initial states of the initial set with random inputs, constant on
// each of N equal intervals, and keeps the run of the least robustness. "koopman" lifts the state
// by 50 random Fourier features, fits a linear discrete-time model to the simulated runs (dmd),
// takes the run that a linear program per time of that model suggests, simulates it and fits again;
// after five runs without a violation it starts anew from a random run. Both stop at a violation or
// after max_time seconds. The robustness of a safe or unsafe set is the distance in halfspaces at
// the sample times, that of a temporal-logic formula the robustness of the trace, whose windows
// count from t_start. The features enter the programs linearized at the centre of the initial set.
// Raises Error::not_supported if "koopman" gets a formula or a black box whose outputs are not its
// states.
//
// Syntax:
//           FalsifyResult r = priv_falsify_random(box, problem, specs, options);
//           priv_falsify_check_algorithm(options);
//           int64_t pieces = priv_falsify_nominal_pieces(problem);
//
// Inputs:
//           box - the sizes, the run of the unknowns and the simulation of a run
//           problem - the sets, the horizon and the nominal input
//           specs - safe sets, unsafe sets and (monte_carlo) temporal-logic formulas
//           options - algorithm "koopman" or "monte_carlo", max_time, n_const_inp (default: 10)
//
// Outputs:
//           r - whether a violation was found, its least robustness, N, the initial state and input
//           pieces - the number of equal pieces of the nominal input
//
// See also: priv_falsify.h
//
// References:
//    [1] S. Bak, S. Bogomolov, B. Hencey, N. Kochdumper, E. Lew, K. Potomkin, "Reachability of
//        Koopman linearized systems using random Fourier feature observables and polynomial
//        zonotope refinement", CAV 2022

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: global/functions/helper/dynamics/falsify/falsify.m
// CORA: global/functions/helper/dynamics/falsify/falsifyMonteCarlo.m
// CORA: global/functions/helper/dynamics/falsify/falsifyKoopman.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/dmd.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/set.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::specification;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Robustness ----------------------------------------------------------------------------------

/// The specifications as halfspaces and formulas.
struct Specs {
    std::vector<FalsifySpec> sets;
    std::vector<Stl> formulas;
};

/// Sorts the specifications into sets and formulas.
Specs aux_specs(const std::vector<Specification> &specs, const FalsifyProblem &p) {
    Specs out;
    for (const Specification &s : specs) {
        if (s.type() != SpecType::logic) {
            out.sets.push_back(priv_falsify_spec(s, p.t_start, p.t_final));
        } else if (s.time()) {
            CORA_FAIL(Error::not_supported, std::string("a formula has its own windows; "
                                                        "with_time is not read"));
        } else {
            out.formulas.push_back(s.formula());
        }
    }
    return out;
}

/// The samples of a trace, one row per time (K, q): the outputs, else the states.
std::pair<std::vector<double>, int64_t> aux_samples(const Trajectory &T) {
    const std::optional<Tensor> &y = T.y() ? T.y() : T.x();
    if (!y || T.t().empty() || T.num_trajectories() != 1 || T.num_samples() != 1) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the simulation must return one trajectory with states or outputs "
                              "and their times"));
    }
    return {y->data(), y->shape().back()};
}

/// The least robustness of the trace over all specifications.
double aux_robustness(const Specs &specs, const FalsifyProblem &p, const Trajectory &T) {
    const auto [y, q] = aux_samples(T);
    const std::vector<double> &t = T.t();
    const int64_t K = int64_t(y.size()) / q;
    const double eps = numerics::kStepCount * (p.t_final - p.t_start);
    double least = std::numeric_limits<double>::infinity();
    // the sets at every sample time of their window
    for (const FalsifySpec &spec : specs.sets) {
        if (int64_t(spec.rows.front().a.size()) != q) {
            CORA_FAIL(Error::dimension_mismatch, "a specification must have " + std::to_string(q) +
                                                     " dimensions, the output's");
        }
    }
    for (int64_t k = 0; k < K && !specs.sets.empty(); ++k) {
        const std::vector<double> yk(y.begin() + std::ptrdiff_t(k * q),
                                     y.begin() + std::ptrdiff_t((k + 1) * q));
        least = std::min(least, priv_falsify_robustness(specs.sets, t[std::size_t(k)], eps, yk));
    }
    // the formulas on the whole trace
    const std::optional<Tensor> &source = T.y() ? T.y() : T.x();
    for (const Stl &phi : specs.formulas) {
        least = std::min(least, phi.robustness(Tensor::like(*source, y, {K, q}), t));
    }
    return least;
}


// The Random Unknowns -----------------------------------------------------------------------------

/// A random initial state and N random deviations of the input, z = (x0, w_0, ..., w_{N-1}).
std::vector<double> aux_random_point(const FalsifyBlackBox &box, const FalsifyProblem &p, int64_t N,
                                     Rng &rng) {
    std::vector<double> z = (*p.initial_set)->rand_point(1, rng).data();
    if (box.m > 0 && p.input_set) {
        const std::vector<double> w = (*p.input_set)->rand_point(N, rng).data();
        z.insert(z.end(), w.begin(), w.end());
    }
    z.resize(std::size_t(box.n + N * box.m), 0.0);
    return z;
}

/// Seconds since the start.
double aux_spent(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}


// The Surrogate -----------------------------------------------------------------------------------

/// The features g(x) = [x; sqrt(2) cos(W x + b)] with 50 random rows of W and phases b.
struct Features {
    static constexpr int64_t count = 50;
    int64_t n = 0;
    std::vector<double> W, b;

    /// The lifted state.
    std::vector<double> operator()(const std::vector<double> &x) const {
        std::vector<double> out = x;
        for (int64_t i = 0; i < count; ++i) {
            out.push_back(std::numbers::sqrt2 * std::cos(phase(i, x)));
        }
        return out;
    }

    /// W_i x + b_i.
    double phase(int64_t i, const std::vector<double> &x) const {
        double a = b[std::size_t(i)];
        for (int64_t j = 0; j < n; ++j) {
            a += W[std::size_t(i * n + j)] * x[std::size_t(j)];
        }
        return a;
    }
};

/// The data of a run at the N + 1 times of the surrogate: the lifted states, interpolated, and the
/// input at the start of each interval.
Trajectory aux_data(const Features &g, const FalsifyProblem &p, const FalsifyRun &run,
                    const Trajectory &T, int64_t N) {
    const auto [y, q] = aux_samples(T);
    const std::vector<double> &t = T.t();
    const std::vector<double> u = run.u.data(), tu = run.tu.data();
    const int64_t m = run.u.shape()[1], L = q + Features::count;
    const double dt = (p.t_final - p.t_start) / double(N);
    std::vector<double> x, v, times;
    // the samples at the surrogate's times
    for (int64_t k = 0; k <= N; ++k) {
        const double tk = p.t_start + double(k) * dt;
        // the sample before and after tk
        std::size_t i = 0;
        while (i + 2 < t.size() && t[i + 1] <= tk) {
            ++i;
        }
        const double s = t.size() > 1 ? (tk - t[i]) / (t[i + 1] - t[i]) : 0.0;
        std::vector<double> yk;
        for (int64_t j = 0; j < q; ++j) {
            const double a = y[std::size_t(int64_t(i) * q + j)];
            const double c = t.size() > 1 ? y[std::size_t(int64_t(i + 1) * q + j)] : a;
            yk.push_back(a + s * (c - a));
        }
        // its lifted state and the input of the interval
        const std::vector<double> lifted = g(yk);
        x.insert(x.end(), lifted.begin(), lifted.end());
        times.push_back(tk);
        if (k < N) {
            std::size_t piece = 0;
            while (piece + 1 < tu.size() && tu[piece + 1] <= tk + 0.5 * dt) {
                ++piece;
            }
            v.insert(v.end(), u.begin() + std::ptrdiff_t(int64_t(piece) * m),
                     u.begin() + std::ptrdiff_t(int64_t(piece + 1) * m));
        }
    }
    const std::optional<Tensor> input =
        m > 0 ? std::optional<Tensor>(Tensor::like(run.u, v, {N, m})) : std::nullopt;
    return Trajectory(input, Tensor::like(run.u, x, {N + 1, L}), std::nullopt, times);
}

/// The outputs of the surrogate at its times, affine in z = (x0, w): the features linearized at
/// the centre of the initial set, the state being the first n of the lifted one.
FalsifyGrid aux_surrogate(const LinearSysDT &sys, const Features &g, const FalsifyProblem &p,
                          int64_t m, int64_t N) {
    const int64_t n = g.n, L = n + Features::count, vars = n + N * m;
    const std::vector<double> A = sys.A().data();
    const std::vector<double> B = sys.B() ? sys.B()->data() : std::vector<double>();
    const std::vector<double> c = sys.c() ? sys.c()->data() : std::vector<double>();
    const std::vector<double> x0 = (*p.initial_set)->center().data();
    const std::vector<double> nominal = p.input ? p.input->data() : std::vector<double>();
    const int64_t pieces = priv_falsify_nominal_pieces(p);
    // 1. the lifted state P z + d at the start
    FalsifyMat P(L, vars);
    std::vector<double> d = g(x0);
    for (int64_t i = 0; i < L; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            const double slope = i < n ? double(i == j)
                                       : -std::numbers::sqrt2 * std::sin(g.phase(i - n, x0)) *
                                             g.W[std::size_t((i - n) * n + j)];
            P.at(i, j) = slope;
            d[std::size_t(i)] -= slope * x0[std::size_t(j)];
        }
    }
    FalsifyGrid grid{{}, vars};
    for (int64_t k = 0; k <= N; ++k) {
        // 2. the output: the first n rows
        FalsifyMat C(n, vars);
        std::copy(P.a.begin(), P.a.begin() + std::ptrdiff_t(n * vars), C.a.begin());
        grid.outputs.push_back({p.t_start + double(k) * sys.time_step(), std::move(C),
                                std::vector<double>(d.begin(), d.begin() + n)});
        if (k == N) {
            break;
        }
        // 3. the next lifted state
        FalsifyMat next(L, vars);
        std::vector<double> e = c.empty() ? std::vector<double>(std::size_t(L), 0.0) : c;
        for (int64_t i = 0; i < L; ++i) {
            for (int64_t l = 0; l < L; ++l) {
                const double a = A[std::size_t(i * L + l)];
                for (int64_t j = 0; j < vars; ++j) {
                    next.at(i, j) += a * P.at(l, j);
                }
                e[std::size_t(i)] += a * d[std::size_t(l)];
            }
            for (int64_t j = 0; j < m; ++j) {
                const double b = B.empty() ? 0.0 : B[std::size_t(i * m + j)];
                next.at(i, n + k * m + j) += b;
                if (!nominal.empty()) {
                    e[std::size_t(i)] += b * nominal[std::size_t((k * pieces / N) * m + j)];
                }
            }
        }
        P = std::move(next);
        d = std::move(e);
    }
    return grid;
}


// The Algorithms ----------------------------------------------------------------------------------

/// The candidate of the unknowns z, keeping the best.
FalsifyCandidate aux_try(const FalsifyModel &model, const FalsifyProblem &p,
                         const std::vector<double> &z, int64_t N, FalsifyCandidate &best) {
    FalsifyCandidate c = priv_falsify_candidate(model, p, z, N);
    if (!best.found || c.violates || c.robustness < best.robustness) {
        best = c;
    }
    return c;
}

/// Random runs until one violates a specification or the time is up.
FalsifyCandidate aux_monte_carlo(const FalsifyBlackBox &box, const FalsifyModel &model,
                                 const FalsifyProblem &p, const FalsifyOptions &o, int64_t N) {
    Rng rng(kSeed);
    FalsifyCandidate best;
    const auto start = std::chrono::steady_clock::now();
    do {
        aux_try(model, p, aux_random_point(box, p, N, rng), N, best);
    } while (!best.violates && aux_spent(start) < o.max_time);
    return best;
}

/// The runs that the surrogates suggest, from a random run anew after five.
FalsifyCandidate aux_koopman(const FalsifyBlackBox &box, const FalsifyModel &model,
                             const FalsifyProblem &p, const std::vector<FalsifySpec> &specs,
                             const FalsifyOptions &o, int64_t N) {
    Rng rng(kSeed);
    Features g{box.n, rng.normal(std::size_t(Features::count * box.n), 1.0),
               rng.uniform(std::size_t(Features::count), 0.0, 2 * std::numbers::pi)};
    const double dt = (p.t_final - p.t_start) / double(N);
    const double eps = numerics::kStepCount * (p.t_final - p.t_start);
    FalsifyCandidate best;
    const auto start = std::chrono::steady_clock::now();
    do {
        // 1. a random run
        const std::vector<double> z = aux_random_point(box, p, N, rng);
        const FalsifyCandidate first = aux_try(model, p, z, N, best);
        const Trajectory T = box.trace(first.run);
        const auto [y, q] = aux_samples(T);
        const std::vector<double> x0 = first.run.x0.data();
        for (int64_t j = 0; j < box.n; ++j) {
            const double gap = q == box.n ? std::abs(y[std::size_t(j)] - x0[std::size_t(j)]) : 1.0;
            if (!(gap <= default_tol(first.run.x0.dtype()) * (1 + std::abs(x0[std::size_t(j)])))) {
                CORA_FAIL(Error::not_supported,
                          std::string("koopman needs a system whose outputs are its states"));
            }
        }
        std::vector<Trajectory> data{aux_data(g, p, first.run, T, N)};
        // 2. the suggestions of the surrogates of the data
        while (!best.violates && data.size() <= 5 && aux_spent(start) < o.max_time) {
            const LinearSysDT sys = LinearSysDT::identify(Trajectory::concat(data), alg::Dmd{}, dt);
            const FalsifySolution s = priv_falsify_solve(
                box.n, box.m, eps, p, aux_surrogate(sys, g, p, box.m, N), specs, N);
            if (!s.found) {
                break;
            }
            const FalsifyCandidate c = aux_try(model, p, s.z, N, best);
            data.push_back(aux_data(g, p, c.run, box.trace(c.run), N));
        }
    } while (!best.violates && aux_spent(start) < o.max_time);
    return best;
}

/// The random runs or the surrogates, a run counted by its simulation.
FalsifyResult aux_random(const FalsifyBlackBox &box, const FalsifyProblem &problem,
                         const std::vector<Specification> &specs, const FalsifyOptions &options) {
    // 1. the halfspaces and formulas
    const Specs s = aux_specs(specs, problem);
    const int64_t N = options.n_const_inp.value_or(10);
    // 2. a run counts by its simulation
    const FalsifyModel model{box.n, box.m, box.run, [&](const FalsifyRun &run) {
                                 return aux_robustness(s, problem, box.trace(run));
                             }};
    if (options.algorithm == "koopman" && !s.formulas.empty()) {
        CORA_FAIL(Error::not_supported,
                  std::string("koopman takes no formulas (that needs a mixed-integer program); "
                              "use monte_carlo"));
    }
    // 3. the random runs or the surrogates
    const FalsifyCandidate best = options.algorithm == "koopman"
                                      ? aux_koopman(box, model, problem, s.sets, options, N)
                                      : aux_monte_carlo(box, model, problem, options, N);
    return {best.violates, best.robustness, N, best.run};
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_falsify_check_algorithm(const FalsifyOptions &options) {
    // 1. the four algorithms
    for (const char *name : {"single_opt", "multi_opt", "monte_carlo", "koopman"}) {
        if (options.algorithm == name) {
            return;
        }
    }
    // 2. any other name
    CORA_FAIL(Error::wrong_value,
              "the algorithm must be 'single_opt', 'multi_opt', 'monte_carlo' or 'koopman', "
              "not '" +
                  options.algorithm + "'");
}

int64_t priv_falsify_nominal_pieces(const FalsifyProblem &problem) {
    // 1. the rows of a piecewise input
    return problem.input && problem.input->shape().size() > 1 ? problem.input->shape()[0] : 1;
}

FalsifyResult priv_falsify_random(const FalsifyBlackBox &box, const FalsifyProblem &problem,
                                  const std::vector<Specification> &specs,
                                  const FalsifyOptions &options) {
    // 1. the specifications, then random runs or surrogates
    return aux_random(box, problem, specs, options);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
