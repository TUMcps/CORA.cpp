// priv_conform_strategies - the programs of conformance synthesis: outliers and recursion
//
// One program holds every test case (priv_conform_white). With num_outliers > 0, that many test
// cases may lie outside the sets: "rmse" drops those of the largest root-mean-square deviation from
// the nominal outputs; "greedy" drops, one at a time, the test case whose removal lowers the cost
// most; "search" follows every removal that does not raise it.
// Only test cases on the boundary of the sets are tried. The result is the best program found.
// The recursion [2] solves batches of test cases one after the other without center moves:
// "alpha" bounds the factors below by those of the batch before (times forgetting); "unsico"
// keeps the rows of the earlier batches, underapproximated by clusters of similar rows.
//
// Syntax:
//           ConformSolution s = priv_conform_program(data, alg);
//
// See also: conform, priv_conform_white
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.
//    [2] L. Luetzow, M. Althoff. "Recursive identification of reachset-conformant models using
//        constraint underapproximation", ACC 2025.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@contDynamics/private/priv_conform_iterOD.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/conform_white.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "dynamics/linear_sys_dt/private/priv.h"
#include "global/kmeans.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();


// The Runs ----------------------------------------------------------------------------------------

/// The run of every test case, those of `dropped` left out of the constraints.
ConformRun aux_run(const ConformData &d, const std::vector<int64_t> &dropped) {
    ConformRun run;
    run.constrained.assign(std::size_t(d.deviations.shape()[0]), 1);
    run.costed.assign(std::size_t(d.G.shape()[0]), 1);
    for (const int64_t m : dropped) {
        run.constrained[std::size_t(m)] = 0;
    }
    return run;
}


// Outliers ----------------------------------------------------------------------------------------

/// The num_outliers test cases of the largest root-mean-square deviation.
std::vector<int64_t> aux_rmse(const ConformData &d, int count) {
    const int64_t M = d.deviations.shape()[0];
    const Tensor dev = d.deviations.reshape(Shape{M, d.deviations.numel() / M});
    const Tensor nan = dev.detach().isnan();
    const Tensor sq = Tensor::where(nan, dev.zeros_like(), dev.square()).sum(1);
    const Tensor n = nan.ones_like().subtract(nan).sum(1).maximum(1.0);
    const std::vector<double> rms = sq.divide(n).sqrt().data();
    std::vector<int64_t> order(static_cast<std::size_t>(M));
    for (int64_t m = 0; m < M; ++m) {
        order[std::size_t(m)] = m;
    }
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return rms[std::size_t(a)] > rms[std::size_t(b)];
    });
    order.resize(std::size_t(std::min<int64_t>(count, M)));
    std::sort(order.begin(), order.end());
    return order;
}

/// The search over removals: level i holds the sets of i dropped test cases; "greedy" keeps the
/// best of a level, "search" every one that does not raise the cost.
std::vector<int64_t> aux_search(const ConformData &d, const alg::ConformWhite &alg) {
    const bool greedy = alg.outlier_method == "greedy";
    struct Node {
        std::vector<int64_t> dropped;
        ConformSolved solved;
    };
    std::vector<Node> level{{{}, priv_conform_solve(d, alg, aux_run(d, {}), false)}};
    std::vector<int64_t> best = {};
    double best_fval = level.front().solved.fval;
    for (int i = 0; i < alg.num_outliers && best_fval > 0; ++i) {
        std::vector<Node> next;
        std::set<std::vector<int64_t>> seen;
        for (const Node &node : level) {
            for (const int64_t m : node.solved.active) {
                // the node without test case m, once per set of dropped test cases
                std::vector<int64_t> dropped = node.dropped;
                dropped.push_back(m);
                std::sort(dropped.begin(), dropped.end());
                if (!seen.insert(dropped).second) {
                    continue;
                }
                ConformSolved s = priv_conform_solve(d, alg, aux_run(d, dropped), false);
                if (!greedy && s.fval > node.solved.fval) {
                    continue;
                }
                if (s.fval < best_fval) {
                    best_fval = s.fval;
                    best = dropped;
                }
                next.push_back({dropped, std::move(s)});
            }
        }
        // greedy: the best node of the level only
        if (greedy && !next.empty()) {
            const auto it =
                std::min_element(next.begin(), next.end(), [](const Node &a, const Node &b) {
                    return a.solved.fval < b.solved.fval;
                });
            next = {*it};
        }
        level = std::move(next);
    }
    return best;
}


// The Recursion -----------------------------------------------------------------------------------

/// The rows (A, b) on alpha underapproximated so that every point of P (columns: points) still
/// holds them: clusters of similar rows become their largest coefficients and least bound, a
/// cluster that would cut a point off is split further.
void aux_unsico(const Tensor &like, std::vector<double> &A, std::vector<double> &b, int64_t n_a,
                const std::vector<std::vector<double>> &points, int clusters, uint64_t seed) {
    const int64_t R = int64_t(b.size());
    if (clusters >= double(R) / 2.0) {
        return;
    }
    std::vector<double> rows;
    for (int64_t r = 0; r < R; ++r) {
        rows.insert(rows.end(), A.begin() + long(r * n_a), A.begin() + long((r + 1) * n_a));
        rows.push_back(b[std::size_t(r)]);
    }
    const KMeans km = kmeans(Tensor::like(like, rows, {R, n_a + 1}), clusters, {.seed = seed});
    // a clustering that does not split the rows keeps them
    if (std::all_of(km.labels.begin(), km.labels.end(),
                    [&](int64_t l) { return l == km.labels.front(); })) {
        return;
    }
    std::vector<double> A_out, b_out;
    for (int64_t c = 0; c < clusters; ++c) {
        // the rows of the cluster and their envelope
        std::vector<double> Ac, bc, top(std::size_t(n_a), -kInf);
        double low = kInf;
        for (int64_t r = 0; r < R; ++r) {
            if (km.labels[std::size_t(r)] != c) {
                continue;
            }
            Ac.insert(Ac.end(), A.begin() + long(r * n_a), A.begin() + long((r + 1) * n_a));
            bc.push_back(b[std::size_t(r)]);
            for (int64_t j = 0; j < n_a; ++j) {
                top[std::size_t(j)] = std::max(top[std::size_t(j)], A[std::size_t(r * n_a + j)]);
            }
            low = std::min(low, b[std::size_t(r)]);
        }
        // the envelope may not cut off an optimal point
        if (bc.empty()) {
            continue;
        }
        bool cuts = false;
        for (const std::vector<double> &p : points) {
            double v = -low;
            for (int64_t j = 0; j < n_a; ++j) {
                v += top[std::size_t(j)] * p[std::size_t(j)];
            }
            cuts = cuts || v > 0;
        }
        if (cuts) {
            aux_unsico(like, Ac, bc, n_a, points, clusters, seed + 1);
        } else {
            Ac = top;
            bc = {low};
        }
        A_out.insert(A_out.end(), Ac.begin(), Ac.end());
        b_out.insert(b_out.end(), bc.begin(), bc.end());
    }
    A = A_out;
    b = b_out;
}

/// The rows scaled by minus the sum of their coefficients (rows of a nonnegative sum stay).
void aux_normalize(std::vector<double> &A, std::vector<double> &b, int64_t n_a) {
    for (std::size_t r = 0; r < b.size(); ++r) {
        double sum = 0;
        for (int64_t j = 0; j < n_a; ++j) {
            sum += A[r * std::size_t(n_a) + std::size_t(j)];
        }
        if (sum >= 0) {
            continue;
        }
        for (int64_t j = 0; j < n_a; ++j) {
            A[r * std::size_t(n_a) + std::size_t(j)] /= -sum;
        }
        b[r] /= -sum;
    }
}

/// The optimal points of the rows under num_points - 1 random costs (cost times [0, 2)), and p.
std::vector<std::vector<double>> aux_points(const std::vector<double> &A,
                                            const std::vector<double> &b, const Tensor &cost,
                                            const std::vector<double> &p,
                                            const alg::ConformWhite &alg, int64_t n_a, Rng &rng) {
    std::vector<std::vector<double>> points{p};
    LinProg lp;
    lp.n = int(n_a);
    lp.Aineq = A;
    for (const double x : b) {
        lp.bineq.push_back(x - alg.robustness);
    }
    lp.lb.assign(std::size_t(n_a), alg.a_min);
    lp.ub.assign(std::size_t(n_a), alg.a_max);
    // the random costs, each the cost times draws in [0, 2)
    const std::vector<double> c = cost.data();
    std::vector<std::vector<double>> costs;
    for (int j = 1; j < alg.num_points; ++j) {
        std::vector<double> r(static_cast<std::size_t>(n_a));
        rng.uniform(r.data(), r.size(), 0.0, 2.0);
        for (int64_t a = 0; a < n_a; ++a) {
            r[std::size_t(a)] *= c[std::size_t(a)];
        }
        costs.push_back(r);
    }
    for (const LinProgResult &res : linprog(lp, costs, false)) {
        points.push_back(res.status == LinProgResult::Status::optimal ? res.x : p);
    }
    return points;
}

/// The recursive identification: the batches of test cases one after the other.
ConformSolution aux_recursive(const ConformData &data, const alg::ConformWhite &alg) {
    if (alg.cost != "interval") {
        CORA_FAIL(Error::not_supported, "the recursion needs cost = 'interval'");
    }
    if (alg.recursive == "unsico" && alg.constraints == "gen") {
        CORA_FAIL(Error::not_supported, "recursive 'unsico' needs constraints 'half'");
    }
    ConformData d = data; // the recursion keeps the centers (CORA's n_c = 0)
    d.Q = std::nullopt;
    alg::ConformWhite a = alg;
    if (alg.recursive == "unsico") {
        a.constraints = "half";
    }
    const int64_t M = d.deviations.shape()[0], Mg = d.G.shape()[0];
    const int64_t n_a = d.eta_x + d.eta_u;
    Rng rng(static_cast<uint64_t>(alg.seed));
    ConformRun run;
    ConformSolved last;
    for (int64_t start = 0; start < M; start += alg.batch_size) {
        // the test cases of the batch, the cost of the earlier ones scaled down
        const int64_t stop = std::min<int64_t>(M, start + alg.batch_size);
        run.constrained.assign(std::size_t(M), 0);
        run.costed.assign(std::size_t(Mg), Mg == 1 ? 1 : 0);
        for (int64_t m = start; m < stop; ++m) {
            run.constrained[std::size_t(m)] = 1;
            if (Mg > 1) {
                run.costed[std::size_t(m)] = 1;
            }
        }
        if (start > 0) {
            run.earlier_cost = last.cost * alg.forgetting_cost;
        }
        last = priv_conform_solve(d, a, run, false);
        if (!last.solution.feasible || stop == M) {
            break;
        }
        // the next batch: the factors bounded below, or the rows underapproximated
        if (alg.recursive == "alpha") {
            const std::vector<double> alpha = last.solution.alpha.data();
            run.lb = std::vector<double>(std::size_t(n_a));
            for (int64_t i = 0; i < n_a; ++i) {
                (*run.lb)[std::size_t(i)] = alg.forgetting * alpha[std::size_t(i)];
            }
            continue;
        }
        std::vector<double> A = run.A, b = run.b;
        A.insert(A.end(), last.A.begin(), last.A.end());
        b.insert(b.end(), last.b.begin(), last.b.end());
        aux_normalize(A, b, n_a);
        const std::vector<std::vector<double>> points =
            aux_points(A, b, last.cost, last.solution.alpha.data(), alg, n_a, rng);
        aux_unsico(d.G, A, b, n_a, points, alg.num_clusters, uint64_t(alg.seed));
        for (double &x : b) {
            x *= alg.forgetting;
        }
        run.A = A;
        run.b = b;
    }
    // the centers stay: moves of zero for a system that has them
    if (data.Q) {
        last.solution.dc = data.G.zeros_like(Shape{data.Q->shape()[3]});
    }
    return last.solution;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConformSolution priv_conform_program(const ConformData &data, const alg::ConformWhite &alg) {
    // 1. the recursion solves the batches of test cases one after the other
    if (!alg.recursive.empty()) {
        return aux_recursive(data, alg);
    }
    // 2. the test cases left out: none
    std::vector<int64_t> dropped;
    // 3. or by their deviation, by branch and bound, or by the search
    if (alg.num_outliers > 0) {
        dropped = alg.outlier_method == "rmse" ? aux_rmse(data, alg.num_outliers)
                  : alg.outlier_method == "MILP"
                      ? priv_conform_milp_outliers(data, alg, aux_run(data, {}))
                      : aux_search(data, alg);
    }
    // 4. the one program of the test cases that stay
    ConformSolution s = priv_conform_solve(data, alg, aux_run(data, dropped), true).solution;
    // 5. the test cases left out are part of the solution
    s.outliers = dropped;
    return s;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
