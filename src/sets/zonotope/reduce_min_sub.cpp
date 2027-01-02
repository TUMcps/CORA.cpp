// reduce_min_sub - fewer generators for a zonotope, one removed at a time by the cheapest rescaling
//
// Removes one generator g and rescales d (the dimension) of the others, g = sum_k f_k g_{j_k}, by
// the factors 1 + |f_k|, which encloses g. Of all choices of the removed generator and the d
// generators, the one is taken that is best by the method: "minVolume" the least volume of the
// result, "VSF" the least sum of the elementary symmetric polynomials of the factors weighted by
// binomials, "TSF" the least product of the factors, "shortestGenVol" and "shortestGenTSF" as
// "minVolume" and "TSF" but only the shortest generator is removed, "scalingDet" the largest
// product of the coefficients times |det| of the d generators (CORA calls it the minimum). Subsets
// of d dependent generators are skipped. The step is repeated until the order is reached. The
// result contains the zonotope. All subsets are examined: the cost grows with the binomial
// coefficient of the number of generators. Not a batch.
//
// Syntax:
//           [Zred, volume] = Z.reduce_min_sub(method);
//           [Zred, volume] = Z.reduce_min_sub(method, order);
//           [Zred, volume] = Z.reduce_min_sub(method, order, compose_volume);
//
// Inputs:
//           Z - a zonotope of dimension n with more than n generators
//           method - how the removed generator and the rescaled ones are chosen:
//             "minVolume"       the least volume of the result
//             "VSF"             the least sum of elementary symmetric polynomials of the factors
//             "TSF"             the least product of the factors
//             "shortestGenVol"  as "minVolume", the shortest generator is removed
//             "shortestGenTSF"  as "TSF", the shortest generator is removed
//             "scalingDet"      the largest product of the coefficients times |det|
//           order - the order to reduce to, at least 1; optional, default one generator fewer
//           compose_volume - whether the volume of the result is computed for the other methods;
//             optional, default false
//
// Outputs:
//           Zred - a zonotope that contains Z
//           volume - the volume of Zred for "minVolume", "shortestGenVol" or compose_volume, else
//             none
//
// Guarantee: outer
//
// See also: reduce, reduce_scott
//
// References: none (no paper confirmed for this method)

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Ngoc Toan Nguyen, Sebastian Sigl
// CORA: contSet/@zonotope/private/priv_minSubZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

using Matrix = std::vector<std::vector<double>>;

/// The generators of one candidate step: the removed generator, the d generators that absorb it and
/// the factors 1 + |f| they are scaled by.
struct Step {
    int64_t removed = -1;
    std::vector<int64_t> chosen;
    std::vector<double> factors, adjust;
    double score = 0.0;
};


// Determinants ------------------------------------------------------------------------------------

/// The determinant of the square matrix, by elimination with partial pivoting.
double aux_det(Matrix A) {
    double det = 1.0;
    for (std::size_t i = 0; i < A.size(); ++i) {
        std::size_t p = i;
        for (std::size_t r = i + 1; r < A.size(); ++r) {
            p = std::abs(A[r][i]) > std::abs(A[p][i]) ? r : p;
        }
        if (A[p][i] == 0.0) {
            return 0.0;
        }
        if (p != i) {
            std::swap(A[p], A[i]);
            det = -det;
        }
        det *= A[i][i];
        for (std::size_t r = i + 1; r < A.size(); ++r) {
            const double f = A[r][i] / A[i][i];
            for (std::size_t c = i; c < A.size(); ++c) {
                A[r][c] -= f * A[i][c];
            }
        }
    }
    return det;
}

/// The solution of A x = b by Cramer's rule on the host (the matrices are d x d with d small); none
/// if A is singular up to rounding.
std::optional<std::vector<double>> aux_solve(const Matrix &A, const std::vector<double> &b,
                                             double scale, double tol) {
    const double det = aux_det(A);
    if (!(std::abs(det) > tol * scale)) {
        return std::nullopt;
    }
    std::vector<double> x(b.size());
    for (std::size_t k = 0; k < b.size(); ++k) {
        Matrix Ak = A;
        for (std::size_t r = 0; r < b.size(); ++r) {
            Ak[r][k] = b[r];
        }
        x[k] = aux_det(Ak) / det;
    }
    return x;
}

/// The binomial coefficient.
double aux_choose(int64_t n, int64_t k) {
    double out = 1.0;
    for (int64_t i = 1; i <= k; ++i) {
        out = out * double(n - k + i) / double(i);
    }
    return out;
}

/// The sum of the products of the factors over all subsets of size k.
double aux_elementary(const std::vector<double> &f, std::size_t k) {
    std::vector<double> e(k + 1, 0.0);
    e[0] = 1.0;
    for (const double v : f) {
        for (std::size_t j = k; j >= 1; --j) {
            e[j] += e[j - 1] * v;
        }
    }
    return e[k];
}

/// All subsets of size d of the indices, as lists.
std::vector<std::vector<int64_t>> aux_subsets(const std::vector<int64_t> &index, int64_t d) {
    std::vector<std::vector<int64_t>> out;
    Combinations all(int64_t(index.size()), d);
    for (std::vector<int64_t> flat = all.next(1 << 20); !flat.empty(); flat = all.next(1 << 20)) {
        for (std::size_t s = 0; s + std::size_t(d) <= flat.size(); s += std::size_t(d)) {
            std::vector<int64_t> subset;
            subset.reserve(static_cast<std::size_t>(d));
            for (int64_t k = 0; k < d; ++k) {
                subset.push_back(index[std::size_t(flat[s + std::size_t(k)])]);
            }
            out.push_back(subset);
        }
    }
    return out;
}

/// The generators as columns of a d x d matrix.
Matrix aux_columns(const Matrix &G, const std::vector<int64_t> &subset) {
    Matrix M(G[0].size(), std::vector<double>(subset.size()));
    for (std::size_t c = 0; c < subset.size(); ++c) {
        for (std::size_t r = 0; r < G[0].size(); ++r) {
            M[r][c] = G[std::size_t(subset[c])][r];
        }
    }
    return M;
}

/// Whether a generator is zero.
bool aux_is_zero(const std::vector<double> &g) {
    return std::all_of(g.begin(), g.end(), [](double v) { return v == 0.0; });
}

/// The generators (one per row) on the host.
Matrix aux_host(const Tensor &G) {
    const std::size_t n = std::size_t(G.shape()[1]);
    const std::vector<double> flat = G.detach().data();
    Matrix host(std::size_t(G.shape()[0]), std::vector<double>(n));
    for (std::size_t i = 0; i < flat.size(); ++i) {
        host[i / n][i % n] = flat[i];
    }
    return host;
}

/// How many generators go for m generators of dimension n and the order to reach: one by default.
int64_t aux_step_count(int64_t m, int64_t n, std::optional<double> order) {
    if (m == 0) { // nothing to remove
        return 0;
    }
    if (order && *order < double(m - 1) / double(n)) {
        return std::lround(double(m) - *order * double(n));
    }
    return 1;
}

/// The candidates for removal: all generators, or the shortest one for the "shortestGen" methods.
std::vector<int64_t> aux_candidates(const Tensor &G, const std::string &method) {
    if (method == "shortestGenVol" || method == "shortestGenTSF") {
        return priv_smallest(G.detach().vector_norm(Tensor::Norm::two, -1).data(), 1);
    }
    std::vector<int64_t> all(static_cast<std::size_t>(G.shape()[0]));
    std::iota(all.begin(), all.end(), int64_t(0));
    return all;
}


// Candidates --------------------------------------------------------------------------------------

/// The best step of the method over the removed generators `removed` and all d-subsets of the
/// others, the first of equal scores.
Step aux_best_step(const Matrix &G, const std::vector<int64_t> &removed, const std::string &method,
                   double tol) {
    // 1. the sizes, the determinants of all d-subsets of the generators
    const int64_t m = int64_t(G.size()), d = int64_t(G[0].size());
    std::vector<int64_t> all(static_cast<std::size_t>(m));
    for (int64_t j = 0; j < m; ++j) {
        all[std::size_t(j)] = j;
    }
    const std::vector<std::vector<int64_t>> subsets = aux_subsets(all, d);
    std::vector<double> dets;
    dets.reserve(subsets.size());
    for (const auto &s : subsets) {
        dets.push_back(std::abs(aux_det(aux_columns(G, s))));
    }
    double scale = 0.0;
    for (const double v : dets) {
        scale = std::max(scale, v);
    }
    // 2. the candidates
    Step best;
    const bool volume_score = method == "minVolume" || method == "shortestGenVol";
    for (const int64_t i : removed) {
        std::vector<int64_t> others;
        for (int64_t j = 0; j < m; ++j) {
            if (j != i) {
                others.push_back(j);
            }
        }
        for (const auto &s : aux_subsets(others, d)) {
            if (std::any_of(s.begin(), s.end(),
                            [&](int64_t j) { return aux_is_zero(G[std::size_t(j)]); })) {
                continue;
            }
            const auto f = aux_solve(aux_columns(G, s), G[std::size_t(i)], scale, tol);
            if (!f) {
                continue;
            }
            Step step{i, s, *f, std::vector<double>(std::size_t(m), 1.0), 0.0};
            std::vector<double> chosen_adjust;
            for (std::size_t k = 0; k < s.size(); ++k) {
                step.adjust[std::size_t(s[k])] = 1.0 + std::abs((*f)[k]);
                chosen_adjust.push_back(1.0 + std::abs((*f)[k]));
            }
            // 3. the score of the method: volume, polynomial, product of the factors or determinant
            if (volume_score) {
                // the sum of the volumes of all subsets without the removed generator
                for (std::size_t q = 0; q < subsets.size(); ++q) {
                    if (std::find(subsets[q].begin(), subsets[q].end(), i) == subsets[q].end()) {
                        double w = dets[q];
                        for (const int64_t j : subsets[q]) {
                            w *= step.adjust[std::size_t(j)];
                        }
                        step.score += w;
                    }
                }
            } else if (method == "VSF") {
                // elementary symmetric polynomials of the factors, weighted by binomials
                for (int64_t k = 1; k <= d; ++k) {
                    if (d - k < m - d) {
                        step.score += aux_elementary(chosen_adjust, std::size_t(k)) *
                                      aux_choose(m - d, d - k);
                    }
                }
            } else if (method == "scalingDet") {
                double product = 1.0;
                for (const double v : *f) {
                    product *= v;
                }
                step.score = product * std::abs(aux_det(aux_columns(G, s)));
            } else {
                step.score = 1.0;
                for (const double v : chosen_adjust) {
                    step.score *= v;
                }
            }
            // 4. the first candidate, or a better one (CORA's scalingDet takes the larger)
            const bool better =
                method == "scalingDet" ? step.score > best.score : step.score < best.score;
            if (best.removed < 0 || best.score == 0.0 || better) {
                best = step;
            }
        }
    }
    return best;
}

/// One removal: the generators without the removed one, the others scaled.
Tensor aux_remove(const Tensor &G, const Step &step) {
    const int64_t m = G.shape()[0];
    const Tensor kept = G.take(priv_complement(m, {step.removed}), -2);
    std::vector<double> factor;
    for (int64_t j = 0; j < m; ++j) {
        if (j != step.removed) {
            factor.push_back(step.adjust[std::size_t(j)]);
        }
    }
    return kept.multiply(Tensor::like(G, factor, {m - 1, 1}));
}


// Steps of the reduction --------------------------------------------------------------------------

/// The generators after `steps` removals, and per generator the one of `start` it still is, -1
/// for a rescaled one.
std::pair<Tensor, std::vector<int64_t>> aux_greedy(const Tensor &start, int64_t steps,
                                                   const std::string &method, int64_t n) {
    Tensor G = start;
    std::vector<int64_t> source(static_cast<std::size_t>(start.size(-2)));
    std::iota(source.begin(), source.end(), int64_t(0));
    for (int64_t s = 0; s < steps; ++s) {
        // the best step among the candidates
        const Step step =
            aux_best_step(aux_host(G), aux_candidates(G, method), method, default_tol(G.dtype()));
        if (step.removed < 0) {
            CORA_FAIL(Error::degenerate_set,
                      "no " + std::to_string(n) + " independent generators to rescale");
        }
        // the generator is removed, a rescaled one is a new factor
        G = aux_remove(G, step);
        for (std::size_t j = 0; j < source.size(); ++j) {
            source[j] = step.adjust[j] != 1.0 ? -1 : source[j];
        }
        source.erase(source.begin() + std::ptrdiff_t(step.removed));
    }
    return {G, source};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce_min_sub are wrong.
void aux_check_inputs(const Tensor &G, const std::string &method, double order) {
    static const char *const known[] = {"minVolume",      "VSF",       "TSF", "shortestGenVol",
                                        "shortestGenTSF", "scalingDet"};
    if (std::none_of(std::begin(known), std::end(known),
                     [&](const char *k) { return method == k; })) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be minVolume, VSF, TSF, shortestGenVol, shortestGenTSF or "
                  "scalingDet, got '" +
                      method + "'");
    }
    if (!(order >= 1.0)) {
        CORA_FAIL(Error::wrong_value, "the order must be at least 1, got " + std::to_string(order));
    }
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
    if (!(G.shape()[0] > G.shape()[1])) {
        CORA_FAIL(Error::wrong_value, std::string("the zonotope must have more generators than "
                                                  "dimensions to remove one"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Zonotope, std::optional<double>> Zonotope::reduce_min_sub(const std::string &method,
                                                                    std::optional<double> order,
                                                                    bool compose_volume) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_, method, order.value_or(1.0));
    }

    // 1. how many generators go: one, or down to the order
    const int64_t steps = aux_step_count(nr_generators(), dim(), order);
    // 2. the generators, each step removes the best one and rescales others
    const auto [G, source] = aux_greedy(G_, steps, method, dim());
    // 3. the zonotope, and its volume where asked
    const Zonotope Zred = priv_source_ids({c_, G}, *this, source);
    const bool with_volume = compose_volume || method == "minVolume" || method == "shortestGenVol";
    return {Zred, with_volume ? std::optional<double>(Zred.volume().item()) : std::nullopt};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
