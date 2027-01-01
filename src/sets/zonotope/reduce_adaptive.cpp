// reduce_adaptive - fewer generators, as many as the allowed distance to the box leaves
//
// The generators are ranked by Girard's metric ||g||_1 - ||g||_inf (zero on an axis-aligned one,
// ties in index order). Those with metric 0 are boxed, then as many more as keep twice the norm of
// the box of the cumulated entries (each generator without its largest entry) within twice
// diag_percent times the norm of the box of Z. The others stay in their order; the result has them,
// then one diagonal generator per dimension for the box. Sums add from the last term to the first.
// The cumulated box only grows, so the ranking is produced (lazy_rank.h) only as far as the bound
// stays within the allowed distance.
//
// Syntax:
//           Zred = Z.reduce_adaptive(diag_percent);
//           auto [Zred, error, reduced] = Z.reduce_adaptive_report(diag_percent);
//
// Inputs:
//           Z - a zonotope of dimension n
//           diag_percent - the share of the norm of the box that the Hausdorff distance may reach
//
// Outputs:
//           Zred - a zonotope that contains Z
//           error - twice the norm of the cumulated box, a bound of the Hausdorff distance of the
//             two sets
//           reduced - the indices of the generators that became the box, 0-based
//
// Guarantee: outer
//
// See also: reduce
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.
//    [2] A.-K. Kopetzki, B. Schurmann, M. Althoff. "Methods for order reduction of zonotopes", CDC
//        2017.
//    [3] C. Combastel. "A state bounding observer based on zonotopes", ECC 2003.
//    [4] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.
//    [5] M. Wetzlinger, A. Kulmburg, M. Althoff. "Adaptive parameter tuning for reachability
//        analysis of nonlinear systems", HSCC 2021.
//    [6] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonotope/reduce.m
// CORA: contSet/@zonotope/private/priv_reduceAdaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/lazy_rank.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Sums and norms ----------------------------------------------------------------------------------

/// The Euclidean norm of the magnitudes, rounded to nearest (sqrt of the sum of squares). Each
/// square is rounded before it is added (this file is compiled without fused multiply-add).
double aux_norm(const std::vector<double> &v) {
    double sum = 0;
    for (std::size_t i = v.size(); i-- > 0;) {
        sum = std::abs(v[i]) * std::abs(v[i]) + sum;
    }
    return std::sqrt(sum);
}


// The generators ----------------------------------------------------------------------------------

/// The generators as they are stored: entry i of generator j is at j n + i (the generator rows).
struct Gens {
    const std::vector<double> &g;
    int64_t n, h;

    /// The magnitude of entry i of generator j.
    double mag(int64_t i, int64_t j) const { return std::abs(g[std::size_t(j * n + i)]); }
};

/// The box (row sums), and Girard's metric (column sums less the largest entry) of the generators.
struct Sums {
    std::vector<double> box, metric, largest;
};

/// The box and the column sums and largest entries of the metric, in one pass.
Sums aux_sums(const Gens &gens) {
    const int64_t n = gens.n, h = gens.h;
    Sums s{std::vector<double>(static_cast<std::size_t>(n)),
           std::vector<double>(static_cast<std::size_t>(h), 0.0),
           std::vector<double>(static_cast<std::size_t>(h), 0.0)};
    for (int64_t i = n; i-- > 0;) {
        double sum = 0;
        for (int64_t j = h; j-- > 0;) {
            const double x = gens.mag(i, j);
            sum = x + sum;
            s.metric[std::size_t(j)] = x + s.metric[std::size_t(j)];
            s.largest[std::size_t(j)] = std::max(s.largest[std::size_t(j)], x);
        }
        s.box[std::size_t(i)] = sum;
    }
    return s;
}

/// The generators with metric 0 are boxed, the others are ranked (stable, smallest first).
struct Split {
    std::vector<char> boxed;
    std::vector<LazyRank::Entry> rest;
};

/// The split of the generators by their metric.
Split aux_split(const Sums &sums, int64_t h) {
    Split sp{std::vector<char>(static_cast<std::size_t>(h), 0), {}};
    sp.rest.reserve(static_cast<std::size_t>(h));
    for (int64_t j = 0; j < h; ++j) {
        const double m = sums.metric[std::size_t(j)] - sums.largest[std::size_t(j)];
        if (m <= 0) {
            sp.boxed[std::size_t(j)] = 1;
        } else {
            sp.rest.emplace_back(m, std::size_t(j));
        }
    }
    return sp;
}

/// Boxes the longest prefix of the ranked rest within the allowed distance (the bound only grows).
/// Returns twice the norm of the cumulated box, a bound of the distance.
double aux_box_prefix(const Gens &gens, Split &sp, double d_h_max) {
    const int64_t n = gens.n;
    LazyRank rank(std::move(sp.rest));
    std::vector<double> cumulated(static_cast<std::size_t>(n), 0.0),
        col(static_cast<std::size_t>(n));
    double error = 0.0;
    while (!rank.empty()) {
        const std::size_t j = rank.peek().second;
        // the first of the largest entries drops out
        std::size_t top = 0;
        for (std::size_t i = 0; i < col.size(); ++i) {
            col[i] = gens.mag(int64_t(i), int64_t(j));
            if (col[top] < col[i]) {
                top = i;
            }
        }
        for (std::size_t i = 0; i < col.size(); ++i) {
            if (i != top) {
                cumulated[i] = cumulated[i] + col[i];
            }
        }
        const double reach = 2 * aux_norm(cumulated);
        if (!(reach <= d_h_max)) {
            break;
        }
        error = reach;
        sp.boxed[j] = 1;
        rank.pop();
    }
    return error;
}

/// The indices of the boxed generators.
std::vector<int64_t> aux_indices(const std::vector<char> &boxed) {
    std::vector<int64_t> indices;
    for (std::size_t j = 0; j < boxed.size(); ++j) {
        if (boxed[j]) {
            indices.push_back(int64_t(j));
        }
    }
    return indices;
}

/// The kept generators in index order, then one diagonal generator per dimension for the box of the
/// boxed ones.
Zonotope aux_reduced(const Tensor &c, const Gens &gens, const std::vector<char> &boxed) {
    const int64_t n = gens.n, h = gens.h;
    std::vector<int64_t> kept;
    kept.reserve(static_cast<std::size_t>(h));
    for (int64_t j = 0; j < h; ++j) {
        if (!boxed[std::size_t(j)]) {
            kept.push_back(j);
        }
    }
    const int64_t q = static_cast<int64_t>(kept.size());
    // the rows (q + n, n): the kept generators, then one box row per dimension
    std::vector<double> out(static_cast<std::size_t>(n * (q + n)), 0.0);
    for (int64_t l = 0; l < q; ++l) {
        for (int64_t i = 0; i < n; ++i) {
            out[std::size_t(l * n + i)] = gens.g[std::size_t(kept[std::size_t(l)] * n + i)];
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        double sum = 0;
        for (int64_t j = h; j-- > 0;) {
            if (boxed[std::size_t(j)]) {
                sum = gens.mag(i, j) + sum;
            }
        }
        out[std::size_t((q + i) * n + i)] = sum;
    }
    return {c, Tensor::like(c, out, {q + n, n})};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce_adaptive are wrong.
void aux_check_inputs(double diag_percent, const Tensor &c, const Tensor &G) {
    if (!(diag_percent >= 0 && diag_percent < 1e300)) {
        CORA_FAIL(Error::wrong_value, "diag_percent must be nonnegative and finite, got " +
                                          std::to_string(diag_percent));
    }
    if (!(c.ndim() == 1 && G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("a batch of zonotopes is not supported"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The reduction -----------------------------------------------------------------------------------

AdaptiveReduction Zonotope::reduce_adaptive_report(double diag_percent) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(diag_percent, c_, G_);
    }

    // 1. the generators as numbers
    const std::vector<double> g = G_.data();
    // 2. the generators with their dimensions
    const Gens gens{g, dim(), nr_generators()};
    // 3. their box and Girard's metric
    const Sums sums = aux_sums(gens);
    // 4. the allowed Hausdorff distance: the share of the norm of the box of Z
    const double d_h_max = (diag_percent * 2) * aux_norm(sums.box);
    // 5. the generators with metric 0 are boxed
    Split split = aux_split(sums, gens.h);
    // 6. then the longest prefix of the ranked rest
    const double error = aux_box_prefix(gens, split, d_h_max);
    // 7. the kept generators, then the box of the reduced ones, and which these are
    const Zonotope S = aux_reduced(c_, gens, split.boxed);
    return {with_shape_of(priv_copied_ids(S, *this, S.nr_generators() - gens.n), *this), error,
            aux_indices(split.boxed)};
}

Zonotope Zonotope::reduce_adaptive(double diag_percent) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(diag_percent, c_, G_);
    }

    // 1. the zonotope of the report
    return reduce_adaptive_report(diag_percent).zonotope;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
