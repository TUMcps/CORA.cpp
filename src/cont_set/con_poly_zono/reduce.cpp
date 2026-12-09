// reduce - a constrained polynomial zonotope of fewer generators that contains the set
//
// The set is compacted first. If it has at most order * n generators in the two blocks it is
// returned. Otherwise the generators of both blocks are ranked by Girard's measure ||g||_1 -
// ||g||_inf, the larger first, ties in order. The (order - 1) n best stay, each block in its own
// ranking, and the rest becomes an interval of n independent generators, the sums of |g| over the
// dropped ones. The constraint stays.
//
// Syntax:
//           S = cPZ.reduce();
//           S = cPZ.reduce(order);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           order - the zonotope order, at least 1 (Error::wrong_value otherwise); optional,
//             default 1
//
// Outputs:
//           S - a constrained polynomial zonotope that contains the set
//
// See also: compact

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Girard's metric of each row of the (r, n) host matrix g: sum |g| (from the last entry) minus
/// max |g| (nested from the last).
std::vector<double> aux_metric(const std::vector<double> &g, int64_t r, int64_t n) {
    std::vector<double> out(static_cast<std::size_t>(r));
    for (int64_t l = 0; l < r; ++l) {
        double s = 0, m = n == 0 ? 0.0 : std::abs(g[std::size_t(l * n + n - 1)]);
        for (int64_t i = n; i-- > 0;) {
            s = std::abs(g[std::size_t(l * n + i)]) + s;
        }
        for (int64_t i = n - 1; i-- > 0;) {
            const double a = std::abs(g[std::size_t(l * n + i)]);
            m = a <= m ? m : (m < a ? a : a + m);
        }
        out[std::size_t(l)] = s - m;
    }
    return out;
}

/// The indices 0..r-1 by decreasing metric, ties in order.
std::vector<int64_t> aux_rank(const std::vector<double> &metric) {
    std::vector<int64_t> order(metric.size());
    std::iota(order.begin(), order.end(), int64_t(0));
    // ties by the index, so the order is the stable one
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        const double x = metric[std::size_t(a)], y = metric[std::size_t(b)];
        return !(x <= y) || (x <= y && y <= x && a < b);
    });
    return order;
}

/// The sums of |g_l| over the dropped rows l of g (r, n), each from the last row.
std::vector<double> aux_radius(const std::vector<double> &g, const std::vector<int64_t> &dropped,
                               int64_t n) {
    std::vector<double> out(static_cast<std::size_t>(n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        for (std::size_t t = dropped.size(); t-- > 0;) {
            out[std::size_t(i)] =
                std::abs(g[std::size_t(dropped[t] * n + i)]) + out[std::size_t(i)];
        }
    }
    return out;
}


// Kept and dropped generators ---------------------------------------------------------------------

/// The generators that stay and those that are dropped: the dependent ones and the independent
/// ones, each as the indices of its block.
struct Kept {
    std::vector<int64_t> keep_d, drop_d, keep_i, drop_i;
};

/// Whether the set has at most `order` times its dimension generators, so it is not reduced.
bool aux_within_order(const ConPolyZono &X, int order) {
    const int64_t h = X.generators().shape()[0], q = X.independent_generators().shape()[0];
    return int64_t(order) * X.dim() >= h + q;
}

/// The generators that stay: the (order - 1) n best by Girard's metric over both blocks, ranked
/// jointly to see how many are dependent, then each block ranked by itself.
Kept aux_kept_generators(const ConPolyZono &X, int order) {
    const int64_t n = X.dim(), h = X.generators().shape()[0],
                  q = X.independent_generators().shape()[0];
    const int64_t K = (int64_t(order) - 1) * n;
    const std::vector<double> g = X.generators().data(), gi = X.independent_generators().data();
    // the joint ranking: how many dependent generators are among the K first
    std::vector<double> both = g;
    both.insert(both.end(), gi.begin(), gi.end());
    const std::vector<int64_t> joint = aux_rank(aux_metric(both, h + q, n));
    int64_t d = 0;
    for (int64_t t = 0; t < std::min(K, h + q); ++t) {
        d += joint[std::size_t(t)] < h ? 1 : 0;
    }
    // each block ranked by itself: its first d (K - d) stay, in that order
    const std::vector<int64_t> rd = aux_rank(aux_metric(g, h, n)),
                               ri = aux_rank(aux_metric(gi, q, n));
    const int64_t kd = std::min(d, h), ki = std::min(K - d, q);
    return {{rd.begin(), rd.begin() + kd},
            {rd.begin() + kd, rd.end()},
            {ri.begin(), ri.begin() + ki},
            {ri.begin() + ki, ri.end()}};
}

/// The radii of the interval enclosure of the dropped generators: the row sums of both blocks
/// added.
std::vector<double> aux_dropped_box(const ConPolyZono &X, const Kept &kept) {
    const int64_t n = X.dim();
    const std::vector<double> r1 = aux_radius(X.generators().data(), kept.drop_d, n),
                              r2 = aux_radius(X.independent_generators().data(), kept.drop_i, n);
    std::vector<double> r(static_cast<std::size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        r[std::size_t(i)] = r1[std::size_t(i)] + r2[std::size_t(i)];
    }
    return r;
}

/// The polynomial zonotope of the kept generators, with the interval enclosure of radii r as
/// independent generators.
PolyZonotope aux_reduced_zonotope(const ConPolyZono &X, const Kept &kept,
                                  const std::vector<double> &r) {
    Exponents E;
    for (const int64_t l : kept.keep_d) {
        E.push_back(X.exponents()[std::size_t(l)]);
    }
    const Tensor GI = Tensor::concat({X.independent_generators().take(kept.keep_i, 0),
                                      Tensor::like(X.c(), r, {X.dim(), 1}).diag()},
                                     0);
    return PolyZonotope(X.c(), X.generators().take(kept.keep_d, 0), GI, std::move(E), X.ids(),
                        detail::Verbatim{});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::reduce are wrong.
void aux_check_inputs(int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value, std::string("reduce: the order must be at least 1"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono ConPolyZono::reduce(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(order);
    }

    // 1. the compact set
    const ConPolyZono X = compact();
    // 2. few generators: nothing to reduce
    if (aux_within_order(X, order)) {
        return X;
    }
    // 3. the generators that stay and those that are dropped
    const Kept kept = aux_kept_generators(X, order);
    // 4. the interval enclosure of the dropped generators
    const std::vector<double> r = aux_dropped_box(X, kept);
    // 5. the reduced set: the kept generators and the interval, the same constraints
    return {aux_reduced_zonotope(X, kept, r), X.cons_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
