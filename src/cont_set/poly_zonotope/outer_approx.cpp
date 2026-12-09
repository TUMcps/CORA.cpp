// outer_approx - a polynomial zonotope with its small generators replaced by an interval
//
// The candidates are the dependent generators that have a positive exponent in a factor outside
// ids, and all independent generators. They are ordered by the sum of their magnitudes, the
// shortest first (equals stay in order), where a generator whose exponents are all even counts
// half, since its monomial lies in [0, 1]. They are taken in this order while, in every coordinate,
// the running sum of the magnitudes stays within tol times the largest magnitude of that
// coordinate. The dependent generators taken leave the set, the independent ones taken stay. The
// interval has the radius of the sum of the magnitudes of all taken generators in every coordinate,
// added from the last generator to the first, and is appended to the independent generators as one
// generator per coordinate.
//
// Syntax:
//           S = pZ.outer_approx(tol, ids);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           tol - the size below which generators are boxed, relative to the largest magnitude per
//             coordinate, nonnegative (Error::wrong_value otherwise)
//           ids - the identifiers of the factors that stay: a dependent generator that depends on
//             these factors alone is no candidate
//
// Outputs:
//           S - a polynomial zonotope that contains the set, with the dependent generators that
//             were not taken and the independent generators (q + n, n)
//
// See also: reduce, restructure

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/outerApprox.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Sums --------------------------------------------------------------------------------------------

/// The sum of the entries of every row of A (r, n), added from the last entry to the first.
Tensor aux_row_sums(const Tensor &A) {
    Tensor sum = A.slice(-1, 0, 1).zeros_like();
    for (int64_t k = A.shape()[1]; k-- > 0;) {
        sum = A.slice(-1, k, k + 1) + sum;
    }
    return sum.squeeze(-1);
}

/// The sum of the rows of A (r, n), added from the last row to the first.
Tensor aux_column_sums(const Tensor &A) {
    Tensor sum = A.zeros_like({A.shape()[1]});
    for (int64_t r = A.shape()[0]; r-- > 0;) {
        sum = A.slice(-2, r, r + 1).squeeze(-2) + sum;
    }
    return sum;
}


// The steps ---------------------------------------------------------------------------------------

/// The candidates among the dependent generators: those with a factor outside ids (the independent
/// generators are candidates as well).
std::vector<int64_t> aux_candidates(const std::vector<int64_t> &id, const Exponents &E,
                                    const std::vector<int64_t> &ids, int64_t h) {
    std::vector<bool> kept(id.size(), false);
    for (const int64_t i : ids) {
        const int64_t at = priv_find_id(id, i);
        if (at >= 0) {
            kept[std::size_t(at)] = true;
        }
    }
    std::vector<int64_t> dependent;
    for (int64_t i = 0; i < h; ++i) {
        for (std::size_t k = 0; k < id.size(); ++k) {
            if (!kept[k] && E[std::size_t(i)][k] > 0) {
                dependent.push_back(i);
                break;
            }
        }
    }
    return dependent;
}

/// The candidate generators, the dependent ones then the independent ones, the even ones halved:
/// their monomial lies in [0, 1].
Tensor aux_halved(const Tensor &G, const Tensor &GI, const Exponents &E,
                  const std::vector<int64_t> &dependent) {
    std::vector<double> halve;
    for (const int64_t i : dependent) {
        const std::vector<int> &col = E[std::size_t(i)];
        const bool even = std::all_of(col.begin(), col.end(), [](int e) { return e % 2 == 0; });
        halve.push_back(even ? 0.5 : 1.0);
    }
    const auto nd = int64_t(dependent.size());
    const Tensor scaled = priv_rows(G, dependent).multiply(Tensor::like(G, halve, {nd, 1}));
    return Tensor::concat({scaled, GI}, -2);
}

/// The candidates by the sum of their magnitudes, shortest first, the order of equals kept.
std::vector<int64_t> aux_order(const Tensor &GGI) {
    const int64_t total = GGI.shape()[0];
    const std::vector<double> size = aux_row_sums(GGI.abs()).data();
    std::vector<int64_t> order(static_cast<std::size_t>(total));
    std::iota(order.begin(), order.end(), int64_t(0));
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return size[std::size_t(a)] != size[std::size_t(b)]
                   ? size[std::size_t(a)] < size[std::size_t(b)]
                   : a < b;
    });
    return order;
}

/// The number of candidates taken: the threshold per coordinate is tol times the largest magnitude,
/// and the scan takes while the running sum stays within it.
int64_t aux_scan_count(const Tensor &GGI, const std::vector<int64_t> &order, int64_t n,
                       double tol) {
    const int64_t total = GGI.shape()[0];
    std::vector<double> abs_all = GGI.abs().data(), threshold(std::size_t(n), 0.0),
                        running(std::size_t(n), 0.0);
    for (int64_t j = 0; j < total; ++j) {
        for (int64_t k = 0; k < n; ++k) {
            threshold[std::size_t(k)] =
                std::max(threshold[std::size_t(k)], abs_all[std::size_t(j * n + k)]);
        }
    }
    for (double &t : threshold) {
        t *= tol;
    }
    // take the candidates in order while their sum stays within the threshold
    int64_t count = 0;
    for (; count < total; ++count) {
        const int64_t j = order[std::size_t(count)];
        bool within = true;
        for (int64_t k = 0; k < n; ++k) {
            within = within && abs_all[std::size_t(j * n + k)] + running[std::size_t(k)] <=
                                   threshold[std::size_t(k)];
        }
        if (!within) {
            break;
        }
        for (int64_t k = 0; k < n; ++k) {
            running[std::size_t(k)] = abs_all[std::size_t(j * n + k)] + running[std::size_t(k)];
        }
    }
    return count;
}

/// The generators that were taken, per kind: the dependent ones leave, all of them go into the
/// interval.
struct Taken {
    std::vector<bool> removed, taken;
};

/// Which dependent and which independent generators the first `count` of the order are.
Taken aux_taken(const std::vector<int64_t> &order, int64_t count,
                const std::vector<int64_t> &dependent, int64_t h, int64_t q) {
    const auto nd = int64_t(dependent.size());
    Taken t{std::vector<bool>(std::size_t(h), false), std::vector<bool>(std::size_t(q), false)};
    for (int64_t r = 0; r < count; ++r) {
        const int64_t j = order[std::size_t(r)];
        if (j < nd) {
            t.removed[std::size_t(dependent[std::size_t(j)])] = true;
        } else {
            t.taken[std::size_t(j - nd)] = true;
        }
    }
    return t;
}

/// The radius of the interval: the removed magnitudes plus the taken ones, each from the last row.
Tensor aux_box_radius(const Tensor &G, const Tensor &GI, const Taken &t) {
    std::vector<double> mask_g, mask_gi;
    for (const bool r : t.removed) {
        mask_g.push_back(r ? 1.0 : 0.0);
    }
    for (const bool x : t.taken) {
        mask_gi.push_back(x ? 1.0 : 0.0);
    }
    const Tensor mg = Tensor::like(G, mask_g, {int64_t(t.removed.size()), 1});
    const Tensor mgi = Tensor::like(G, mask_gi, {int64_t(t.taken.size()), 1});
    return aux_column_sums(G.abs().multiply(mg)) + aux_column_sums(GI.abs().multiply(mgi));
}

/// The dependent generators that were not removed.
std::vector<int64_t> aux_staying(const std::vector<bool> &removed) {
    std::vector<int64_t> stay;
    for (std::size_t i = 0; i < removed.size(); ++i) {
        if (!removed[i]) {
            stay.push_back(int64_t(i));
        }
    }
    return stay;
}

/// The exponent columns j of E.
Exponents aux_columns(const Exponents &E, const std::vector<int64_t> &columns) {
    Exponents out;
    for (const int64_t j : columns) {
        out.push_back(E[std::size_t(j)]);
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::outer_approx are wrong.
void aux_check_inputs(double tol) {
    if (!(tol >= 0.0 && !std::isnan(tol))) {
        CORA_FAIL(Error::wrong_value, std::string("outer_approx: tol must be nonnegative"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::outer_approx(double tol, const std::vector<int64_t> &ids) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol);
    }

    // 1. the dependent candidates: the generators with a factor outside ids
    const std::vector<int64_t> dependent = aux_candidates(id_, E_, ids, num_dependent());
    // 2. all candidates, the independent ones last
    const Tensor GGI = aux_halved(G_, GI_, E_, dependent);
    // 3. the shortest first
    const std::vector<int64_t> order = aux_order(GGI);
    // 4. how many are taken while their sum stays within the threshold
    const int64_t count = aux_scan_count(GGI, order, dim(), tol);
    // 5. which generators are taken
    const Taken taken = aux_taken(order, count, dependent, num_dependent(), GI_.shape()[0]);
    // 6. the interval enclosure of the taken generators
    const Tensor radius = aux_box_radius(G_, GI_, taken);
    // 7. the dependent generators that stay
    const std::vector<int64_t> stay = aux_staying(taken.removed);
    // 8. the interval is added as the diagonal of the independent block
    return {c_,
            priv_rows(G_, stay),
            Tensor::concat({GI_, radius.expand_dims(-1).diag()}, -2),
            aux_columns(E_, stay),
            id_,
            detail::Verbatim{}};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
