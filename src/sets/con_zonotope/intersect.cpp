// intersect - the intersection of a constrained zonotope with a set
//
// The intersection is exact. For a constrained zonotope, a zonotope and an interval one equality
// per dimension makes the points agree, c + G x = c2 + G2 x2; the factors of both sets stay, each
// with its constraints, and the result has no zero rows and generators (compact). A polytope adds
// its equalities as constraints, and each inequality a'x <= b the constraint a'(c + G x) + s r = m
// with a new factor s, where [m - r, m + r] = [lb, b] and lb bounds a'x below over the set within
// the equalities. The result keeps the new factors. Not a batch for a polytope.
//
// Syntax:
//           cZres = cz.intersect(S);
//           cZres = cz.intersect(Z);
//           cZres = cz.intersect(I);
//           cZres = cz.intersect(P);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           S - constrained zonotope of dimension n
//           Z - zonotope of dimension n
//           I - interval of dimension n
//           P - polytope of dimension n
//
// Outputs:
//           cZres - the intersection as a constrained zonotope
//
// See also: con_intersect, compact, Zonotope::intersect
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper, Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@conZonotope/and_.m
// CORA: contSet/@polytope/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/blocks.h"
#include "sets/con_zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Two constrained zonotopes -----------------------------------------------------------------------

/// Raises if the intersection is refused: the sets must have the same dimension.
void aux_check_inputs(const ConZonotope &cz, const ConZonotope &S) {
    if (S.dim() == cz.dim()) {
        return;
    }
    CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                             std::to_string(cz.dim()) + " and " +
                                             std::to_string(S.dim()));
}

/// The intersection of two sets: the agreement rows of the images c + G x, without zeros.
ConZonotope aux_intersection(const ConZonotope &cz, const ConZonotope &S) {
    return priv_compact(priv_agreement(cz, S, cz.c(), cz.generators()));
}

/// The rows of R (rows, cols) as row-major host values; zero rows give none.
std::vector<double> aux_rows(const Tensor &R) {
    return R.shape()[0] == 0 ? std::vector<double>{} : R.data();
}


// A polytope --------------------------------------------------------------------------------------

/// The set within Ae (c + G x) = be: rows on the factors, below those of the set.
ConZonotope aux_with_equalities(const ConZonotope &cz, const Polytope::Constraints &H) {
    if (H.Ae.shape()[0] == 0) {
        return cz;
    }
    const Polytope rows = Polytope::equalities(
        H.Ae.matmul(cz.generators().matrix_transpose()),
        (H.be.expand_dims(-1) - H.Ae.matmul(cz.c().expand_dims(-1))).squeeze(-1));
    return ConZonotope(cz.c(), cz.generators(), cz.factor_polytope().stack_rows(rows));
}

/// The least value of a'(c + G x) over the box of the factors, each sum from its last term.
double aux_box_minimum(const HostConZonotope &H, const std::vector<double> &a) {
    const auto n = std::size_t(H.n), m = std::size_t(H.m);
    double at_center = 0, reach = 0;
    for (std::size_t k = n; k-- > 0;) {
        at_center = a[k] * H.c[k] + at_center;
    }
    for (std::size_t j = m; j-- > 0;) {
        double along = 0;
        for (std::size_t k = n; k-- > 0;) {
            along = a[k] * H.G[k * m + j] + along;
        }
        reach = std::abs(along) + reach;
    }
    return at_center - reach;
}

/// A lower bound of a'x for each inequality over the set, from the checked program, else from the
/// box of the factors; none if an inequality misses the set.
std::optional<std::vector<double>> aux_lower_bounds(const HostConZonotope &H,
                                                    const std::vector<double> &rows,
                                                    const std::vector<double> &offsets) {
    const auto n = std::size_t(H.n);
    std::vector<double> lower;
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        const std::vector<double> a(rows.begin() + std::ptrdiff_t(i * n),
                                    rows.begin() + std::ptrdiff_t((i + 1) * n));
        const auto range = priv_range(H, a);
        if (!range) {
            return std::nullopt; // no factors satisfy the rows of the set
        }
        const double lb = std::isfinite(range->first) ? range->first : aux_box_minimum(H, a);
        if (offsets[i] < lb) {
            return std::nullopt; // beyond the halfspace
        }
        lower.push_back(std::min(lb, offsets[i]));
    }
    return lower;
}

/// The rows a'(c + G x) + s (lb - b) / 2 = (b + lb) / 2, each with a new factor s in [-1, 1] that
/// scales no generator.
ConZonotope aux_with_cuts(const ConZonotope &cz, const Polytope::Constraints &H,
                          const std::vector<double> &offsets, const std::vector<double> &lower) {
    const auto q = int64_t(offsets.size());
    std::vector<double> slopes(std::size_t(q * q), 0.0), middles;
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        slopes[i * std::size_t(q) + i] = 0.5 * (lower[i] - offsets[i]);
        middles.push_back(0.5 * (offsets[i] + lower[i]));
    }
    const Polytope rows = Polytope::equalities(
        Tensor::concat(
            {H.A.matmul(cz.generators().matrix_transpose()), Tensor::like(cz.c(), slopes, {q, q})},
            -1),
        Tensor::like(cz.c(), middles, {q}) - H.A.matmul(cz.c().expand_dims(-1)).squeeze(-1));
    const Tensor G =
        Tensor::concat({cz.generators(), zeros_block(cz.generators(), q, cz.dim())}, -2);
    const Polytope &F = cz.factor_polytope();
    return ConZonotope(cz.c(), G, F.lift(F.dim() + q).stack_rows(rows));
}

/// The intersection with {x | A x <= b, Ae x = be}: the equalities as constraints, then each
/// inequality with a factor of its own, its bounds taken over the set within the equalities.
ConZonotope aux_intersection(const ConZonotope &cz, const Polytope &P) {
    const Polytope::Constraints H = P.constraints();
    const ConZonotope E = aux_with_equalities(cz, H);
    if (H.A.shape()[0] == 0) {
        return E;
    }
    const std::vector<double> offsets = aux_rows(H.b);
    const auto lower = aux_lower_bounds(priv_host_con_zonotope(E), aux_rows(H.A), offsets);
    if (!lower) {
        return ConZonotope::empty(cz.dim());
    }
    return aux_with_cuts(E, H, offsets, *lower);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::intersect are wrong.
void aux_check_inputs(const ConZonotope &self, const Polytope &P, const Tensor &c) {
    priv_check_polytope(self, P, c, "with a polytope, a single set, not a batch");
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::intersect(const ConZonotope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the intersection
    return with_shape_of(aux_intersection(*this, S), *this);
}

// a zonotope and an interval enter as constrained zonotopes without constraints
ConZonotope ConZonotope::intersect(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, ConZonotope(Z));
    }

    // 1. a zonotope is a set without constraints
    const ConZonotope S(Z);
    // 2. the intersection
    return with_shape_of(aux_intersection(*this, S), *this);
}

ConZonotope ConZonotope::intersect(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, ConZonotope(I));
    }

    // 1. an interval is a set without constraints
    const ConZonotope S(I);
    // 2. the intersection
    return with_shape_of(aux_intersection(*this, S), *this);
}

// a polytope: one set of its dimension
ConZonotope ConZonotope::intersect(const Polytope &P) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, P, c_);
    }

    // 1. the intersection
    return with_shape_of(aux_intersection(*this, P), *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
