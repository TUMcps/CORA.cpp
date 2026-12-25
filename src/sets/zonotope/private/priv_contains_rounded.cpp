// priv_contains_rounded - zonotope containment on the routes without a theorem
//
// The routes of Zonotope::contains in rounded arithmetic: points by certificates and the linear
// program of the zonotope norm (priv_contains_points), sets by their vertices ("exact:venum"), by
// support values along rounded facet normals, or by the sufficient test of Sadraddini and Tedrake
// ("approx"), up to tol; a zonotope that is not full-dimensional is enlarged by tol. No true here
// is a proof; the exact tests at tolerance 0 are priv_contains_facets.
//
// Syntax:
//           flags = priv_contains_points_rounded(Z, p, tol);
//           res = priv_contains_set_rounded(Z, S, route, tol);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           p - points as columns (n, N)
//           S - a zonotope of dimension n
//           route - by the vertices of S, the facets of Z, the sufficient test or the dimension
//           tol - how far a point or a set may lie outside, and how flat Z may be; counted once: in
//             the norm of a full-dimensional Z, as a margin in every coordinate around a flat one
//
// Outputs:
//           flags - 1 where the point is taken to lie in Z, else 0
//           res - whether S is taken to lie in Z
//
// See also: Zonotope::contains, priv_contains_points
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.
//    [2] A. Kulmburg, I. Brkan, M. Althoff. "Search-based and stochastic solutions to the zonotope
//        and ellipsotope containment problems", ECC 2024.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@zonotope/contains_.m
// CORA.cpp: coracpp/zonotope/contains_rounded

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The sets as the tests need them -----------------------------------------------------------------

/// The zonotope without the generators that are zero up to tol, or up to the default tolerance if
/// that is smaller.
Zonotope aux_compact(const Zonotope &Z, double tol) {
    return Z.compact("zeros", std::min(tol, default_tol(Z.center().dtype())));
}

/// A zonotope as the containment tests need it, and the tolerance that is left for them.
struct Prepared {
    Zonotope set;
    double tol;
};

/// Z without zero generators. One that is not full-dimensional is enlarged by tol in every
/// coordinate; the tolerance is then in the set, and the tests keep at most the default one, for
/// their rounding.
Prepared aux_prepared(const Zonotope &Z, double tol) {
    const Zonotope compacted = aux_compact(Z, tol);
    const int64_t m = compacted.nr_generators();
    if (m > 0 && compacted.generators().matrix_rank(tol) == Z.dim()) {
        return {compacted, tol};
    }
    const Tensor &c = compacted.center();
    const Tensor r = c.full_like(c.shape(), tol);
    return {compacted.plus(Interval(r.negative(), r)), std::min(tol, default_tol(c.dtype()))};
}

/// Generators of the size one up to this factor stay for the exact methods: beyond it, the products
/// of a facet normal or a singular value could overflow or vanish.
constexpr double kKeepSize = 0x1p64;

/// The power of two that brings the largest generator entry of the sets to the size one, if it is
/// outside [1 / keep, keep]; else 1. Sets, points and tol times this number give the same answer.
double aux_size_factor(const Zonotope &Z, const Zonotope &S, double keep = kKeepSize) {
    double largest = 0;
    for (const Zonotope *set : {&Z, &S}) {
        for (const double g : set->generators().detach().data()) {
            largest = std::max(largest, std::abs(g));
        }
    }
    if (!(largest > 0) || !std::isfinite(largest) || (largest <= keep && largest >= 1.0 / keep)) {
        return 1.0;
    }
    const double factor = std::ldexp(1.0, std::min(1023, -std::ilogb(largest)));
    // the centers must not overflow, nor lose digits
    for (const Zonotope *set : {&Z, &S}) {
        for (const double c : set->center().detach().data()) {
            if (!std::isfinite(c * factor) || (c * factor) / factor != c) {
                return 1.0;
            }
        }
    }
    return factor;
}

/// Whether the zonotope contains each point of the matrix p (n, N), as flags; `exact` picks the
/// program.
std::vector<double> aux_contains_matrix(const Zonotope &Z, const Tensor &p, double tol) {
    const int64_t N = p.shape().back();
    const Zonotope compacted = aux_compact(Z, tol);
    std::vector<double> flags(N, 1.0);
    if (compacted.nr_generators() == 0) { // a point
        const std::vector<double> c = compacted.center().data(), x = p.data();
        for (int64_t i = 0; i < Z.dim(); ++i) {
            for (int64_t k = 0; k < N; ++k) {
                if (!within_tol(x[i * N + k], c[i], tol)) {
                    flags[k] = 0.0;
                }
            }
        }
        return flags;
    }
    if (priv_is_box(compacted, tol)) { // a box: every point by its bounds
        const Interval box = compacted.interval();
        for (int64_t k = 0; k < N; ++k) {
            if (!box.contains(p.slice(-1, k, k + 1).squeeze(-1), tol).all()) {
                flags[k] = 0.0;
            }
        }
        return flags;
    }
    const Prepared P = aux_prepared(Z, tol);
    return priv_contains_points(P.set, p, P.tol);
}


// Sets --------------------------------------------------------------------------------------------

/// Whether the support of S along each halfspace C x <= d of Z is at most d: one matrix product,
/// fast for many generators in low dimension.
bool aux_contains_polymax(const Zonotope &Z, const Zonotope &S, double tol) {
    const auto [C, d] = priv_zonotope_halfspaces(Z);
    // layout: the product with columns
    const Tensor support = C.matmul(S.center().expand_dims(-1)) +
                           C.matmul(S.generators().matrix_transpose()).abs_sum();
    const std::vector<double> b = d.data(), b_ = support.data();
    for (size_t i = 0; i < b.size(); ++i) {
        if (b_[i] > b[i] && !within_tol(b[i], b_[i], tol)) {
            return false;
        }
    }
    return true;
}

/// Whether the zonotope contains the zonotope S by the route.
bool aux_contains_zonotope(const Zonotope &Z, const Zonotope &S, ContainsRoute route, double tol) {
    // 1. sets of the size one: for the solver always, with a tolerance relative to it
    const bool approx = route == ContainsRoute::approx;
    const double k = aux_size_factor(Z, S, approx ? 1.0 : kKeepSize);
    if (k != 1.0) {
        return aux_contains_zonotope(Z * k, S * k, route, approx ? tol : tol * k);
    }
    const Zonotope inner = aux_compact(S, tol);
    // 2. a point, a point Z, a box
    if (inner.nr_generators() == 0) {
        return aux_contains_matrix(Z, inner.center().expand_dims(-1), tol)[0] != 0.0;
    }
    const Zonotope compacted = aux_compact(Z, tol);
    if (compacted.nr_generators() == 0) {
        return false; // a point holds no set
    }
    if (priv_is_box(compacted, tol)) { // a box holds S iff it holds the interval enclosure of S
        const Interval box = compacted.interval(), around = inner.interval();
        return box.contains(around.inf(), tol).all() && box.contains(around.sup(), tol).all();
    }
    // 3. the sufficient test
    const Prepared outer = aux_prepared(Z, tol);
    if (approx) {
        return priv_containment_sadraddini_tedrake(priv_host_zonotope(inner),
                                                   priv_host_zonotope(outer.set)) <= 1 + outer.tol;
    }
    // 4. the exact methods: "exact" is the vertex search from dimension 4 on
    const bool polymax =
        route == ContainsRoute::polymax || (route == ContainsRoute::exact && Z.dim() < 4);
    if (polymax) {
        return aux_contains_polymax(outer.set, inner, outer.tol);
    }
    return priv_containment_vertex_enumeration(priv_host_zonotope(inner),
                                               priv_host_zonotope(outer.set), outer.tol);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<double> priv_contains_points_rounded(const Zonotope &Z, const Tensor &p, double tol) {
    // 1. the points tested in the size one if the set is of another size
    const double k = aux_size_factor(Z, Z);
    // 2. the flags
    return k == 1.0 ? aux_contains_matrix(Z, p, tol) : aux_contains_matrix(Z * k, p * k, tol * k);
}

bool priv_contains_set_rounded(const Zonotope &Z, const Zonotope &S, ContainsRoute route,
                               double tol) {
    // 1. by the route
    return aux_contains_zonotope(Z, S, route, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
