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
// Last update:   26-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@zonotope/contains_.m
// CORA.cpp: coracpp/zonotope/contains_rounded

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/polytope/private/priv.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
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

/// Z without zero generators, enlarged by the box of radius tol at a distance tol beyond rounding
/// and where Z is not full-dimensional; the tolerance is then in the set, and the tests keep only
/// that of their rounding.
Prepared aux_prepared(const Zonotope &Z, double tol) {
    const Zonotope compacted = aux_compact(Z, tol);
    const int64_t m = compacted.nr_generators();
    if (distance_beyond_rounding(tol) == 0 && m > 0 &&
        compacted.generators().matrix_rank(tol) == Z.dim()) {
        return {compacted, tol};
    }
    // the radius per coordinate, of the size of the center where tol is a distance
    const Tensor &c = compacted.center();
    const Tensor size = distance_beyond_rounding(tol) > 0 ? c.abs() : c.zeros_like();
    const Tensor r = outside_reach(tol, size);
    return {compacted.plus(Interval(r.negative(), r)), rounding_share(tol)};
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

/// Whether the zonotope contains each point of the matrix p (n, N), as flags: by its bounds if
/// it is a box, else by the certificates and the program.
std::vector<double> aux_contains_matrix(const Zonotope &Z, const Tensor &p, double tol) {
    const int64_t N = p.shape().back();
    const Zonotope compacted = aux_compact(Z, tol);
    std::vector<double> flags(N, 1.0);
    if (compacted.nr_generators() == 0) { // a point
        const std::vector<double> c = compacted.center().data(), x = p.data();
        for (int64_t i = 0; i < Z.dim(); ++i) {
            for (int64_t k = 0; k < N; ++k) {
                if (!within_distance(x[i * N + k], c[i], tol)) {
                    flags[k] = 0.0;
                }
            }
        }
        return flags;
    }
    if (priv_is_box(compacted, rounding_share(tol))) { // a box: every point by its bounds
        const Interval box = compacted.interval();
        for (int64_t k = 0; k < N; ++k) {
            if (!box.contains(p.slice(-1, k, k + 1).squeeze(-1), tol).all()) {
                flags[k] = 0.0;
            }
        }
        return flags;
    }
    if (distance_beyond_rounding(tol) > 0) { // a distance: a program per point
        return priv_generators_within(compacted.center(), compacted.generators(), {}, {}, p, tol);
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

/// Z contains the zonotope `inner` up to a distance tol beyond rounding. "approx": the distance is
/// a slack of its program. Else the corners of inner as points; along the facets of the widened Z,
/// which needs no program, where that is the route or the corners are too many.
bool aux_contains_at_distance(const Zonotope &Z, const Zonotope &compacted, const Zonotope &inner,
                              ContainsRoute route, double tol) {
    if (route == ContainsRoute::approx) {
        const std::vector<double> slack = outside_reach(tol, compacted.center().abs()).data();
        return priv_containment_sadraddini_tedrake(priv_host_zonotope(inner),
                                                   priv_host_zonotope(compacted),
                                                   slack) <= 1 + rounding_share(tol);
    }
    const bool facets = route == ContainsRoute::polymax ||
                        (route == ContainsRoute::exact && Z.dim() < 4) ||
                        inner.nr_generators() > Zonotope::kMaxCornerGenerators;
    if (facets) {
        const Prepared outer = aux_prepared(Z, tol);
        return aux_contains_polymax(outer.set, inner, outer.tol);
    }
    const std::vector<double> flags =
        priv_generators_within(compacted.center(), compacted.generators(), {}, {},
                               inner.corners().matrix_transpose(), tol);
    return std::all_of(flags.begin(), flags.end(), [](double f) { return f != 0.0; });
}

/// Whether the zonotope contains the zonotope S by the route.
bool aux_contains_zonotope(const Zonotope &Z, const Zonotope &S, ContainsRoute route, double tol) {
    // 1. sets of the size one: for the solver always, with a tolerance relative to it
    const bool approx = route == ContainsRoute::approx;
    const double k = aux_size_factor(Z, S, approx ? 1.0 : kKeepSize);
    if (k != 1.0) {
        return aux_contains_zonotope(Z * k, S * k, route,
                                     approx && distance_beyond_rounding(tol) == 0 ? tol : tol * k);
    }
    const Zonotope inner = aux_compact(S, tol);
    // 2. a point, a point Z, a box
    if (inner.nr_generators() == 0) {
        return aux_contains_matrix(Z, inner.center().expand_dims(-1), tol)[0] != 0.0;
    }
    const Zonotope compacted = aux_compact(Z, tol);
    if (compacted.nr_generators() == 0 && distance_beyond_rounding(tol) == 0) {
        return false; // a point holds no set
    }
    // a box holds S iff it holds the interval enclosure of S
    if (priv_is_box(compacted, rounding_share(tol))) {
        const Interval box = compacted.interval(), around = inner.interval();
        return box.contains(around.inf(), tol).all() && box.contains(around.sup(), tol).all();
    }
    // 3. at a distance
    if (distance_beyond_rounding(tol) > 0) {
        return aux_contains_at_distance(Z, compacted, inner, route, tol);
    }
    // the sufficient test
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


// Programs at a distance --------------------------------------------------------------------------

/// The generators G (m, n), one per row, as the columns of an n x m matrix on the host.
Rows aux_columns(const Tensor &G, int64_t n) {
    const std::size_t m = std::size_t(G.shape()[0]);
    const std::vector<double> g = G.detach().data();
    Rows M(std::size_t(n), Row(m, 0.0));
    for (std::size_t j = 0; j < m; ++j) {
        for (std::size_t i = 0; i < std::size_t(n); ++i) {
            M[i][j] = g[j * std::size_t(n) + i];
        }
    }
    return M;
}

/// The identity matrix of size m on the host.
Rows aux_identity(std::size_t m) {
    Rows I(m, Row(m, 0.0));
    for (std::size_t i = 0; i < m; ++i) {
        I[i][i] = 1.0;
    }
    return I;
}

/// The offset of the point k of the N points x (n x N, row-major) from the center, and how far
/// each of its coordinates may lie apart at tol.
std::pair<Row, Row> aux_offset(const Row &center, const Row &x, std::size_t k, std::size_t N,
                               double tol) {
    Row offset(center.size()), radius(center.size());
    for (std::size_t i = 0; i < center.size(); ++i) {
        offset[i] = x[i * N + k] - center[i];
        radius[i] = outside_reach(tol, std::abs(x[i * N + k]));
    }
    return {offset, radius};
}

constexpr DType kDouble =
    DType::float64; // NOLINT(backend): the certificates are computed in float64

/// The points that lie clearly inside or outside: those of priv_point_certificates for the set
/// widened by the box of radius tol, with the rows Ae b = be as further coordinates that are not
/// widened. A point so large that rounding allows it more than tol stays open.
std::vector<int8_t> aux_clear_points(const Tensor &c, const Tensor &G, const Rows &Ae,
                                     const Row &be, const Tensor &p, double tol) {
    const std::size_t n = std::size_t(c.numel()), N = std::size_t(p.shape().back());
    const std::size_t m = std::size_t(G.shape()[0]), dim = n + Ae.size();
    const std::vector<double> g = G.detach().data();
    // the generators as rows, (G, A') and (tol I, 0), and the points over the offsets be
    std::vector<double> rows((m + n) * dim, 0.0), center = c.detach().data();
    for (std::size_t j = 0; j < m; ++j) {
        for (std::size_t i = 0; i < dim; ++i) {
            rows[j * dim + i] = i < n ? g[j * n + i] : Ae[i - n][j];
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        rows[(m + i) * dim + i] = tol;
    }
    center.resize(dim, 0.0);
    std::vector<double> x = p.detach().data();
    for (const double b : be) {
        x.insert(x.end(), N, b);
    }
    // the certificates compute in double, whatever the dtype of the set
    const auto k = int64_t(dim);
    const Tensor like = c.detach().to(kDouble);
    std::vector<int8_t> status = priv_point_certificates(
        Zonotope(Tensor::like(like, center, {k}), Tensor::like(like, rows, {int64_t(m + n), k})),
        Tensor::like(like, x, {k, int64_t(N)}), rounding_share(tol));
    for (std::size_t i = 0; i < n * N; ++i) {
        if (outside_reach(tol, std::abs(x[i])) > tol) {
            status[i % N] = -1;
        }
    }
    return status;
}

/// The flags of the points that the certificates leave open, each by the program of the max norm.
void aux_settle_open(const std::vector<int8_t> &clear, const Tensor &c, const Tensor &G,
                     const Rows &Ae, const Row &be, const std::vector<double> &x, double tol,
                     std::vector<double> &flags) {
    // the generators as the columns of M, the factors in [-1, 1]: -1 their lower bound, I b <= 1
    const Rows M = aux_columns(G, c.numel()), upper = aux_identity(std::size_t(G.shape()[0]));
    const std::vector<double> center = c.detach().data();
    for (std::size_t k = 0; k < flags.size(); ++k) {
        if (clear[k] < 0) {
            const auto [offset, radius] = aux_offset(center, x, k, flags.size(), tol);
            flags[k] = priv_within_max_norm(upper, Row(upper.size(), 1.0), Ae, be, M, offset, -1.0,
                                            radius);
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<double> priv_generators_within(const Tensor &c, const Tensor &G, const Rows &Ae,
                                           const Row &be, const Tensor &p, double tol) {
    // 1. the points that a certificate settles
    const std::vector<int8_t> clear = aux_clear_points(c, G, Ae, be, p, tol);
    // 2. their flags
    std::vector<double> flags(clear.begin(), clear.end());
    // 3. the others by a program each
    aux_settle_open(clear, c, G, Ae, be, p.detach().data(), tol, flags);
    // 4. the flags
    return flags;
}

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
