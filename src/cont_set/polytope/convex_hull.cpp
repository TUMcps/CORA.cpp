// convex_hull - the convex hull of a polytope and a polytope, an interval or a point
//
// The hull is exact. In one dimension it is the least and the greatest value. The vertices of a
// halfspace polytope are found by enumeration (a bounded set). The hull with the empty set is the
// other set (docs/cora-differences.md), the hull with R^n is R^n. Not a batch.
//
// Syntax:
//           Pres = P.convex_hull(P2);
//           Pres = P.convex_hull(I);
//           Pres = P.convex_hull(p);
//
// Inputs:
//           P - polytope of dimension n, bounded unless n = 1
//           P2 - polytope of dimension n, bounded unless n = 1
//           I - interval of dimension n, bounded unless n = 1
//           p - point (n)
//
// Outputs:
//           Pres - the vertex polytope of the extreme vertices of both sets, in their order
//
// See also: enclose, Polytope::compact

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@polytope/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The second operand ------------------------------------------------------------------------------

/// The corners of the interval (n) as points: its sign patterns of lower and upper bounds.
Rows aux_corners(const Interval &I) {
    const int64_t n = I.dim();
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    for (int64_t i = 0; i < n; ++i) {
        if (std::isinf(lo[std::size_t(i)]) || std::isinf(hi[std::size_t(i)])) {
            CORA_FAIL(Error::not_supported, "convex_hull: the interval is unbounded");
        }
    }
    Rows corners;
    for (int64_t k = 0; k < (int64_t{1} << n); ++k) {
        Row corner(static_cast<std::size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            corner[std::size_t(i)] = ((k >> i) & 1) ? hi[std::size_t(i)] : lo[std::size_t(i)];
        }
        corners.push_back(corner);
    }
    return corners;
}

/// Whether the interval is R^n.
bool aux_interval_fullspace(const Interval &I) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    return !I.is_empty() && I.inf().detach().max().item() == -kInf &&
           I.sup().detach().min().item() == kInf;
}

/// The second operand of a hull: what the hull needs to know of it.
struct Operand {
    bool empty = false;
    bool fullspace = false;
    Polytope set;
    std::function<Rows()> list;     // the vertices, asked for when the hull is formed
    std::optional<Tensor> vertices; // the vertices as given, if the operand has them
};


// The hull and its refusal ------------------------------------------------------------------------

/// The hull of the vertices of two sets in n dimensions: a vertex polytope of the extreme ones.
Polytope aux_hull(const Polytope &P, const Operand &S) {
    const int64_t n = P.dim();
    const bool p_empty = priv_polytope_is_empty(P);
    // the hull with the empty set is the other set
    if (p_empty && S.empty) {
        return Polytope::empty(n);
    }
    if (p_empty) {
        return S.set;
    }
    if (S.empty) {
        return P;
    }
    if (priv_is_fullspace(P) || S.fullspace) {
        return Polytope::inf(n);
    }
    // vertices on both sides: the hull takes its columns from them, which keeps the gradients
    if (P.is_v_rep() && S.vertices) {
        const Tensor given = Tensor::concat({P.V(), *S.vertices}, -2);
        if (n == 1) {
            return Polytope(given);
        }
        return Polytope(given.take(priv_extreme_points(priv_host_points(given)), -2));
    }
    Rows all = priv_polytope_vertices(P);
    const Rows second = S.list();
    all.insert(all.end(), second.begin(), second.end());
    const Tensor &like = P.is_h_rep() ? P.A() : P.V();
    // in 1D the extremes, which the constructor picks; else the extreme points
    if (n == 1) {
        return Polytope(priv_points_tensor(like, n, all));
    }
    Rows kept;
    for (const int64_t k : priv_extreme_points(all)) {
        kept.push_back(all[std::size_t(k)]);
    }
    return Polytope(priv_points_tensor(like, n, kept));
}

/// Raises if the hull is refused: the dimensions must agree.
void aux_check_inputs(const Polytope &P, int64_t n2) {
    if (P.dim() == n2) {
        return;
    }
    CORA_FAIL(Error::dimension_mismatch, "convex_hull: the sets differ in dimension, " +
                                             std::to_string(P.dim()) + " and " +
                                             std::to_string(n2));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::convex_hull are wrong.
void aux_check_inputs(const Polytope &self, const Tensor &p) {
    const bool point = p.defined() && p.ndim() == 1 && p.size(-1) == self.dim();
    if (!(point)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "convex_hull: the point must be a vector (" + std::to_string(self.dim()) + ")");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// With a polytope, an interval, a point -----------------------------------------------------------

Polytope Polytope::convex_hull(const Polytope &P2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, P2.dim());
    }

    // 1. the operand
    Operand S{priv_polytope_is_empty(P2), priv_is_fullspace(P2), P2,
              [&] { return priv_polytope_vertices(P2); },
              P2.is_v_rep() ? std::optional<Tensor>(P2.V()) : std::nullopt};
    // 2. the hull
    return aux_hull(*this, S);
}

Polytope Polytope::convex_hull(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I.dim());
    }

    // 1. the operand
    Operand S{I.is_empty(), aux_interval_fullspace(I), I.polytope(), [&] { return aux_corners(I); },
              std::nullopt};
    // 2. the hull
    return aux_hull(*this, S);
}

Polytope Polytope::convex_hull(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, p);
    }

    // 1. a point is the polytope of one vertex, the row (1, n)
    const Tensor row = p.expand_dims(0);
    // 2. the operand
    Operand S{false, false, Polytope(row), [&] { return priv_host_points(row); }, row};
    // 3. the hull
    return aux_hull(*this, S);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
