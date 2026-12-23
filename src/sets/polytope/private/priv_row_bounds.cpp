// priv_row_bounds - the rows of a polytope against the directed bounds of a set
//
// The largest value of a'x over a zonotope or interval is bounded from above with every product and
// sum rounded up, the sums nested from the last index. A polynomial zonotope counts as its
// enclosing zonotope: a generator of even exponents halved and its other half moved to the center,
// a constant one moved whole, that shift kept as a box. All rows bounded by
// their offsets prove the set inside (an equality from both sides); one row that the set lies
// strictly beyond proves it apart from the polytope. No tolerance: a set outside a row by less than
// the rounding error of its bound is not called inside. A NaN or an overflow proves nothing.
//
// Syntax:
//           bool takes = priv_takes_row_bounds(S);
//           bool inside = priv_rows_hold(H, S);
//           bool apart = priv_row_separates(H, S);
//
// Inputs:
//           H - a single polytope in halfspace form, on the host
//           S - a single zonotope, polynomial zonotope or interval of the dimension of H
//
// Outputs:
//           takes - whether S is of a class bounded here
//           inside - true if the rows prove S in H, false refutes nothing
//           apart - true if one row proves S disjoint from H, false refutes nothing
//
// See also: Polytope::contains, Specification::check

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA compares its support functions up to a tolerance
// CORALean: Specification/Instances.lean step_containsRows, step_disjointRows, with
// CORALean: Zonotope.boundDot and Interval.boundDot, bit for bit at binary64, and
// CORALean: PolyZonotope.zonotopeEven (ContSet/Conversion/Float)
// CORA.cpp: coracpp/polytope/row_bounds

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/scalar_interval.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A set as the bounds read it: a center, generators as rows and a box of shifts, or a box.
struct Bounded {
    bool box = false;
    Row c, lo, hi; // lo, hi: the corners of the box, or of the shifts of a center (or empty)
    Rows G;
};


// The set -----------------------------------------------------------------------------------------

/// Appends the generators of M (one per row of n entries) to G.
void aux_append(Rows &G, const Tensor &M, std::size_t n) {
    if (M.ndim() != 2) {
        CORA_FAIL(Error::not_supported, "the set must be a single set, not a batch");
    }
    const Row data = M.data();
    for (std::size_t j = 0; n > 0 && j + n <= data.size(); j += n) {
        G.emplace_back(data.begin() + std::ptrdiff_t(j), data.begin() + std::ptrdiff_t(j + n));
    }
}

/// The sum of the rows, each coordinate rounded down into out.lo and up into out.hi.
void aux_sum(Bounded &out, const Rows &rows, std::size_t n) {
    out.lo.assign(n, 0.0);
    out.hi.assign(n, 0.0);
    for (std::size_t j = rows.size(); j-- > 0;) {
        for (std::size_t i = 0; i < n; ++i) {
            out.lo[i] = cora::detail::add_down(rows[j][i], out.lo[i]);
            out.hi[i] = cora::detail::add_up(rows[j][i], out.hi[i]);
        }
    }
}

/// The enclosing zonotope of a polynomial zonotope into out: the dependent generators (an even one
/// halved, a constant one left out), then the independent ones; the shifts of the center as a box.
void aux_even(Bounded &out, const PolyZonotope &pz, std::size_t n) {
    out.c = pz.center().data();
    Rows G;
    aux_append(G, pz.generators(), n);
    Rows shifts;
    for (std::size_t j = 0; j < G.size(); ++j) {
        const std::vector<int> &e = pz.exponents()[j];
        const bool constant = std::all_of(e.begin(), e.end(), [](int k) { return k == 0; });
        if (constant) {
            shifts.push_back(G[j]);
            continue;
        }
        if (std::all_of(e.begin(), e.end(), [](int k) { return k % 2 == 0; })) {
            for (double &x : G[j]) {
                x *= 0.5;
            }
            shifts.push_back(G[j]);
        }
        out.G.push_back(G[j]);
    }
    aux_append(out.G, pz.independent_generators(), n);
    if (!shifts.empty()) {
        aux_sum(out, shifts, n);
    }
}

/// The numbers of the set S.
Bounded aux_bounded(const ContSet &S) {
    Bounded out;
    const std::size_t n = std::size_t(S.dim());
    if (S.class_id() == ClassId::interval) {
        const Interval &I = static_cast<const Interval &>(S);
        out.box = true;
        out.lo = I.inf().data();
        out.hi = I.sup().data();
        if (out.lo.size() != n || out.hi.size() != n) {
            CORA_FAIL(Error::not_supported, "the set must be a single set, not a batch");
        }
        return out;
    }
    if (S.class_id() == ClassId::zonotope) {
        const Zonotope &Z = static_cast<const Zonotope &>(S);
        out.c = Z.center().data();
        aux_append(out.G, Z.generators(), n);
    } else {
        aux_even(out, static_cast<const PolyZonotope &>(S), n);
    }
    if (out.c.size() != n) {
        CORA_FAIL(Error::not_supported, "the set must be a single set, not a batch");
    }
    return out;
}


// The bound ---------------------------------------------------------------------------------------

/// a'v with every product and sum rounded up, or both down, nested from the last index.
double aux_dot(const Row &a, const Row &v, bool up) {
    double s = 0;
    for (std::size_t i = a.size(); i-- > 0;) {
        s = up ? cora::detail::add_up(cora::detail::mul_up(a[i], v[i]), s)
               : cora::detail::add_down(cora::detail::mul_down(a[i], v[i]), s);
    }
    return s;
}

/// The larger of two bounds; NaN if one is.
double aux_larger(double x, double y) {
    return std::isnan(x) || std::isnan(y) ? std::numeric_limits<double>::quiet_NaN()
                                          : (x < y ? y : x);
}

/// An upper bound of a x for the bound x of a box, exact if x is infinite.
double aux_end(double a, double x) { return std::isinf(x) ? a * x : cora::detail::mul_up(a, x); }

/// An upper bound of a'x over the box [lo, hi].
double aux_box_bound(const Row &a, const Row &lo, const Row &hi) {
    double sum = 0;
    for (std::size_t j = a.size(); j-- > 0;) {
        // a zero entry leaves an unbounded coordinate out; an unbounded sum is NaN, no proof
        if (a[j] != 0) {
            sum = cora::detail::add_up(aux_larger(aux_end(a[j], hi[j]), aux_end(a[j], lo[j])), sum);
        }
    }
    return sum;
}

/// An upper bound of a'x over the set.
double aux_bound(const Bounded &S, const Row &a) {
    if (S.box) {
        return aux_box_bound(a, S.lo, S.hi);
    }
    double rad = 0;
    for (std::size_t j = S.G.size(); j-- > 0;) {
        rad = cora::detail::add_up(aux_larger(aux_dot(a, S.G[j], true), -aux_dot(a, S.G[j], false)),
                                   rad);
    }
    const double bound = cora::detail::add_up(aux_dot(a, S.c, true), rad);
    return S.lo.empty() ? bound : cora::detail::add_up(bound, aux_box_bound(a, S.lo, S.hi));
}

/// The row -a.
Row aux_negated(Row a) {
    for (double &x : a) {
        x = -x;
    }
    return a;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_takes_row_bounds(const ContSet &S) {
    // 1. the classes with a directed bound
    return S.class_id() == ClassId::zonotope || S.class_id() == ClassId::interval ||
           S.class_id() == ClassId::poly_zonotope;
}

bool priv_rows_hold(const HostH &H, const ContSet &S) {
    // 1. the numbers of the set
    const Bounded B = aux_bounded(S);
    // 2. every inequality bounded by its offset
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        if (H.b[i] != std::numeric_limits<double>::infinity() &&
            !(aux_bound(B, H.A[i]) <= H.b[i])) {
            return false;
        }
    }
    // 3. every equality from both sides
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        if (!(aux_bound(B, H.Ae[i]) <= H.be[i] && H.be[i] <= -aux_bound(B, aux_negated(H.Ae[i])))) {
            return false;
        }
    }
    // 4. all rows hold
    return true;
}

bool priv_row_separates(const HostH &H, const ContSet &S) {
    // 1. the numbers of the set
    const Bounded B = aux_bounded(S);
    // 2. an inequality with the whole set strictly beyond it
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        if (H.b[i] < -aux_bound(B, aux_negated(H.A[i]))) {
            return true;
        }
    }
    // 3. an equality with the whole set strictly on one side
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        if (H.be[i] < -aux_bound(B, aux_negated(H.Ae[i])) || aux_bound(B, H.Ae[i]) < H.be[i]) {
            return true;
        }
    }
    // 4. no row separates
    return false;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
