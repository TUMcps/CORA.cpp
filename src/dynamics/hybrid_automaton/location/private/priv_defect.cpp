// priv_defect - the interval of (I - B B') x, for a basis that is orthogonal only up to rounding
//
// A basis computed in floats (pca) has B B' = I only up to rounding. A state x is B (B' x) plus
// (I - B B') x, so a set that holds B (B' x) is widened by the interval [-r, r], r_i = sum_j |I - B
// B'|_ij |X|_j, X the hull of the sets that hold x. Where B B' is exactly the identity there is no
// interval, and the set stays as it is.
//
// Syntax:
//           std::optional<Zonotope> D = priv_defect(basis, R, dense);
//
// Inputs:
//           basis - the basis (n, n)
//           R - the sets that hold the states
//           dense - true: a generator per axis, also for a flat axis
//
// Outputs:
//           D - the zonotope of [-r, r]; none where B B' = I exactly
//
// See also: priv_guard_intersect_zono_girard, priv_guard_intersect_nondet_guard

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       09-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: the defect of a basis that is orthogonal only up to rounding
// CORA.cpp: coracpp/location/defect
// CORALean: HybridDynamics/Operations/OrthDefectFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The hull of the sets ----------------------------------------------------------------------------

/// The interval of a zonotope, c -/+ the sum of the absolute generators (summed from the last one),
/// without an error interval.
Box aux_box_of(const Zonotope &Z) {
    const std::vector<double> c = Z.center().data(), g = Z.generators().matrix_transpose().data();
    const std::size_t n = c.size(), h = g.size() / (n == 0 ? 1 : n);
    Box box{std::vector<double>(n), std::vector<double>(n)};
    for (std::size_t i = 0; i < n; ++i) {
        double rad = 0.0;
        for (std::size_t j = h; j-- > 0;) {
            rad = std::fabs(g[i * h + j]) + rad;
        }
        box.first[i] = (c[i] - rad) + 0.0;
        box.second[i] = (c[i] + rad) + 0.0;
    }
    return box;
}

/// The intervals of all sets, joined (the members of a bundle intersected): it holds every state of
/// R.
Box aux_hull(const std::vector<Set> &R) {
    Box hull;
    for (const Set &S : R) {
        // the interval enclosure of one set: its members' intervals, intersected
        Box box;
        for (const Zonotope &Z : priv_zonotopes(S)) {
            const Box member = aux_box_of(Z);
            if (box.first.empty()) {
                box = member;
            }
            for (std::size_t k = 0; k < box.first.size(); ++k) {
                box.first[k] = std::max(box.first[k], member.first[k]);
                box.second[k] = std::min(box.second[k], member.second[k]);
            }
        }
        // joined with the intervals of the sets before
        if (hull.first.empty()) {
            hull = box;
        }
        for (std::size_t k = 0; k < box.first.size(); ++k) {
            hull.first[k] = std::min(hull.first[k], box.first[k]);
            hull.second[k] = std::max(hull.second[k], box.second[k]);
        }
    }
    return hull;
}


// The defect --------------------------------------------------------------------------------------

/// |I - B B'|, entry by entry, or none where B B' = I exactly (the dot products summed from the
/// last entry).
std::optional<std::vector<double>> aux_magnitude(const Tensor &basis) {
    const std::size_t m = static_cast<std::size_t>(basis.shape()[0]);
    const std::vector<double> B = basis.data();
    std::vector<double> mag(m * m);
    bool zero = true;
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            double dot = 0.0;
            for (std::size_t k = m; k-- > 0;) {
                const double prod = B[i * m + k] * B[j * m + k];
                dot = prod + dot;
            }
            const double e = (i == j ? 1.0 : 0.0) - dot;
            if (e != 0.0) {
                zero = false;
            }
            mag[i * m + j] = std::fabs(e);
        }
    }
    if (zero) {
        return std::nullopt;
    }
    return mag;
}

/// The radius r of the interval [-r, r] of (I - B B') x over the states x of the hull X:
/// r_i = sum_j |I - B B'|_ij |X|_j, summed from the last term.
std::vector<double> aux_radius(const std::vector<double> &mag, const Box &X) {
    const std::size_t m = X.first.size();
    std::vector<double> r(m);
    for (std::size_t i = 0; i < m; ++i) {
        double acc = 0.0;
        for (std::size_t j = m; j-- > 0;) {
            const double mag_x = std::max(std::fabs(X.first[j]), std::fabs(X.second[j]));
            const double term = mag[i * m + j] * mag_x;
            acc = term + acc;
        }
        r[i] = acc;
    }
    return r;
}

/// The negated vector.
std::vector<double> aux_negated(const std::vector<double> &r) {
    std::vector<double> negr(r.size());
    for (std::size_t k = 0; k < r.size(); ++k) {
        negr[k] = -r[k];
    }
    return negr;
}


} // namespace


// ===========================================  MAIN  =========================================== //

/// The zonotope of an interval: itself, or with a generator per axis (a flat axis too) if `dense`.
Zonotope priv_box_zonotope(const Interval &box, bool dense) {
    // 1. the zonotope of the interval, without a generator for a flat axis
    if (!dense) {
        return box.zonotope();
    }
    // 2. the center and the radius per axis
    const Tensor center = box.center();
    const Tensor radius = (box.sup() - center).maximum(center - box.inf());
    // 3. a generator per axis, also for a flat one
    return Zonotope(center, radius.expand_dims(-1).diag().matrix_transpose());
}

/// The zonotope of the interval [lo, hi], the vectors on the backend of `like`.
Zonotope priv_box_zonotope(const std::vector<double> &lo, const std::vector<double> &hi,
                           const Tensor &like, bool dense) {
    // 1. the dimension
    const int64_t n = static_cast<int64_t>(lo.size());
    // 2. the interval of the two ends, as the zonotope
    return priv_box_zonotope(Interval(Tensor::like(like, lo, {n}), Tensor::like(like, hi, {n})),
                             dense);
}

/// The interval [-r, r] of (I - B B') x over the states x of the sets R, for a basis that is
/// orthogonal only up to rounding, as a zonotope; none where B B' = I exactly.
std::optional<Zonotope> priv_defect(const Tensor &basis, const std::vector<Set> &R, bool dense) {
    // 1. |I - B B'|, none where B B' = I exactly
    const std::optional<std::vector<double>> mag = aux_magnitude(basis);
    // 2. no defect where B B' = I
    if (!mag) {
        return std::nullopt;
    }
    // 3. the radius r over the hull of the sets
    const std::vector<double> r = aux_radius(*mag, aux_hull(R));
    // 4. the interval [-r, r] as a zonotope
    return priv_box_zonotope(aux_negated(r), r, basis, dense);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
