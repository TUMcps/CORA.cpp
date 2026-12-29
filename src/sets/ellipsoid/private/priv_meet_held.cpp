// priv_meet_held - ellipsoids and boxes that are proved to hold ellipsoids or their common points
//
// An ellipsoid is the set where the form (x - q)' P (x - q) - 1 is at most zero, P the inverse of
// its shape matrix, a halfspace a'x <= hi that cuts it the one of (a'x - lo) (a'x - hi), where the
// ellipsoid has no point below lo. An ellipsoid holds the common points if its form is at most a
// sum of theirs with weights that are not negative. The outer ellipsoids of an intersection are
// members of such a family, so the weights nearest to its form prove it, once it has grown by what
// rounding takes. The check is exact (CORALean: Ellipsoid.meetHeld, Ellipsoid.heldByBox).
//
// Syntax:
//           MeetCut cut = priv_meet_cut(E, a, beta);
//           std::vector<double> weights = priv_meet_weights(R, Es, cuts);
//           bool res = priv_meet_proved(R, Es, cuts, weights);
//           Ellipsoid R = priv_proved_meet(R, Es, cuts);
//           bool res = priv_box_proved(Z, E);
//
// Inputs:
//           E - an ellipsoid with an interior
//           a - the normal of a halfspace (n)
//           beta - its offset, a'x <= beta
//           R - the ellipsoid that is to hold the common points
//           Es - the ellipsoids
//           cuts - the halfspaces that cut the first ellipsoid
//           Z - a zonotope of n generators
//
// Outputs:
//           cut - the halfspace with the least value in E
//           weights - the weights
//           res - whether it is proved; false proves nothing
//           R - the ellipsoid that is proved to hold them
//
// See also: priv_exact_shape, priv_proved_around

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA does not check the result
// CORALean: ContSet/Ellipsoid/Float/Operations/MeetHeld.lean, LiesAbove.lean, HeldByBox.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/ellipsoid/private/priv_meet_held.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/exact_rational.h"
#include "sets/ellipsoid/private/priv.h"
#include "sets/ellipsoid/private/priv_exact_shape.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;
using Qs = std::vector<Q>;


// Forms with rounding -----------------------------------------------------------------------------

double aux_double(const Q &q) { return q.sign() < 0 ? -(-q).rat_up() : q.rat_up(); }

double aux_dot(const std::vector<double> &a, const std::vector<double> &b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

/// The coefficients of a form about the center of R, its axes scaled by the widths of R: the
/// quadratic ones, then the linear ones.
struct Frame {
    std::vector<double> q, width;

    /// Of (x - c)' P (x - c).
    std::vector<double> of(const std::vector<Qs> &P, const std::vector<double> &c) const {
        const std::size_t n = q.size();
        std::vector<double> out, linear(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                const double entry = width[i] * aux_double(P[i][j]);
                out.push_back(entry * width[j]);
                linear[i] += entry * (q[j] - c[j]);
            }
        }
        out.insert(out.end(), linear.begin(), linear.end());
        return out;
    }

    /// Of (a'x - lo) (a'x - hi).
    std::vector<double> of(const MeetCut &cut) const {
        const std::size_t n = q.size();
        std::vector<double> out;
        const double middle = aux_dot(cut.a, q) - (cut.lo + cut.hi) / 2.0;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                out.push_back(width[i] * cut.a[i] * cut.a[j] * width[j]);
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            out.push_back(width[i] * cut.a[i] * middle);
        }
        return out;
    }
};

/// The frame of R, whose shape has a positive diagonal.
Frame aux_frame(const Ellipsoid &R) {
    const auto n = std::size_t(R.dim());
    const std::vector<double> shape = R.Q().data();
    Frame out{R.q().data(), {}};
    out.width.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        out.width.push_back(std::sqrt(shape[i * n + i]));
    }
    return out;
}

/// The multiples of two vectors, not negative, whose sum is nearest to t.
std::vector<double> aux_nearest(const std::vector<double> &u, const std::vector<double> &v,
                                const std::vector<double> &t) {
    const double uu = aux_dot(u, u), uv = aux_dot(u, v), vv = aux_dot(v, v);
    const double ut = aux_dot(u, t), vt = aux_dot(v, t), det = uu * vv - uv * uv;
    if (det > 0.0) {
        const double x = (ut * vv - vt * uv) / det, y = (vt * uu - ut * uv) / det;
        if (x >= 0.0 && y >= 0.0) {
            return {x, y};
        }
    }
    // one of them alone, the one that comes nearer
    const double x = uu > 0.0 ? std::max(ut / uu, 0.0) : 0.0;
    const double y = vv > 0.0 ? std::max(vt / vv, 0.0) : 0.0;
    return x * ut >= y * vt ? std::vector<double>{x, 0.0} : std::vector<double>{0.0, y};
}


// Exact forms -------------------------------------------------------------------------------------

Qs aux_rationals(const std::vector<double> &v) {
    Qs out;
    out.reserve(v.size());
    for (const double x : v) {
        out.push_back(Q::from_double(x));
    }
    return out;
}

Q aux_dot(const Qs &a, const Qs &b) {
    Q sum;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum = sum + a[i] * b[i];
    }
    return sum;
}

/// Adds w times the form (x - c)' P (x - c) - 1 in (1, x) to D.
void aux_add_ellipsoid(std::vector<Qs> &D, const Q &w, const std::vector<Qs> &P, const Qs &c) {
    Qs moved;
    moved.reserve(P.size());
    for (const Qs &row : P) {
        moved.push_back(aux_dot(row, c));
    }
    D[0][0] = D[0][0] + w * (aux_dot(moved, c) - Q(1));
    for (std::size_t i = 0; i < c.size(); ++i) {
        D[0][i + 1] = D[0][i + 1] - w * moved[i];
        D[i + 1][0] = D[i + 1][0] - w * moved[i];
        for (std::size_t j = 0; j < c.size(); ++j) {
            D[i + 1][j + 1] = D[i + 1][j + 1] + w * P[i][j];
        }
    }
}

/// Adds w times the form (a'x - lo) (a'x - hi) in (1, x) to D.
void aux_add_cut(std::vector<Qs> &D, const Q &w, const MeetCut &cut) {
    const Qs a = aux_rationals(cut.a);
    const Q lo = Q::from_double(cut.lo), hi = Q::from_double(cut.hi);
    const Q middle = (lo + hi) * Q::pow2(-1);
    D[0][0] = D[0][0] + w * lo * hi;
    for (std::size_t i = 0; i < a.size(); ++i) {
        D[0][i + 1] = D[0][i + 1] - w * a[i] * middle;
        D[i + 1][0] = D[i + 1][0] - w * a[i] * middle;
        for (std::size_t j = 0; j < a.size(); ++j) {
            D[i + 1][j + 1] = D[i + 1][j + 1] + w * a[i] * a[j];
        }
    }
}

/// The value a' S a.
Q aux_square(const std::vector<Qs> &S, const Qs &a) {
    Q out;
    for (std::size_t i = 0; i < a.size(); ++i) {
        out = out + a[i] * aux_dot(S[i], a);
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Whether no point of E is below the least values of the cuts.
bool aux_all_above(const Ellipsoid &E, const std::vector<MeetCut> &cuts) {
    const std::vector<Qs> S = priv_exact_shape(E.Q(), 0.0).S;
    const Qs q = aux_rationals(E.q().data());
    return std::ranges::all_of(cuts, [&](const MeetCut &cut) {
        const Qs a = aux_rationals(cut.a);
        const Q reach = aux_dot(a, q) - Q::from_double(cut.lo);
        return reach.sign() >= 0 && aux_square(S, a) <= reach * reach;
    });
}

/// The weighted forms less that of R in (1, x); none if a shape has no inverse.
std::optional<std::vector<Qs>> aux_difference(const Ellipsoid &R, const std::vector<Ellipsoid> &Es,
                                              const std::vector<MeetCut> &cuts, const Qs &w) {
    std::vector<Qs> D(std::size_t(R.dim()) + 1, Qs(std::size_t(R.dim()) + 1));
    for (std::size_t k = 0; k <= Es.size(); ++k) {
        const Ellipsoid &E = k == Es.size() ? R : Es[k];
        const ExactShape shape = priv_exact_shape(E.Q(), 0.0);
        if (shape.inverse.empty()) {
            return std::nullopt;
        }
        aux_add_ellipsoid(D, k == Es.size() ? Q(-1) : w[k], shape.inverse,
                          aux_rationals(E.q().data()));
    }
    for (std::size_t k = 0; k < cuts.size(); ++k) {
        aux_add_cut(D, w[Es.size() + k], cuts[k]);
    }
    return D;
}

/// The rows w_j with w_j' g_k = 1 for k = j, else 0, of the n generators g_k; none if they depend.
std::vector<Qs> aux_factor_rows(const std::vector<double> &G, std::size_t n) {
    const Qs all = aux_rationals(G);
    std::vector<Qs> M, W;
    M.reserve(n);
    W.reserve(n);
    for (std::size_t k = 0; k < n; ++k) {
        M.emplace_back(all.begin() + std::ptrdiff_t(k * n),
                       all.begin() + std::ptrdiff_t((k + 1) * n));
    }
    for (std::size_t j = 0; j < n; ++j) {
        Qs unit(n);
        unit[j] = Q(1);
        const std::optional<Qs> w = exact_solve(M, unit, n);
        if (!w) {
            return {};
        }
        W.push_back(*w);
    }
    return W;
}

bool aux_not_negative(const std::vector<double> &weights) {
    return std::ranges::all_of(weights, [](double w) { return w >= 0.0; });
}

} // namespace


// ===========================================  MAIN  =========================================== //

MeetCut priv_meet_cut(const Ellipsoid &E, const std::vector<double> &a, double beta) {
    // 1. the value at the center
    const std::vector<double> q = E.q().data(), S = E.Q().data();
    const double middle = aux_dot(a, q);
    // 2. the reach along a
    double square = 0.0;
    // 3. its square
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t j = 0; j < a.size(); ++j) {
            square += a[i] * S[i * a.size() + j] * a[j];
        }
    }
    // 4. a little farther than the reach, for the rounding
    const double reach = std::sqrt(std::max(square, 0.0));
    // 5. the cut
    return {a, middle - reach - 0x1p-44 * (reach + std::abs(middle)), beta};
}

std::vector<double> priv_meet_weights(const Ellipsoid &R, const std::vector<Ellipsoid> &Es,
                                      const std::vector<MeetCut> &cuts) {
    // 1. the forms about the center of R
    const Frame frame = aux_frame(R);
    std::vector<std::vector<double>> forms;
    // 2. of the ellipsoids
    for (const Ellipsoid &E : Es) {
        const ExactShape shape = priv_exact_shape(E.Q(), 0.0);
        if (!shape.inverse.empty()) {
            forms.push_back(frame.of(shape.inverse, E.q().data()));
        }
    }
    // 3. of the cuts
    for (const MeetCut &cut : cuts) {
        forms.push_back(frame.of(cut));
    }
    // 4. the form of R
    const ExactShape held = priv_exact_shape(R.Q(), 0.0);
    // 5. a flat set has none
    if (forms.size() != 2 || held.inverse.empty()) {
        return std::vector<double>(Es.size() + cuts.size(), 1.0);
    }
    // 6. the weights
    return aux_nearest(forms[0], forms[1], frame.of(held.inverse, frame.q));
}

bool priv_meet_proved(const Ellipsoid &R, const std::vector<Ellipsoid> &Es,
                      const std::vector<MeetCut> &cuts, const std::vector<double> &weights) {
    // 1. the weights are not negative, and the cuts are those of the first ellipsoid
    if (!aux_not_negative(weights) || !aux_all_above(Es.front(), cuts)) {
        return false;
    }
    // 2. the form of R off the weighted ones
    const std::optional<std::vector<Qs>> D = aux_difference(R, Es, cuts, aux_rationals(weights));
    // 3. nowhere negative
    return D && !exact_negative_direction(*D);
}

Ellipsoid priv_proved_meet(const Ellipsoid &R, const std::vector<Ellipsoid> &Es,
                           const std::vector<MeetCut> &cuts) {
    // 1. only while the programs are checked, and with an interior
    if (!linprog_checked() || priv_is_empty(R) || !priv_is_full_dim_tolerance(R, R.tol())) {
        return R;
    }
    // 2. an operand that is the result holds the common points
    for (const Ellipsoid &E : Es) {
        if (E.Q().data() == R.Q().data() && E.q().data() == R.q().data()) {
            return R;
        }
    }
    // 3. the weights
    const std::vector<double> weights = priv_meet_weights(R, Es, cuts);
    // 4. grown, the weights shortened by half of it, so that both parts of the forms have room
    for (const double growth : {0x1p-40, 0x1p-30, 0x1p-20, 0x1p-10}) {
        std::vector<double> less = weights;
        for (double &w : less) {
            w *= 1.0 - growth / 2.0;
        }
        const Ellipsoid grown(R.q(), R.Q() * (1.0 + growth), R.tol());
        if (priv_meet_proved(grown, Es, cuts, less)) {
            return grown;
        }
    }
    // 5. no proof
    CORA_FAIL(Error::solver_issue, "the ellipsoid is not proved to hold the common points");
}

bool priv_box_proved(const Zonotope &Z, const Ellipsoid &E) {
    // 1. n generators about the same center
    if (Z.nr_generators() != E.dim() || Z.center().data() != E.q().data()) {
        return false;
    }
    // 2. the inverse of the matrix of the generators
    const std::vector<Qs> W = aux_factor_rows(Z.generators().data(), std::size_t(E.dim()));
    // 3. no factor exceeds one over the ellipsoid
    const std::vector<Qs> S = priv_exact_shape(E.Q(), 0.0).S;
    return !W.empty() &&
           std::ranges::all_of(W, [&](const Qs &w) { return aux_square(S, w) <= Q(1); });
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
