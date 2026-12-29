// priv_held - sets that are proved to be held by a constrained zonotope
//
// Every point c + G x of S, |x| <= 1 and A x = b, has the point c' + G' y of T with y = beta +
// gamma x if y keeps the constraints of T and the unit box; the constraints of S may be added to
// the equations with any weights. The map comes from a linear program, the check is exact
// (CORALean: ExactConZonotope.heldCertified). The containment of a zonotope in a zonotope may hold
// without such a map [1]; then each generator of the outer one is enlarged as far as the map needs.
//
// Syntax:
//           std::optional<HeldMap> map = priv_held_map(S, T);
//           bool res = priv_held_proved(S, T, reach, map);
//           bool res = priv_holds(T, S);
//           Zonotope R = priv_proved_to_hold(Z, sets);
//           Zonotope R = priv_proved_difference(D, S, Z);
//
// Inputs:
//           S - the set that is held, not empty
//           T - the set that holds it
//           reach - the tolerance (priv_held_reach)
//           Z - a zonotope computed around the sets
//           sets - the sets
//           D - a zonotope computed as the difference of Z and S
//
// Outputs:
//           map - the map
//           res - whether it is proved; false proves nothing
//           R - the zonotope that is proved to hold them, or whose sum with S lies in Z
//
// See also: priv_exact_factors
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC 2019.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA does not check the result
// CORALean: Global/LinProg/Certify/Operations/HeldCertified.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/con_zonotope/private/priv_held.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/exact_rational.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/con_zonotope/private/priv_exact_factors.h"
#include "sets/cont_set/private/priv_require_proved.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;
using Rows = std::vector<std::vector<double>>;

/// A map is shortened by this, so that rounding leaves it in the unit box.
constexpr double kRoom = 1.0 + 0x1p-36;


// The program -------------------------------------------------------------------------------------

/// The columns of the program: beta and gamma as differences of nonnegative numbers, the weights M
/// and N, and the size of every factor of the map, or the cut (`last` columns).
struct Columns {
    std::size_t m1, p1, m2, p2, n, last;

    std::size_t beta(std::size_t j, bool minus) const { return 2 * j + (minus ? 1 : 0); }
    std::size_t gamma(std::size_t l, std::size_t j, bool minus) const {
        return 2 * (m2 * (l + 1) + j) + (minus ? 1 : 0);
    }
    std::size_t M(std::size_t i, std::size_t k) const { return 2 * m2 * (m1 + 1) + i * p1 + k; }
    std::size_t N(std::size_t r, std::size_t k) const { return M(n + r, k); }
    std::size_t size(std::size_t j) const { return M(n + p2, 0) + j; }
    std::size_t count() const { return size(last); }
};

/// The program under construction: rows of `count` numbers.
struct Program {
    Columns at;
    LinProg lp;

    /// A row of zeros at the end of the equalities.
    double *equality(double rhs) {
        lp.Aeq.resize(lp.Aeq.size() + at.count());
        lp.beq.push_back(rhs);
        return &lp.Aeq[lp.Aeq.size() - at.count()];
    }
};

/// The equation of a row of T: row (beta or a row of gamma) minus the weighted column of S, equal
/// to rhs, all over the scale.
void aux_equation(Program &P, const double *row, std::optional<std::size_t> l, double rhs,
                  const std::vector<double> &column, std::size_t weights, double scale) {
    double *e = P.equality(rhs / scale);
    for (std::size_t j = 0; j < P.at.m2; ++j) {
        for (const bool minus : {false, true}) {
            e[l ? P.at.gamma(*l, j, minus) : P.at.beta(j, minus)] =
                (minus ? -row[j] : row[j]) / scale;
        }
    }
    for (std::size_t k = 0; k < P.at.p1; ++k) {
        e[P.at.M(weights, k)] = (l ? -column[k] : column[k]) / scale;
    }
}

/// The offsets b of the constraints for l = none, else the entries of the factor l in them.
std::vector<double> aux_column(const HostConZonotope &S, std::optional<std::size_t> l) {
    if (S.p == 0) {
        return {};
    }
    if (!l) {
        return S.b();
    }
    std::vector<double> out;
    out.reserve(std::size_t(S.p));
    for (std::size_t k = 0; k < std::size_t(S.p); ++k) {
        out.push_back(S.A()[k * std::size_t(S.m) + *l]);
    }
    return out;
}

/// The largest number of a row and its right-hand side, at least one part in 2^40 of `least`.
double aux_scale(const double *row, std::size_t m, double least) {
    double out = least * 0x1p-40;
    for (std::size_t j = 0; j < m; ++j) {
        out = std::max(out, std::abs(row[j]));
    }
    return out > 0 ? out : 1.0;
}

/// The lengths of the generators of T over that of the longest one, none below 2^-10.
std::vector<double> aux_lengths(const HostConZonotope &T) {
    const auto m = std::size_t(T.m);
    std::vector<double> out(m, 0.0);
    for (std::size_t i = 0; i < std::size_t(T.n); ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            out[j] = std::hypot(out[j], T.G[i * m + j]);
        }
    }
    const double longest = m > 0 ? *std::max_element(out.begin(), out.end()) : 0.0;
    for (double &v : out) {
        v = longest > 0 ? std::max(v / longest, 0x1p-10) : 1.0;
    }
    return out;
}

/// The program of the map from S to T; the first `scaled` generators of S may be cut.
Program aux_program(const HeldSet &held, const HostConZonotope &T, std::size_t scaled) {
    const HostConZonotope &S = held.set;
    Program P{{std::size_t(S.m), std::size_t(S.p), std::size_t(T.m), std::size_t(T.p),
               std::size_t(S.n), scaled > 0 ? 1 : std::size_t(T.m)},
              {}};
    const Columns &at = P.at;
    const auto column_of = [&](std::size_t l) {
        return l == 0 ? std::nullopt : std::optional<std::size_t>(l - 1);
    };
    for (std::size_t l = 0; l <= at.m1; ++l) {
        const std::vector<double> column = aux_column(S, column_of(l));
        // the points agree
        for (std::size_t i = 0; i < at.n; ++i) {
            const double *row = T.G.data() + i * at.m2;
            const double shift = held.shift.empty() ? 0.0 : held.shift[i];
            const double rhs = l == 0 ? S.c[i] + shift - T.c[i] : S.G[i * at.m1 + l - 1];
            const double scale = aux_scale(row, at.m2, 1.0);
            aux_equation(P, row, column_of(l), rhs, column, i, scale);
            // a cut generator: one minus the last variable times it
            if (l > 0 && l <= scaled) {
                P.lp.Aeq.back() = rhs / scale;
            }
        }
        // the constraints of T hold
        for (std::size_t r = 0; r < at.p2; ++r) {
            const double *row = T.A().data() + r * at.m2;
            aux_equation(P, row, column_of(l), l == 0 ? T.b()[r] : 0.0, column, at.n + r,
                         aux_scale(row, at.m2, 1.0));
        }
    }
    // the absolute values of the factors sum up to at most their size, or to one
    P.lp.Aineq.assign(at.m2 * at.count(), 0.0);
    P.lp.bineq.assign(at.m2, scaled > 0 ? 1.0 : 0.0);
    for (std::size_t j = 0; j < at.m2; ++j) {
        double *e = &P.lp.Aineq[j * at.count()];
        for (const bool minus : {false, true}) {
            e[at.beta(j, minus)] = 1.0;
            for (std::size_t l = 0; l < at.m1; ++l) {
                e[at.gamma(l, j, minus)] = 1.0;
            }
        }
        if (scaled == 0) {
            e[at.size(j)] = -1.0;
        }
    }
    // the least cut, or sizes above one by the lengths of the generators; the weights have any sign
    P.lp.n = int(at.count());
    P.lp.f.assign(at.count(), 0.0);
    P.lp.lb.assign(at.count(), 0.0);
    P.lp.ub.assign(at.count(), INFINITY);
    std::fill(P.lp.lb.begin() + std::ptrdiff_t(at.M(0, 0)),
              P.lp.lb.begin() + std::ptrdiff_t(at.size(0)), -INFINITY);
    if (scaled > 0) {
        P.lp.f.back() = 1.0;
        P.lp.ub.back() = 1.0;
        return P;
    }
    const std::vector<double> length = aux_lengths(T);
    std::copy(length.begin(), length.end(), P.lp.f.end() - std::ptrdiff_t(at.m2));
    std::fill(P.lp.lb.end() - std::ptrdiff_t(at.m2), P.lp.lb.end(), 1.0);
    return P;
}


// The map of the solver ---------------------------------------------------------------------------

/// The map of the solution x of the program.
HeldMap aux_map(const Columns &at, const std::vector<double> &x) {
    HeldMap out;
    out.gamma.assign(at.m1, std::vector<double>(at.m2));
    out.M.assign(at.n, std::vector<double>(at.p1));
    out.N.assign(at.p2, std::vector<double>(at.p1));
    // the bounds use no constraint
    out.P.assign(at.m2, std::vector<double>(at.p1));
    out.Q = out.P;
    for (std::size_t j = 0; j < at.m2; ++j) {
        out.beta.push_back(x[at.beta(j, false)] - x[at.beta(j, true)]);
        for (std::size_t l = 0; l < at.m1; ++l) {
            out.gamma[l][j] = x[at.gamma(l, j, false)] - x[at.gamma(l, j, true)];
        }
    }
    for (std::size_t k = 0; k < at.p1; ++k) {
        for (std::size_t i = 0; i < at.n; ++i) {
            out.M[i][k] = x[at.M(i, k)];
        }
        for (std::size_t r = 0; r < at.p2; ++r) {
            out.N[r][k] = x[at.N(r, k)];
        }
    }
    // the sizes of what the differences leave
    for (std::size_t j = 0; j < at.m2; ++j) {
        double sum = std::abs(out.beta[j]);
        for (const std::vector<double> &row : out.gamma) {
            sum += std::abs(row[j]);
        }
        out.sizes.push_back(sum);
    }
    return out;
}

/// What the points of S miss by the map: a row per factor of S after the one of the center, an
/// entry per coordinate.
Rows aux_missed(const HeldSet &held, const HostConZonotope &T, const HeldMap &map) {
    const HostConZonotope &S = held.set;
    const auto n = std::size_t(S.n), m1 = std::size_t(S.m), m2 = std::size_t(T.m);
    Rows out(m1 + 1, std::vector<double>(n));
    for (std::size_t l = 0; l <= m1; ++l) {
        const std::vector<double> &row = l == 0 ? map.beta : map.gamma[l - 1];
        const std::vector<double> column =
            aux_column(S, l == 0 ? std::nullopt : std::optional<std::size_t>(l - 1));
        for (std::size_t i = 0; i < n; ++i) {
            const double shift = held.shift.empty() ? 0.0 : held.shift[i];
            out[l][i] = l == 0 ? S.c[i] + shift - T.c[i] : S.G[i * m1 + l - 1];
            for (std::size_t j = 0; j < m2; ++j) {
                out[l][i] -= T.G[i * m2 + j] * row[j];
            }
            for (std::size_t k = 0; k < column.size(); ++k) {
                out[l][i] += (l == 0 ? -column[k] : column[k]) * map.M[i][k];
            }
        }
    }
    return out;
}

/// The map for a zonotope T with what the solver's tolerance leaves out of the points added, if it
/// is not small against the tolerance of the check.
CORA_FROM_NUMBERS HeldMap aux_polished(const HeldSet &held, const HostConZonotope &T, HeldMap map) {
    const Rows missed = aux_missed(held, T, map);
    double most = 0.0;
    for (std::size_t i = 0; i < std::size_t(T.n); ++i) {
        double sum = 0.0;
        for (const std::vector<double> &row : missed) {
            sum += std::abs(row[i]);
        }
        most = std::max(most, sum);
    }
    if (T.p > 0 || T.m == 0 || most <= priv_held_reach(T) / 16) {
        return map;
    }
    const auto m = std::size_t(T.m), n = std::size_t(T.n);
    const std::vector<double> inverse = Tensor::from_data(T.G, {T.n, T.m}).pinv().data();
    for (std::size_t l = 0; l < missed.size(); ++l) {
        std::vector<double> &row = l == 0 ? map.beta : map.gamma[l - 1];
        for (std::size_t j = 0; j < m; ++j) {
            for (std::size_t i = 0; i < n; ++i) {
                row[j] += inverse[j * n + i] * missed[l][i];
            }
            map.sizes[j] = l == 0 ? std::abs(row[j]) : map.sizes[j] + std::abs(row[j]);
        }
    }
    return map;
}


// The bounds by the constraints -------------------------------------------------------------------

/// The most of sign (beta + gamma x) that the weights w of the constraints of S prove.
double aux_bound(const HostConZonotope &S, double beta, const std::vector<double> &slope,
                 const std::vector<double> &w) {
    const auto m = std::size_t(S.m);
    double sum = beta;
    std::vector<double> rest = slope;
    for (std::size_t k = 0; k < w.size(); ++k) {
        sum += w[k] * S.b()[k];
        for (std::size_t l = 0; l < m; ++l) {
            rest[l] -= w[k] * S.A()[k * m + l];
        }
    }
    for (const double v : rest) {
        sum += std::abs(v);
    }
    return sum;
}

/// The map with weights of the constraints of S that bound every factor from above and from below:
/// the dual variables of its range over the factors of S.
HeldMap aux_bounded(const HostConZonotope &S, HeldMap map) {
    const auto m = std::size_t(S.m);
    LinProg lp;
    lp.n = int(m);
    lp.Aeq = S.A();
    lp.beq = S.b();
    lp.lb.assign(m, -1.0);
    lp.ub.assign(m, 1.0);
    // the costs of both ends of every factor
    std::vector<std::vector<double>> costs;
    for (std::size_t j = 0; j < map.beta.size(); ++j) {
        for (const double sign : {-1.0, 1.0}) {
            costs.emplace_back();
            for (const std::vector<double> &row : map.gamma) {
                costs.back().push_back(sign * row[j]);
            }
        }
    }
    const std::vector<LinProgResult> results = linprog(lp, costs, false);
    for (std::size_t j = 0; j < map.beta.size(); ++j) {
        double size = 0.0;
        for (const bool lower : {false, true}) {
            const LinProgResult &r = results[2 * j + (lower ? 1 : 0)];
            std::vector<double> slope = costs[2 * j + (lower ? 1 : 0)];
            for (double &v : slope) {
                v = -v;
            }
            // the weights with the least bound: none, or the dual variables of either sign
            std::vector<double> &w = lower ? map.Q[j] : map.P[j];
            const double beta = lower ? -map.beta[j] : map.beta[j];
            double least = aux_bound(S, beta, slope, w);
            for (const double sign : {1.0, -1.0}) {
                std::vector<double> dual = r.dual_eq;
                for (double &v : dual) {
                    v *= sign;
                }
                const double bound =
                    dual.size() == w.size() ? aux_bound(S, beta, slope, dual) : INFINITY;
                if (bound < least) {
                    least = bound;
                    w = std::move(dual);
                }
            }
            size = std::max(size, least);
        }
        map.sizes[j] = size;
    }
    return map;
}


// The map moved into the unit box -----------------------------------------------------------------

/// The number as a double.
double aux_double(const Q &q) { return q.sign() < 0 ? -(-q).rat_up() : q.rat_up(); }

/// The map with a share of 2^-32 of the constant factors `middle` mixed in.
HeldMap aux_mixed(HeldMap map, const ExactVector &middle) {
    constexpr double kept = 1.0 - 0x1p-32;
    for (std::size_t j = 0; j < middle.size(); ++j) {
        map.beta[j] = kept * map.beta[j] + 0x1p-32 * aux_double(middle[j]);
    }
    for (Rows *rows : {&map.gamma, &map.M, &map.N, &map.P, &map.Q}) {
        for (std::vector<double> &row : *rows) {
            for (double &v : row) {
                v *= kept;
            }
        }
    }
    return map;
}

/// The map for generators of T that are growth[j] times as long, moved into the unit box.
HeldMap aux_shrunk(HeldMap map, const std::vector<double> &growth) {
    for (std::size_t j = 0; j < growth.size(); ++j) {
        const double by = std::max(growth[j], map.sizes[j]);
        // a sum that surely stays below one, or a selection, which is exact
        const auto zero = [](double v) { return v == 0.0; };
        const bool one_term =
            std::ranges::count_if(map.gamma, [&](const auto &row) { return row[j] != 0.0; }) +
                    (map.beta[j] != 0.0 ? 1 : 0) <=
                1 &&
            std::ranges::all_of(map.P[j], zero) && std::ranges::all_of(map.Q[j], zero);
        if (by <= 1.0 - 0x1p-35 || (one_term && by <= 1.0)) {
            continue;
        }
        map.beta[j] /= by * kRoom;
        for (std::vector<double> &row : map.gamma) {
            row[j] /= by * kRoom;
        }
        for (Rows *rows : {&map.P, &map.Q}) {
            for (double &v : (*rows)[j]) {
                v /= by * kRoom;
            }
        }
        map.sizes[j] /= by * kRoom;
    }
    return map;
}


// Exact numbers -----------------------------------------------------------------------------------

Q aux_abs(const Q &q) { return q.sign() < 0 ? -q : q; }

Q aux_dot(const ExactVector &a, const ExactVector &b) {
    Q sum;
    for (std::size_t j = 0; j < a.size(); ++j) {
        sum = sum + a[j] * b[j];
    }
    return sum;
}

std::vector<ExactVector> aux_exact(const Rows &rows) {
    std::vector<ExactVector> out;
    out.reserve(rows.size());
    for (const std::vector<double> &row : rows) {
        ExactVector line;
        line.reserve(row.size());
        for (const double v : row) {
            line.push_back(Q::from_double(v));
        }
        out.push_back(std::move(line));
    }
    return out;
}

/// The weights w of the constraint rows of S times their offsets (l = none) or their factor l.
Q aux_weighted(const ExactSet &S, const ExactVector &w, std::optional<std::size_t> l) {
    Q sum;
    for (std::size_t k = 0; k < S.b.size(); ++k) {
        // most weights are zero
        if (!w[k].is_zero()) {
            sum = sum + w[k] * (l ? S.A[k][*l] : S.b[k]);
        }
    }
    return sum;
}


// The conditions ----------------------------------------------------------------------------------

/// The row (beta, or a row of gamma) moved onto the constraints of T; none if it cannot be.
std::optional<ExactVector> aux_moved(const ExactSet &S, const ExactSet &T,
                                     const std::vector<ExactVector> &N, const ExactVector &row,
                                     std::optional<std::size_t> l) {
    ExactVector rhs;
    rhs.reserve(T.b.size());
    for (std::size_t r = 0; r < T.b.size(); ++r) {
        const Q w = aux_weighted(S, N[r], l);
        rhs.push_back(l ? w : T.b[r] - w);
    }
    // no entry is put on a face: with weights one may exceed one
    ExactVector out = priv_repaired_factors(T.A, rhs, -Q::pow2(20), row);
    for (std::size_t r = 0; r < T.b.size(); ++r) {
        if (!(aux_dot(T.A[r], out) - rhs[r]).is_zero()) {
            return std::nullopt;
        }
    }
    return out;
}

/// Whether every factor of the map is at most one: sign (beta + gamma x) plus the weighted
/// constraints of S, for the upper bound (P) and the lower one (Q).
bool aux_in_box(const ExactSet &S, const ExactVector &beta, const std::vector<ExactVector> &gamma,
                const std::vector<ExactVector> &P, const std::vector<ExactVector> &Q_) {
    for (std::size_t j = 0; j < beta.size(); ++j) {
        for (const bool lower : {false, true}) {
            const ExactVector &w = lower ? Q_[j] : P[j];
            Q sum = (lower ? -beta[j] : beta[j]) + aux_weighted(S, w, std::nullopt);
            for (std::size_t l = 0; l < gamma.size(); ++l) {
                sum = sum + aux_abs((lower ? -gamma[l][j] : gamma[l][j]) - aux_weighted(S, w, l));
            }
            if (!(sum <= Q(1))) {
                return false;
            }
        }
    }
    return true;
}

/// How far the points of the map are from those of S in the coordinate i.
Q aux_miss(const ExactSet &S, const ExactSet &T, std::size_t i, const ExactVector &beta,
           const std::vector<ExactVector> &gamma, const ExactVector &M) {
    Q miss = aux_abs(T.c[i] + aux_dot(T.G[i], beta) - S.c[i] + aux_weighted(S, M, std::nullopt));
    for (std::size_t l = 0; l < S.m; ++l) {
        miss = miss + aux_abs(aux_dot(T.G[i], gamma[l]) - S.G[i][l] - aux_weighted(S, M, l));
    }
    return miss;
}

/// The map over the rationals: beta and the rows of gamma.
struct ExactMap {
    ExactVector beta;
    std::vector<ExactVector> gamma;
};

/// The map over the rationals, moved onto the constraints of T; none if it cannot be.
std::optional<ExactMap> aux_exact_map(const ExactSet &S, const ExactSet &T, const HeldMap &map) {
    const std::vector<ExactVector> N = aux_exact(map.N), gamma = aux_exact(map.gamma);
    std::optional<ExactVector> beta = aux_moved(S, T, N, aux_exact({map.beta}).front(), {});
    if (!beta) {
        return std::nullopt;
    }
    ExactMap out{std::move(*beta), {}};
    for (std::size_t l = 0; l < S.m; ++l) {
        std::optional<ExactVector> row = aux_moved(S, T, N, gamma[l], l);
        if (!row) {
            return std::nullopt;
        }
        out.gamma.push_back(std::move(*row));
    }
    return out;
}

/// Whether the points of the map are at most reach from those of S in every coordinate.
bool aux_near(const ExactSet &S, const ExactSet &T, const ExactMap &map,
              const std::vector<ExactVector> &M, const Q &reach) {
    for (std::size_t i = 0; i < T.n; ++i) {
        if (!(aux_miss(S, T, i, map.beta, map.gamma, M[i]) <= reach)) {
            return false;
        }
    }
    return true;
}

/// The held set over the rationals, moved by its shift.
ExactSet aux_exact_set(const HeldSet &S) {
    ExactSet out = S.members.empty() ? priv_exact_set(S.set) : priv_exact_set(S.members);
    for (std::size_t i = 0; i < S.shift.size(); ++i) {
        out.c[i] = out.c[i] + Q::from_double(S.shift[i]);
    }
    return out;
}


// Zonotopes with a proof --------------------------------------------------------------------------

/// A map of zeros from m1 factors and p1 constraints to m2 factors, p2 constraints and n
/// coordinates, for factors of the size one.
HeldMap aux_no_map(std::size_t n, std::size_t m2, std::size_t p2, std::size_t m1, std::size_t p1) {
    const std::vector<double> weights(p1);
    const Rows bounds(m2, weights);
    HeldMap map{std::vector<double>(m2),
                Rows(m1, std::vector<double>(m2)),
                Rows(n, weights),
                Rows(p2, weights),
                bounds,
                bounds,
                std::vector<double>(m2, 1.0)};
    return map;
}

/// The maps of the sets into T; Error::solver_issue if the solver finds none.
std::vector<HeldMap> aux_maps(const HostConZonotope &T, const std::vector<HeldSet> &sets) {
    std::vector<HeldMap> maps;
    maps.reserve(sets.size());
    for (const HeldSet &S : sets) {
        std::optional<HeldMap> map = priv_held_map(S, T);
        if (!map) {
            CORA_FAIL(Error::solver_issue, "no map proves that the zonotope holds the sets");
        }
        maps.push_back(std::move(*map));
    }
    return maps;
}

/// How far each of the m generators must grow for the maps, beyond what the solver's tolerance
/// explains.
std::vector<double> aux_growth(const std::vector<HeldMap> &maps, std::size_t m) {
    std::vector<double> growth(m, 1.0);
    for (const HeldMap &map : maps) {
        for (std::size_t j = 0; j < m; ++j) {
            if (map.sizes[j] > 1.0 + kPointsProved / 4) {
                growth[j] = std::max(growth[j], map.sizes[j]);
            }
        }
    }
    return growth;
}

std::vector<double> aux_times(std::vector<double> values, double by) {
    for (double &v : values) {
        v *= by;
    }
    return values;
}

/// The sum of R and S; its center is moved exactly.
HeldSet aux_sum(const Zonotope &R, const Zonotope &S) {
    const Zonotope both(R.center(), Tensor::concat({R.generators(), S.generators()}, 0));
    return {priv_host_con_zonotope(ConZonotope(both)), {}, S.center().data()};
}

/// The zonotope with its generators growth[j] times as long.
Zonotope aux_grown(const Zonotope &Z, const std::vector<double> &growth) {
    if (std::ranges::all_of(growth, [](double g) { return g == 1.0; })) {
        return Z;
    }
    return Zonotope(Z.center(), Z.generators().multiply(
                                    Tensor::like(Z.center(), growth, {int64_t(growth.size()), 1})));
}

/// Whether the maps prove that Z, its generators grown by these factors, holds every set.
bool aux_all_proved(const Zonotope &Z, const std::vector<HeldSet> &sets,
                    const std::vector<HeldMap> &maps, const std::vector<double> &growth) {
    const HostConZonotope T = priv_host_con_zonotope(ConZonotope(Z));
    const double reach = priv_held_reach(T);
    for (std::size_t k = 0; k < sets.size(); ++k) {
        if (!priv_held_proved(sets[k], T, reach, aux_shrunk(maps[k], growth))) {
            return false;
        }
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<HeldMap> priv_held_map(const HeldSet &S, const HostConZonotope &T,
                                     std::size_t scaled) {
    // 1. the program
    const Program P = aux_program(S, T, scaled);
    // 2. its solution
    const LinProgResult r = linprog(P.lp, false);
    // 3. none
    if (r.status != LinProgResult::Status::optimal) {
        return std::nullopt;
    }
    // 4. the map
    HeldMap map = scaled > 0 ? aux_map(P.at, r.x) : aux_polished(S, T, aux_map(P.at, r.x));
    // 5. and the cut
    map.cut = scaled > 0 ? std::clamp(r.x.back(), 0.0, 1.0) : 0.0;
    // 6. the constraints of S bound its factors
    return scaled > 0 || S.set.p == 0 ? map : aux_bounded(S.set, std::move(map));
}

HeldMap priv_held_in_box(HeldMap map, const HostConZonotope &T) {
    // 1. without constraints the factors are shortened
    if (T.p == 0) {
        return aux_shrunk(std::move(map), std::vector<double>(std::size_t(T.m), 1.0));
    }
    // 2. else moved towards the middle, which keeps the constraints
    const std::optional<ExactVector> middle = priv_middle_factors(T);
    return middle ? aux_mixed(std::move(map), *middle) : map;
}

double priv_held_reach(const HostConZonotope &T) {
    // 1. the largest coordinate of a point
    double size = 1.0;
    // 2. over the coordinates
    for (std::size_t i = 0; i < std::size_t(T.n); ++i) {
        double sum = std::abs(T.c[i]);
        for (std::size_t j = 0; j < std::size_t(T.m); ++j) {
            sum += std::abs(T.G[i * std::size_t(T.m) + j]);
        }
        size = std::max(size, sum);
    }
    // 3. the share of it
    return kPointsProved * size;
}

bool priv_held_proved(const HeldSet &held, const HostConZonotope &target, double reach,
                      const HeldMap &map) {
    // 1. the sets over the rationals
    const ExactSet S = aux_exact_set(held), T = priv_exact_set(target);
    // 2. the map over the rationals, on the constraints of T
    const std::optional<ExactMap> exact = aux_exact_map(S, T, map);
    // 3. in the unit box
    if (!exact || !aux_in_box(S, exact->beta, exact->gamma, aux_exact(map.P), aux_exact(map.Q))) {
        return false;
    }
    // 4. with points at most reach away
    return aux_near(S, T, *exact, aux_exact(map.M), Q::from_double(reach));
}

HeldMap priv_selection_map(const HostConZonotope &T, std::size_t block, std::size_t count) {
    // 1. the constraints: those of the first translate, then those of each other with its agreement
    const auto n = std::size_t(T.n), m = std::size_t(T.m), p = std::size_t(T.p);
    const std::size_t first = block == 0 ? 0 : p + (block - 1) * (p + n);
    // 2. no change yet
    HeldMap map = aux_no_map(n, m, p, m * count, p + (count - 1) * (p + n));
    // 3. every factor of the block is that of T
    for (std::size_t j = 0; j < m; ++j) {
        map.gamma[block * m + j][j] = 1.0;
    }
    // 4. its constraints are those of T
    for (std::size_t r = 0; r < p; ++r) {
        map.N[r][first + r] = 1.0;
    }
    // 5. its points are those of the first translate by the agreement
    for (std::size_t i = 0; block > 0 && i < n; ++i) {
        map.M[i][first + p + i] = -1.0;
    }
    // 6. the map
    return map;
}

HeldMap priv_identity_map(const HostConZonotope &S, std::size_t rows) {
    // 1. no change yet
    HeldMap map =
        aux_no_map(std::size_t(S.n), std::size_t(S.m), rows, std::size_t(S.m), std::size_t(S.p));
    // 2. every factor
    for (std::size_t j = 0; j < map.beta.size(); ++j) {
        map.gamma[j][j] = 1.0;
    }
    // 3. every constraint that is kept
    for (std::size_t r = 0; r < rows; ++r) {
        map.N[r][r] = 1.0;
    }
    // 4. the map
    return map;
}

bool priv_holds(const HostConZonotope &T, const HeldSet &S) {
    // 1. the map
    const std::optional<HeldMap> map = priv_held_map(S, T);
    // 2. its check, a map of rounding size over one moved into the unit box
    return map &&
           std::ranges::all_of(map->sizes,
                               [](double size) { return size <= 1.0 + kPointsProved; }) &&
           priv_held_proved(S, T, priv_held_reach(T), priv_held_in_box(*map, T));
}

Zonotope priv_proved_to_hold(const Zonotope &Z, const std::vector<HeldSet> &sets) {
    // 1. only while the programs are checked
    if (!linprog_checked()) {
        return Z;
    }
    // 2. the maps, and how far each generator must grow
    const std::vector<HeldMap> maps = aux_maps(priv_host_con_zonotope(ConZonotope(Z)), sets);
    const std::vector<double> growth = aux_growth(maps, std::size_t(Z.nr_generators()));
    // 3. the enlarged zonotope, with more room if rounding leaves too little
    for (const double room : {1.0, 1.0 + 0x1p-30, 1.0 + 0x1p-20, 1.0 + 0x1p-10}) {
        const std::vector<double> length = aux_times(growth, room);
        const Zonotope R = aux_grown(Z, length);
        if (aux_all_proved(R, sets, maps, length)) {
            return R;
        }
    }
    // 4. no proof
    CORA_FAIL(Error::solver_issue, "the zonotope is not proved to hold the sets");
}

ZonoBundle priv_proved_to_hold(const ZonoBundle &B, const std::vector<HeldSet> &sets) {
    // 1. only while the programs are checked
    if (!linprog_checked()) {
        return B;
    }
    // 2. the members
    std::vector<Zonotope> members;
    // 3. one by one
    for (const Zonotope &Z : B.zonotopes()) {
        members.push_back(priv_proved_to_hold(Z, sets));
    }
    // 4. their bundle
    return ZonoBundle(members);
}

Zonotope priv_proved_difference(const Zonotope &D, const Zonotope &S, const Zonotope &Z) {
    // 1. only while the programs are checked
    if (!linprog_checked()) {
        return D;
    }
    // 2. the map with the least cut of the difference
    const HostConZonotope T = priv_host_con_zonotope(ConZonotope(Z));
    const std::optional<HeldMap> map =
        priv_held_map(aux_sum(D, S), T, std::size_t(D.nr_generators()));
    // 3. cut beyond what the solver's tolerance explains
    const double cut = map && map->cut > kPointsProved / 4 ? map->cut : 0.0;
    const Zonotope R = cut > 0 ? Zonotope(D.center(), D.generators() * (1.0 - cut)) : D;
    // 4. the check
    if (!map ||
        !priv_held_proved(aux_sum(R, S), T, priv_held_reach(T), priv_held_in_box(*map, T))) {
        CORA_FAIL(Error::solver_issue, "the difference is not proved to lie in the set");
    }
    // 5. the difference
    return R;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
