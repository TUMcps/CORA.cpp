// priv_exact_shadow - verdicts on spectrahedral shadows that exact arithmetic proves
//
// Variables that the solver proposes solve the matrix inequality up to rounding. They are taken as
// they are or moved over the rationals onto the equalities and the inequalities they meet; the
// inequality is then tested exactly by symmetric elimination. A point is proved by variables that
// solve it and give the point up to `reach`; an interior point by variables and, for every
// coordinate, a direction of them that keeps the equalities and moves the point along that axis
// alone, of which a step of tol either way solves it too. A zonotope around the set is the image of
// the proved ranges of the variables; what the rounding of its center and generators loses is one
// more generator per coordinate.
//
// Syntax:
//           std::vector<std::vector<double>> hints = priv_shadow_hints(S, rows, beta);
//           bool res = priv_shadow_contains(S, rows, hints, p, reach);
//           std::optional<std::vector<double>> hint = priv_shadow_middle(S, rows);
//           bool res = priv_shadow_interior(S, rows, hint, tol);
//           bool res = priv_shadow_point(S, rows, hint, p, tol);
//           auto Z = priv_shadow_zonotope(S, rows);
//
// Inputs:
//           S - a spectrahedral shadow with a variable
//           rows - the linear rows of its inequality (priv_shadow_rows)
//           beta - variables that the solver found (m)
//           hint - variables that are proposed for the proof (m)
//           hints - several of them
//           p - a point (n)
//           reach - how far the point may lie from the set, per coordinate
//           tol - the thickness that is refused; the distance from the point
//
// Outputs:
//           res - whether it is proved; false proves nothing
//           Z - the center and the generators of the zonotope, none without a proof
//
// See also: SpectraShadow::contains, SpectraShadow::is_full_dim, SpectraShadow::zonotope

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/contains_.m
// CORA: contSet/@spectraShadow/isFullDim.m
// CORA: contSet/@spectraShadow/representsa_.m
// CORA: contSet/@spectraShadow/zonotope.m
// CORALean: ContSet/SpectraShadow/Float/Operations/ContainsCertified.lean, InteriorCertified.lean,
// CORALean: PointCertified.lean, ZonotopeCertified.lean, LmiHolds.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/spectra_shadow/private/priv_exact_shadow.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "global/exact_rational.h"
#include "global/priv_linprog.h"
#include "sets/polytope/private/priv.h"
#include "sets/spectra_shadow/private/priv_dual_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;
using Qs = std::vector<Q>;


// Rationals ---------------------------------------------------------------------------------------

/// The doubles read exactly.
Qs aux_rationals(const std::vector<double> &v) {
    Qs out;
    out.reserve(v.size());
    for (const double x : v) {
        out.push_back(Q::from_double(x));
    }
    return out;
}

Q aux_abs(const Q &q) { return q.sign() < 0 ? -q : q; }

/// The rational rounded to a double by rat_up of its size.
double aux_round(const Q &q) { return q.sign() < 0 ? -(-q).rat_up() : q.rat_up(); }


// The shadow --------------------------------------------------------------------------------------

/// The numbers of a shadow over the rationals: the matrices (m + 1, k, k), c (n) and G (m, n).
struct Exact {
    Qs A, c, G;
    std::size_t k = 0, m = 0, n = 0;

    /// The entry i of the generator l.
    const Q &g(std::size_t l, std::size_t i) const { return G[l * n + i]; }
};

Exact aux_exact(const SpectraShadow &S) {
    return {aux_rationals(priv_host(S.A())),          aux_rationals(priv_host(S.c())),
            aux_rationals(priv_host(S.generators())), std::size_t(S.A().size(1)),
            std::size_t(S.num_generators()),          std::size_t(S.dim())};
}

/// Whether the variables solve the inequality: A_0 + sum beta_l A_l symmetric and positive
/// semi-definite.
bool aux_solves(const Exact &S, const Qs &beta) {
    std::vector<Qs> M(S.k, Qs(S.k));
    for (std::size_t i = 0; i < S.k; ++i) {
        for (std::size_t j = 0; j < S.k; ++j) {
            M[i][j] = S.A[i * S.k + j];
            for (std::size_t l = 0; l < S.m; ++l) {
                const Q &a = S.A[((l + 1) * S.k + i) * S.k + j];
                M[i][j] = a.is_zero() ? M[i][j] : M[i][j] + beta[l] * a;
            }
        }
    }
    // symmetric, then the elimination
    for (std::size_t i = 0; i < S.k; ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            if (M[i][j] != M[j][i]) {
                return false;
            }
        }
    }
    return !exact_negative_direction(std::move(M));
}

/// Whether the variables solve the inequality and give a point at most `reach` from p.
bool aux_near(const Exact &S, const Qs &beta, const Qs &p, const Q &reach) {
    for (std::size_t i = 0; i < S.n; ++i) {
        Q x = S.c[i] - p[i];
        for (std::size_t l = 0; l < S.m; ++l) {
            x = x + S.g(l, i) * beta[l];
        }
        if (!(aux_abs(x) <= reach)) {
            return false;
        }
    }
    return aux_solves(S, beta);
}

/// The variables x moved so that the equalities hold and the inequalities that they miss, or meet
/// up to `noise`, hold with equality; x where that has no solution.
Qs aux_moved(const HostH &H, const Q &noise, const Qs &x) {
    std::vector<Qs> rows;
    Qs miss;
    const auto add = [&](const std::vector<double> &row, double b, bool always) {
        Qs a = aux_rationals(row);
        Q left = Q::from_double(b);
        for (std::size_t l = 0; l < a.size(); ++l) {
            left = left - a[l] * x[l];
        }
        if (always || left <= noise) {
            rows.push_back(std::move(a));
            miss.push_back(left);
        }
    };
    for (std::size_t r = 0; r < H.be.size(); ++r) {
        add(H.Ae[r], H.be[r], true);
    }
    for (std::size_t r = 0; r < H.b.size(); ++r) {
        add(H.A[r], H.b[r], false);
    }
    const std::optional<Qs> d = exact_solve(rows, miss, x.size());
    if (!d) {
        return x;
    }
    // moved
    Qs out;
    for (std::size_t l = 0; l < x.size(); ++l) {
        out.push_back(x[l] + (*d)[l]);
    }
    return out;
}

/// Variables that keep the equalities and move the point along the axis i alone, if there are any.
std::optional<Qs> aux_axis(const Exact &S, const HostH &H, std::size_t i) {
    std::vector<Qs> rows;
    for (const std::vector<double> &a : H.Ae) {
        rows.push_back(aux_rationals(a));
    }
    Qs t(rows.size() + S.n);
    t[rows.size() + i] = Q(1);
    for (std::size_t k = 0; k < S.n; ++k) {
        Qs row;
        for (std::size_t l = 0; l < S.m; ++l) {
            row.push_back(S.g(l, k));
        }
        rows.push_back(std::move(row));
    }
    return exact_solve(rows, t, S.m);
}


// Variables ---------------------------------------------------------------------------------------

/// Variables at which A(beta) - s I is positive semi-definite for the largest s <= 1, if the solver
/// finds them.
std::optional<std::vector<double>> aux_inner(const SpectraShadow &S) {
    // the inequality with one more variable s of the matrix -I
    const std::size_t k = std::size_t(S.A().size(1)), m = std::size_t(S.num_generators());
    std::vector<double> A = priv_host(S.A());
    A.resize(A.size() + k * k, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
        A[A.size() - k * k + i * k + i] = -1.0;
    }
    LinProg lp;
    lp.n = int(m + 1);
    lp.f.assign(m + 1, 0.0);
    lp.f[m] = -1.0;
    lp.Aineq = std::vector<double>(m + 1, 0.0);
    lp.Aineq[m] = 1.0;
    lp.bineq = {1.0};
    try {
        const ShadowOptimum r =
            priv_minimize(Tensor::like(S.c(), A, {int64_t(m + 2), int64_t(k), int64_t(k)}), lp);
        if (r.status == ShadowOptimum::Status::optimal) {
            return std::vector<double>(r.x.begin(), r.x.begin() + std::ptrdiff_t(m));
        }
    } catch (const Error &) {
        return std::nullopt; // no hint: the caller proves nothing
    }
    return std::nullopt;
}

/// The program of the rows with the variables at most 1 from beta.
LinProg aux_around(const ShadowRows &rows, const std::vector<double> &beta) {
    LinProg lp = priv_shadow_program(rows);
    for (const double b : beta) {
        lp.lb.push_back(b - 1.0);
        lp.ub.push_back(b + 1.0);
    }
    return lp;
}

/// The middle and the half width of the proved range of every variable, zero for one that moves
/// nothing; none if one is not proved bounded.
std::optional<std::pair<Qs, Qs>> aux_ranges(const SpectraShadow &S, const ShadowRows &rows) {
    const Exact E = aux_exact(S);
    const LinProg lp = priv_shadow_program(rows);
    std::vector<double> identity(E.m * E.m, 0.0);
    for (std::size_t l = 0; l < E.m; ++l) {
        identity[l * E.m + l] = 1.0;
    }
    // the least sign beta_l that is proved, by the rows or by a matrix
    const auto lower = [&](std::size_t l, double sign) {
        if (!rows.linear) {
            const std::optional<ShadowDual> Y = priv_variable_dual(S, l, -sign);
            return Y ? 0.0 - priv_variable_bound(S, *Y) : -std::numeric_limits<double>::infinity();
        }
        std::vector<double> d(E.m, 0.0);
        d[l] = sign;
        return linprog(lp, identity, std::vector<double>(E.m, 0.0), {d}).front().lower;
    };
    std::pair<Qs, Qs> out;
    for (std::size_t l = 0; l < E.m; ++l) {
        const auto g = E.G.begin() + std::ptrdiff_t(l * E.n);
        if (std::all_of(g, g + std::ptrdiff_t(E.n), [](const Q &x) { return x.is_zero(); })) {
            out.first.emplace_back();
            out.second.emplace_back();
            continue;
        }
        // at most -a, at least b
        const double a = lower(l, -1.0), b = lower(l, 1.0);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            return std::nullopt;
        }
        const Q qa = Q::from_double(a), qb = Q::from_double(b), half = Q::pow2(-1);
        out.first.push_back((qb - qa) * half);
        out.second.push_back((-qa - qb) * half);
    }
    return out;
}

/// The mean of the ends of every variable about beta; beta where one has none.
std::vector<double> aux_mean_of_ends(const ShadowRows &rows, const std::vector<double> &beta) {
    std::vector<std::vector<double>> costs;
    for (std::size_t l = 0; l < 2 * beta.size(); ++l) {
        costs.emplace_back(beta.size(), 0.0);
        costs.back()[l / 2] = l % 2 == 0 ? 1.0 : -1.0;
    }
    std::vector<double> mean(beta.size(), 0.0);
    for (const LinProgResult &r : linprog(aux_around(rows, beta), costs, false)) {
        if (r.status != LinProgResult::Status::optimal) {
            return beta;
        }
        for (std::size_t l = 0; l < mean.size(); ++l) {
            mean[l] += r.x[l] / double(costs.size());
        }
    }
    return mean;
}


// Points ------------------------------------------------------------------------------------------

/// Whether a step along the axis i, both ways, stays in the set of the variables y.
bool aux_both_ways(const Exact &E, const HostH &H, const Qs &y, std::size_t i, const Q &step) {
    const std::optional<Qs> d = aux_axis(E, H, i);
    if (!d) {
        return false;
    }
    Qs up = y, down = y;
    for (std::size_t l = 0; l < E.m; ++l) {
        up[l] = y[l] + step * (*d)[l];
        down[l] = y[l] - step * (*d)[l];
    }
    return aux_solves(E, up) && aux_solves(E, down);
}

/// Whether no point of the set lies farther than t from p along the axis i, on the side `sign`.
bool aux_ends_at(const SpectraShadow &S, const std::vector<double> &p, std::size_t i, double sign,
                 const Q &t) {
    std::vector<double> e(p.size(), 0.0);
    e[i] = sign;
    const double value = priv_support(S, e).value;
    return std::isfinite(value) && Q::from_double(value) - Q::from_double(sign * p[i]) <= t;
}


// The zonotope ------------------------------------------------------------------------------------

/// A center (n), generators (m, n) and what their rounding may be off per coordinate (n).
struct Image {
    std::vector<double> c, G, off;
};

/// The image of the box of the variables, exact and then rounded; none if a bound overflows.
std::optional<Image> aux_image(const Exact &E, const Qs &mid, const Qs &rad) {
    Image out;
    out.G.assign(E.m * E.n, 0.0);
    for (std::size_t i = 0; i < E.n; ++i) {
        Q center = E.c[i];
        for (std::size_t l = 0; l < E.m; ++l) {
            center = center + E.g(l, i) * mid[l];
        }
        out.c.push_back(aux_round(center));
        Q off = aux_abs(center - Q::from_double(out.c.back()));
        // the generators, each with its error
        for (std::size_t l = 0; l < E.m; ++l) {
            const Q g = E.g(l, i) * rad[l];
            out.G[l * E.n + i] = aux_round(g);
            off = off + aux_abs(g - Q::from_double(out.G[l * E.n + i]));
        }
        out.off.push_back(0.0 - cora::detail::priv_round_down(-off));
        if (!std::isfinite(out.off.back())) {
            return std::nullopt;
        }
    }
    return out;
}

/// The generators that are not zero, those of the rounding last.
std::vector<double> aux_generators(const Image &Z) {
    const std::size_t n = Z.c.size();
    std::vector<double> kept;
    for (auto g = Z.G.begin(); g != Z.G.end(); g += std::ptrdiff_t(n)) {
        if (std::any_of(g, g + std::ptrdiff_t(n), [](double v) { return v != 0.0; })) {
            kept.insert(kept.end(), g, g + std::ptrdiff_t(n));
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (Z.off[i] != 0.0) {
            kept.resize(kept.size() + n, 0.0);
            kept[kept.size() - n + i] = Z.off[i];
        }
    }
    return kept;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<double>> priv_shadow_hints(const SpectraShadow &S, const ShadowRows &rows,
                                                   const std::vector<double> &beta) {
    // 1. the variables themselves
    std::vector<std::vector<double>> hints{beta};
    const auto inner = rows.linear ? std::nullopt : aux_inner(S);
    // 2. nothing to move toward
    if (!inner) {
        return hints;
    }
    // 3. moved toward variables inside the inequality
    for (const double share : {0x1p-36, 0x1p-30, 0x1p-25}) {
        hints.push_back(beta);
        for (std::size_t l = 0; l < beta.size(); ++l) {
            hints.back()[l] += share * ((*inner)[l] - beta[l]);
        }
    }
    // 4. all of them
    return hints;
}

double priv_shadow_reach(const std::vector<double> &p, double tol) {
    // 1. the size of the point
    double size = 0.0;
    // 2. its largest coordinate
    for (const double x : p) {
        size = std::max(size, std::abs(x));
    }
    // 3. the accuracy there
    return std::max(tol, numerics::kSemidefAccept * (1.0 + size));
}

bool priv_shadow_contains(const SpectraShadow &S, const ShadowRows &rows,
                          const std::vector<std::vector<double>> &hints,
                          const std::vector<double> &p, double reach) {
    // 1. over the rationals
    const Exact E = aux_exact(S);
    const Qs q = aux_rationals(p);
    const Q r = Q::from_double(reach);
    // 2. every proposal as it is, and moved onto the rows
    return std::any_of(hints.begin(), hints.end(), [&](const std::vector<double> &hint) {
        const Qs x = aux_rationals(hint);
        return aux_near(E, x, q, r) || aux_near(E, aux_moved(rows.H, Q(), x), q, r) ||
               aux_near(E, aux_moved(rows.H, Q::pow2(-30), x), q, r);
    });
}

std::optional<std::vector<double>> priv_shadow_middle(const SpectraShadow &S,
                                                      const ShadowRows &rows) {
    // 1. with blocks left, the variables that are farthest inside
    if (!rows.linear) {
        return aux_inner(S);
    }
    // 2. else the mean of the ends of every variable about one of the solutions
    const std::optional<std::vector<double>> beta = priv_feasible(S);
    return beta ? std::optional(aux_mean_of_ends(rows, *beta)) : std::nullopt;
}

bool priv_shadow_interior(const SpectraShadow &S, const ShadowRows &rows,
                          const std::vector<double> &hint, double tol) {
    // 1. the variables on the equalities
    const Exact E = aux_exact(S);
    const Q step = Q::from_double(tol);
    const Qs y = aux_moved(rows.H, Q(), aux_rationals(hint));
    // 2. which solve the inequality
    if (step.sign() <= 0 || !aux_solves(E, y)) {
        return false;
    }
    // 3. a step along every axis, both ways: what lies between them is a neighborhood
    for (std::size_t i = 0; i < E.n; ++i) {
        if (!aux_both_ways(E, rows.H, y, i, step)) {
            return false;
        }
    }
    // 4. an interior point
    return true;
}

bool priv_shadow_point(const SpectraShadow &S, const ShadowRows &rows,
                       const std::vector<double> &hint, const std::vector<double> &p, double tol) {
    // 1. a point of the set near p
    if (!priv_shadow_contains(S, rows, priv_shadow_hints(S, rows, hint), p, tol)) {
        return false;
    }
    // 2. no point farther from it along an axis
    const Q t = Q::from_double(tol);
    // 3. axis by axis
    for (std::size_t i = 0; i < p.size(); ++i) {
        if (!aux_ends_at(S, p, i, 1.0, t) || !aux_ends_at(S, p, i, -1.0, t)) {
            return false;
        }
    }
    // 4. all of them are
    return true;
}

std::optional<std::pair<std::vector<double>, std::vector<double>>>
priv_shadow_zonotope(const SpectraShadow &S, const ShadowRows &rows) {
    // 1. the ranges of the variables
    const auto ranges = aux_ranges(S, rows);
    // 2. a variable without bounds
    if (!ranges) {
        return std::nullopt;
    }
    // 3. the image of the box, and what its rounding may be off
    const std::optional<Image> Z = aux_image(aux_exact(S), ranges->first, ranges->second);
    // 4. a bound that overflows
    if (!Z) {
        return std::nullopt;
    }
    // 5. the generators that are not zero
    return std::pair{Z->c, aux_generators(*Z)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
