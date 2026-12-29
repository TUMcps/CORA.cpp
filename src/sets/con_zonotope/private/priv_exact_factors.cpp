// priv_exact_factors - points of a constrained zonotope that exact factors prove
//
// The solver proposes factors x in the unit box with A x = b: those of a point p, or factors about
// the middle of the set (the mean of the points that minimize and maximize every factor). They
// satisfy the equations up to rounding, so those off the faces of the box are moved over the
// rationals until the equations hold; what is then checked in exact arithmetic is a proof. A point
// is proved by factors whose point is p, up to the tolerance. An interior point is proved by
// factors and, for every coordinate, a direction of the factors off the faces that keeps the
// constraints and moves the point along that axis alone; a set thinner than tol is refused.
//
// Syntax:
//           bool res = priv_point_proved(H, p, tol);
//           bool res = priv_points_proved(H, points);
//           bool res = priv_points_proved(members, H, points);
//           bool res = priv_interior_proved(H, tol);
//           bool res = priv_interior_proved(members, H, tol);
//           x = priv_point_factors(H, p);
//           ExactVector y = priv_repaired_factors(M, t, noise, x);
//
// Inputs:
//           H - a single constrained zonotope on the host
//           members - the zonotopes of a bundle, H their intersection (its offsets are rounded,
//             the proof takes the differences of the centers exactly)
//           p - a point (n values)
//           points - points (N, n)
//           tol - how far a coordinate of the point may lie from the set, outside_reach at a
//             tolerance of rounding size; the thickness that is refused
//
// Outputs:
//           res - whether it is proved; false proves nothing
//
// See also: ConZonotope::contains, ConZonotope::is_full_dim, exact_rational
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Matthias Althoff, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@conZonotope/contains_.m
// CORA: contSet/@conZonotope/isFullDim.m
// CORALean: Global/LinProg/Certify/Operations/HostContainsCertified.lean, MemberCertified.lean,
// CORALean: HostIsFullDimCertified.lean, InteriorCertified.lean, PointsCertified.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/con_zonotope/private/priv_exact_factors.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/exact_rational.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_require_proved.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;
using Qs = std::vector<Q>;

using Exact = ExactSet;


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

/// The rows of a row-major matrix of `rows` rows, read exactly.
std::vector<Qs> aux_rational_rows(const std::vector<double> &M, std::size_t rows, std::size_t m) {
    const Qs flat = aux_rationals(M);
    std::vector<Qs> out;
    out.reserve(rows);
    for (std::size_t i = 0; i < rows; ++i) {
        out.emplace_back(flat.begin() + std::ptrdiff_t(i * m),
                         flat.begin() + std::ptrdiff_t((i + 1) * m));
    }
    return out;
}

Q aux_abs(const Q &q) { return q.sign() < 0 ? -q : q; }

/// The sum of the products of a row and a vector.
Q aux_dot(const Qs &row, const Qs &x) {
    Q sum;
    for (std::size_t j = 0; j < row.size(); ++j) {
        sum = sum + row[j] * x[j];
    }
    return sum;
}

/// The factors off the faces of the unit box.
std::vector<std::size_t> aux_free(const Qs &x) {
    std::vector<std::size_t> free;
    for (std::size_t j = 0; j < x.size(); ++j) {
        if (aux_abs(x[j]) < Q(1)) {
            free.push_back(j);
        }
    }
    return free;
}

/// The columns `free` of the rows.
std::vector<Qs> aux_columns(const std::vector<Qs> &rows, const std::vector<std::size_t> &free) {
    std::vector<Qs> out;
    for (const Qs &row : rows) {
        Qs part;
        for (const std::size_t j : free) {
            part.push_back(row[j]);
        }
        out.push_back(std::move(part));
    }
    return out;
}


// The sets ----------------------------------------------------------------------------------------

/// Whether x are factors of the set: in the unit box and on every constraint.
bool aux_is_factor(const Exact &S, const Qs &x) {
    for (const Q &v : x) {
        if (!(aux_abs(v) <= Q(1))) {
            return false;
        }
    }
    for (std::size_t k = 0; k < S.b.size(); ++k) {
        if (!(aux_dot(S.A[k], x) - S.b[k]).is_zero()) {
            return false;
        }
    }
    return true;
}


// The solver --------------------------------------------------------------------------------------

/// The factors in the unit box with A x = b.
LinProg aux_box_program(std::size_t m, std::vector<double> A, std::vector<double> b) {
    LinProg lp;
    lp.n = int(m);
    lp.Aeq = std::move(A);
    lp.beq = std::move(b);
    lp.lb.assign(m, -1.0);
    lp.ub.assign(m, 1.0);
    return lp;
}

/// Factors of the point p as the solver finds them, none if it finds none.
std::optional<Qs> aux_point_hint(const HostConZonotope &H, const std::vector<double> &p) {
    const std::optional<std::vector<double>> x = priv_point_factors(H, p);
    return x ? std::optional(aux_rationals(*x)) : std::nullopt;
}

/// The factors, those within `noise` of a face of the unit box on it.
Qs aux_on_faces(Qs x, const Q &noise) {
    for (Q &v : x) {
        if (Q(1) - noise <= v) {
            v = Q(1);
        } else if (v <= noise - Q(1)) {
            v = Q(-1);
        }
    }
    return x;
}


// The proofs --------------------------------------------------------------------------------------

/// Whether x are factors of the set and their point is within `reach` of p.
bool aux_near(const Exact &S, const Qs &reach, const Qs &p, const Qs &x) {
    if (!aux_is_factor(S, x)) {
        return false;
    }
    for (std::size_t i = 0; i < S.n; ++i) {
        if (!(aux_abs(S.c[i] + aux_dot(S.G[i], x) - p[i]) <= reach[i])) {
            return false;
        }
    }
    return true;
}

/// How far each coordinate of the point q may miss the set: t, or its share of the size if more.
Qs aux_reach(const Qs &q, const Q &t) {
    const Q share = std::min(t, Q(100) * Q::pow2(-52));
    Qs reach;
    for (const Q &v : q) {
        reach.push_back(std::max(t, share * aux_abs(v)));
    }
    return reach;
}

/// The equations of the constraints and of the point q.
std::pair<std::vector<Qs>, Qs> aux_point_rows(const Exact &S, const Qs &q) {
    std::vector<Qs> rows = S.A;
    rows.insert(rows.end(), S.G.begin(), S.G.end());
    Qs offsets = S.b;
    for (std::size_t i = 0; i < S.n; ++i) {
        offsets.push_back(q[i] - S.c[i]);
    }
    return {rows, offsets};
}

/// Whether the factors x moved onto the rows M x = t, those near a face as they are or on it, prove
/// the point p.
bool aux_near_repaired(const Exact &S, const Qs &reach, const Qs &p, const std::vector<Qs> &M,
                       const Qs &t, const Qs &x) {
    return aux_near(S, reach, p, priv_repaired_factors(M, t, Q(), x)) ||
           aux_near(S, reach, p, priv_repaired_factors(M, t, Q::pow2(-40), x));
}

/// Whether a direction of the factors off the faces keeps the constraints, moves the point along
/// the axis i alone, and leaves the unit box after no step up to tol.
bool aux_moves(const Exact &S, const Qs &y, const std::vector<std::size_t> &free, std::size_t i,
               const Q &tol) {
    std::vector<Qs> rows = S.A;
    rows.insert(rows.end(), S.G.begin(), S.G.end());
    Qs t(rows.size());
    t[S.A.size() + i] = Q(1);
    // a solution is exact, and moves no factor on a face
    const std::optional<Qs> d = exact_solve(aux_columns(rows, free), t, free.size());
    if (!d) {
        return false;
    }
    for (std::size_t a = 0; a < free.size(); ++a) {
        if (!(aux_abs(y[free[a]]) + tol * aux_abs((*d)[a]) <= Q(1))) {
            return false;
        }
    }
    return true;
}

/// Whether the factors x, moved onto the constraints, prove an interior point.
bool aux_interior(const Exact &S, double tol, const Qs &x) {
    const Qs y = priv_repaired_factors(S.A, S.b, Q::pow2(-30), x);
    if (!aux_is_factor(S, y)) {
        return false;
    }
    const std::vector<std::size_t> free = aux_free(y);
    for (std::size_t i = 0; i < S.n; ++i) {
        if (!aux_moves(S, y, free, i, Q::from_double(tol))) {
            return false;
        }
    }
    return true;
}

/// Whether the factors x, moved onto the constraints and the point p or onto the constraints
/// alone, prove a point of S within `reach` of p.
bool aux_member(const Exact &S, const Qs &reach, const Qs &p, const Qs &x) {
    const auto [rows, offsets] = aux_point_rows(S, p);
    return aux_near_repaired(S, reach, p, rows, offsets, x) ||
           aux_near_repaired(S, reach, p, S.A, S.b, x);
}

/// Whether every point (N, n) is proved near S by the solver's factors in H.
bool aux_members(const Exact &S, const HostConZonotope &H, const Tensor &points) {
    const std::vector<double> all = points.data();
    const Q tol = Q::from_double(kPointsProved);
    for (auto at = all.begin(); at != all.end(); at += H.n) {
        const std::vector<double> p(at, at + H.n);
        const std::optional<Qs> x = aux_point_hint(H, p);
        const Qs q = aux_rationals(p);
        // the tolerance, or that share of a coordinate
        Qs reach;
        for (const Q &v : q) {
            reach.push_back(tol * std::max(Q(1), aux_abs(v)));
        }
        if (!x || !aux_member(S, reach, q, *x)) {
            return false;
        }
    }
    return true;
}

std::size_t aux_nr_factors(const std::vector<Zonotope> &members) {
    std::size_t m = 0;
    for (const Zonotope &Z : members) {
        m += std::size_t(Z.nr_generators());
    }
    return m;
}

/// The generators of Z times the sign, one row per coordinate of m factors, those of Z from the
/// factor `first`.
std::vector<Qs> aux_member_rows(const Zonotope &Z, std::size_t m, std::size_t first,
                                const Q &sign) {
    const auto n = std::size_t(Z.dim()), count = std::size_t(Z.nr_generators());
    const std::vector<double> G = count == 0 ? std::vector<double>{} : Z.generators().data();
    std::vector<Qs> rows(n, Qs(m));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < count; ++j) {
            rows[i][first + j] = sign * Q::from_double(G[j * n + i]);
        }
    }
    return rows;
}

/// The constraints of S that the members after the first have the points of the first.
void aux_agreements(ExactSet &S, const std::vector<Zonotope> &members) {
    auto first = std::size_t(members.front().nr_generators());
    for (std::size_t k = 1; k < members.size(); ++k) {
        const Qs c = aux_rationals(members[k].center().data());
        std::vector<Qs> rows = aux_member_rows(members[k], S.m, first, Q(-1));
        for (std::size_t i = 0; i < S.n; ++i) {
            // the first generators minus those of the member
            std::copy(S.G[i].begin(), S.G[i].begin() + members.front().nr_generators(),
                      rows[i].begin());
            S.A.push_back(std::move(rows[i]));
            S.b.push_back(c[i] - S.c[i]);
        }
        first += std::size_t(members[k].nr_generators());
    }
}

/// The costs of the least and the largest value of each of the m factors.
std::vector<std::vector<double>> aux_both_ends(std::size_t m) {
    std::vector<std::vector<double>> costs;
    for (std::size_t j = 0; j < m; ++j) {
        for (const double s : {1.0, -1.0}) {
            costs.emplace_back(m, 0.0);
            costs.back()[j] = s;
        }
    }
    return costs;
}

/// The mean of the solutions; none if a program has none.
std::optional<Qs> aux_mean(const std::vector<LinProgResult> &results, std::size_t m) {
    Qs mean(m);
    for (const LinProgResult &r : results) {
        if (r.status != LinProgResult::Status::optimal) {
            return std::nullopt;
        }
        for (std::size_t j = 0; j < m; ++j) {
            mean[j] = mean[j] + Q::from_double(r.x[j]);
        }
    }
    for (Q &v : mean) {
        v = v / Q(std::int64_t(results.size()));
    }
    return mean;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ExactSet priv_exact_set(const HostConZonotope &H) {
    // 1. the sizes
    const auto n = std::size_t(H.n), m = std::size_t(H.m), p = std::size_t(H.p);
    // 2. the values, read exactly
    return {n,
            m,
            aux_rationals(H.c),
            aux_rational_rows(H.G, n, m),
            p == 0 ? std::vector<Qs>{} : aux_rational_rows(H.A(), p, m),
            p == 0 ? Qs{} : aux_rationals(H.b())};
}

ExactSet priv_exact_set(const std::vector<Zonotope> &members) {
    // 1. the factors of all members
    ExactSet S;
    S.n = std::size_t(members.front().dim());
    S.m = aux_nr_factors(members);
    // 2. the points of the first member
    S.c = aux_rationals(members.front().center().data());
    S.G = aux_member_rows(members.front(), S.m, 0, Q(1));
    // 3. the others have the same points, one constraint per coordinate
    aux_agreements(S, members);
    // 4. the set
    return S;
}

std::optional<ExactVector> priv_middle_factors(const HostConZonotope &H) {
    // 1. the number of factors
    const auto m = std::size_t(H.m);
    // 2. a set without any
    if (m == 0) {
        return Qs{};
    }
    // 3. the factors at both ends of every factor
    const std::vector<LinProgResult> ends =
        linprog(aux_box_program(m, H.A(), H.b()), aux_both_ends(m), false);
    // 4. their mean
    return aux_mean(ends, m);
}

ExactVector priv_repaired_factors(const std::vector<ExactVector> &M, const ExactVector &t,
                                  const ExactRational &noise, ExactVector x) {
    // 1. the factors near a face on it
    x = aux_on_faces(std::move(x), noise);
    // 2. the others
    const std::vector<std::size_t> free = aux_free(x);
    // 3. room for what the equations miss
    Qs miss;
    miss.reserve(t.size());
    // 4. of every equation
    for (std::size_t k = 0; k < t.size(); ++k) {
        miss.push_back(t[k] - aux_dot(M[k], x));
    }
    // 5. met by the others, if they can
    if (const std::optional<Qs> d = exact_solve(aux_columns(M, free), miss, free.size())) {
        for (std::size_t a = 0; a < free.size(); ++a) {
            x[free[a]] = x[free[a]] + (*d)[a];
        }
    }
    // 6. the moved factors
    return x;
}

std::optional<std::vector<double>> priv_point_factors(const HostConZonotope &H,
                                                      const std::vector<double> &p) {
    // 1. a set without factors
    if (H.m == 0) {
        return std::vector<double>{};
    }
    // 2. the constraints, then the rows G x = p - c
    std::vector<double> A = H.A(), b = H.b();
    A.insert(A.end(), H.G.begin(), H.G.end());
    // 3. their offsets
    for (std::size_t i = 0; i < p.size(); ++i) {
        b.push_back(p[i] - H.c[i]);
    }
    // 4. the solver's factors
    LinProgResult r = linprog(aux_box_program(std::size_t(H.m), std::move(A), std::move(b)), false);
    return r.status == LinProgResult::Status::optimal ? std::optional(std::move(r.x))
                                                      : std::nullopt;
}

bool priv_point_proved(const HostConZonotope &H, const std::vector<double> &p, double tol) {
    // 1. the solver's factors of the point
    const std::optional<Qs> x = aux_point_hint(H, p);
    // 2. how far each coordinate may miss the set
    const Qs q = aux_rationals(p);
    // 3. what the factors prove
    return x && aux_member(priv_exact_set(H), aux_reach(q, Q::from_double(tol)), q, *x);
}

bool priv_points_proved(const HostConZonotope &H, const Tensor &points) {
    // 1. the points of the set, read exactly
    return aux_members(priv_exact_set(H), H, points);
}

bool priv_points_proved(const std::vector<Zonotope> &members, const HostConZonotope &H,
                        const Tensor &points) {
    // 1. the points of the intersection of the members, read exactly
    return aux_members(priv_exact_set(members), H, points);
}

bool priv_interior_proved(const HostConZonotope &H, double tol) {
    // 1. factors about the middle of the set
    const std::optional<Qs> x = priv_middle_factors(H);
    // 2. what they prove
    return x && aux_interior(priv_exact_set(H), tol, *x);
}

bool priv_interior_proved(const std::vector<Zonotope> &members, const HostConZonotope &H,
                          double tol) {
    // 1. factors about the middle of the intersection
    const std::optional<Qs> x = priv_middle_factors(H);
    // 2. what they prove of the members, read exactly
    return x && aux_interior(priv_exact_set(members), tol, *x);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
