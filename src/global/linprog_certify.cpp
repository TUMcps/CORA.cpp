// linprog_certify - what an exact check proves of the answers of linprog
//
// The solver branches on rounded values, so nothing it returns is trusted: each answer is checked
// in exact rational arithmetic and only what the check proves is kept. A lower bound of the cost
// over the feasible set comes from the multipliers by weak duality with the bounds of the
// variables, c'x >= -y'bineq - z'beq + sum_j min r_j x_j, r = c + Aineq'y + Aeq'z (y clamped at 0);
// a column whose r_j has no bound to pay it is first repaired to r_j = 0 over the rationals
// (Gauss-Jordan on the rows the multipliers use, else with one more row, for a degenerate basis
// that misses a facet). The solver's point is kept if it is exactly feasible, its cost rounded up
// is the upper bound. Emptiness is the same lower bound for the cost 0 from the multipliers of a
// phase-1 program (a Farkas certificate), if positive, sought only where the solver found no point.
// A rational becomes a double by checked candidates (ratUp, its reciprocal, the rational cut to 53
// bits), the first on the right side.
//
// linprog_certify_affine checks functions d'(c + G x): the check takes G'd and d'c exactly.
//
// Syntax:
//           std::vector<LinProgCertificate> qs = linprog_certify(lp, costs);
//           qs = linprog_certify_affine(lp, G, c, directions);
//
// Inputs:
//           lp - the program: inequality and equality constraints and bounds (its cost is not used)
//           costs - the costs (n entries or none) to minimize over the constraints of lp
//           G - matrix, one row per entry of c, n columns, row-major
//           c - offset vector
//           directions - the directions d (one entry per row of G)
//
// Outputs:
//           qs - per cost: a lower bound of the cost on the feasible set, an exactly feasible
//             point and an upper bound of its cost, whether the set is proved empty, and the
//             solver's answer that was checked; a bound or the point is absent where unproved
//
// See also: linprog, exact_rational

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       21-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA trusts the solver's optimum
// CORALean: Global/LinProg/Certify/Operations/Certify.lean, CertifyExact.lean, CertifyAffine.lean
// CORA.cpp: coracpp/global/linprog_certify

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "global/exact_rational.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;
using Qs = std::vector<Q>;


// The program as the solver reads it --------------------------------------------------------------

/// The entry k of v, 0 where it is missing.
double aux_at(const std::vector<double> &v, std::size_t k) { return k < v.size() ? v[k] : 0.0; }

/// The number of inequality rows the solver reads: none without Aineq.
std::size_t aux_rows_ineq(const LinProg &lp) { return lp.Aineq.empty() ? 0 : lp.bineq.size(); }

/// The number of equality rows the solver reads: none without Aeq.
std::size_t aux_rows_eq(const LinProg &lp) { return lp.Aeq.empty() ? 0 : lp.beq.size(); }

/// A bound the solver counts: given and finite.
std::optional<double> aux_bound(const std::vector<double> &side, std::size_t j) {
    const double a = aux_at(side, j);
    if (side.empty() || !(-std::numeric_limits<double>::infinity() < a &&
                          a < std::numeric_limits<double>::infinity())) {
        return std::nullopt;
    }
    return a;
}

/// The program read exactly: the rows (row-major, n columns), the offsets and the finite bounds.
struct Exact {
    std::size_t n = 0, mi = 0, me = 0;
    Qs A, b, Ae, be;
    std::vector<std::optional<Q>> lo, hi;
};

/// The program lp read exactly, a missing entry 0.
Exact aux_exact(const LinProg &lp) {
    Exact E;
    E.n = std::size_t(lp.n);
    E.mi = aux_rows_ineq(lp);
    E.me = aux_rows_eq(lp);
    for (std::size_t k = 0; k < E.mi * E.n; ++k) {
        E.A.push_back(Q::from_double(aux_at(lp.Aineq, k)));
    }
    for (std::size_t k = 0; k < E.me * E.n; ++k) {
        E.Ae.push_back(Q::from_double(aux_at(lp.Aeq, k)));
    }
    for (std::size_t i = 0; i < E.mi; ++i) {
        E.b.push_back(Q::from_double(lp.bineq[i]));
    }
    for (std::size_t k = 0; k < E.me; ++k) {
        E.be.push_back(Q::from_double(lp.beq[k]));
    }
    // the bounds the solver counts
    for (std::size_t j = 0; j < E.n; ++j) {
        const std::optional<double> l = aux_bound(lp.lb, j), u = aux_bound(lp.ub, j);
        E.lo.push_back(l ? std::optional<Q>(Q::from_double(*l)) : std::nullopt);
        E.hi.push_back(u ? std::optional<Q>(Q::from_double(*u)) : std::nullopt);
    }
    return E;
}

/// The doubles read exactly, padded with 0 to size entries.
Qs aux_rationals(const std::vector<double> &v, std::size_t size) {
    Qs out;
    out.reserve(size);
    for (std::size_t k = 0; k < size; ++k) {
        out.push_back(Q::from_double(aux_at(v, k)));
    }
    return out;
}


// Weak duality ------------------------------------------------------------------------------------

/// The residual r_j = c_j + sum_i max(y_i, 0) Aineq_ij + sum_k z_k Aeq_kj of every column.
Qs aux_residual(const Exact &E, const Qs &c, const Qs &y, const Qs &z) {
    Qs r = c;
    for (std::size_t i = 0; i < E.mi; ++i) {
        if (y[i].sign() <= 0) {
            continue;
        }
        for (std::size_t j = 0; j < E.n; ++j) {
            r[j] = r[j] + y[i] * E.A[i * E.n + j];
        }
    }
    for (std::size_t k = 0; k < E.me; ++k) {
        for (std::size_t j = 0; j < E.n; ++j) {
            r[j] = r[j] + z[k] * E.Ae[k * E.n + j];
        }
    }
    return r;
}

/// The least r x_j over the bounds of variable j, none if there is none.
std::optional<Q> aux_column_min(const Exact &E, const Q &r, std::size_t j) {
    if (r.is_zero()) {
        return Q();
    }
    const std::optional<Q> &side = r.sign() > 0 ? E.lo[j] : E.hi[j];
    return side ? std::optional<Q>(r * *side) : std::nullopt;
}

/// The lower bound -y'bineq - z'beq + sum_j min r_j x_j of the multipliers y, z and their
/// residual r; none if a column has no minimum.
std::optional<Q> aux_dual_value(const Exact &E, const Qs &r, const Qs &y, const Qs &z) {
    Q value;
    for (std::size_t j = 0; j < E.n; ++j) {
        const std::optional<Q> term = aux_column_min(E, r[j], j);
        if (!term) {
            return std::nullopt;
        }
        value = value + *term;
    }
    // the offsets of the rows the multipliers weigh
    for (std::size_t i = 0; i < E.mi; ++i) {
        if (y[i].sign() > 0) {
            value = value - y[i] * E.b[i];
        }
    }
    for (std::size_t k = 0; k < E.me; ++k) {
        value = value - z[k] * E.be[k];
    }
    return value;
}


// The repair of the multipliers -------------------------------------------------------------------

/// A solution of M d = t over the rationals (M by rows, cols unknowns), the free unknowns 0; none
/// if the system has none. Gauss-Jordan elimination, untrusted.
std::optional<Qs> aux_solve_q(const std::vector<Qs> &M, const Qs &t, std::size_t cols) {
    // the augmented rows, reduced column by column
    std::vector<Qs> rows(M.size());
    for (std::size_t i = 0; i < M.size(); ++i) {
        rows[i] = M[i];
        rows[i].resize(cols);
        rows[i].push_back(t[i]);
    }
    std::vector<std::pair<std::size_t, std::size_t>> pivots;
    for (std::size_t c = 0; c < cols; ++c) {
        const std::size_t r = pivots.size();
        std::size_t p = r;
        while (p < rows.size() && rows[p][c].is_zero()) {
            ++p;
        }
        if (p == rows.size()) {
            continue;
        }
        // the pivot row scaled to 1 at c, the column cleared in every other row
        std::swap(rows[r], rows[p]);
        const Q pivot = rows[r][c];
        for (Q &a : rows[r]) {
            a = a / pivot;
        }
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const Q f = rows[i][c];
            if (i == r || f.is_zero()) {
                continue;
            }
            for (std::size_t k = 0; k <= cols; ++k) {
                rows[i][k] = rows[i][k] - f * rows[r][k];
            }
        }
        pivots.emplace_back(r, c);
    }
    // consistent only if every row left without a pivot reads 0 = 0
    for (std::size_t i = pivots.size(); i < rows.size(); ++i) {
        if (!rows[i][cols].is_zero()) {
            return std::nullopt;
        }
    }
    Qs d(cols);
    for (const auto &[i, c] : pivots) {
        d[c] = rows[i][cols];
    }
    return d;
}

/// Multipliers y, z and their residual r.
struct Multipliers {
    Qs y, z, r;
};

/// Whether a column of the residual r has no minimum.
bool aux_has_bad_column(const Exact &E, const Qs &r) {
    for (std::size_t j = 0; j < E.n; ++j) {
        if (!aux_column_min(E, r[j], j)) {
            return true;
        }
    }
    return false;
}

/// The multipliers y (clamped at 0) on the rows act and z moved so that the residual r of y, z is
/// zero on the columns not bounded on both sides (else on those without a minimum); none where the
/// system has no solution. Untrusted.
std::optional<Multipliers> aux_repair_on(const Exact &E, const Qs &c, Qs y, Qs z, const Qs &r,
                                         const std::vector<std::size_t> &act) {
    // the columns without a minimum and those that may lose it
    std::vector<std::size_t> bad, open;
    for (std::size_t j = 0; j < E.n; ++j) {
        if (!aux_column_min(E, r[j], j)) {
            bad.push_back(j);
        }
        if (!E.lo[j] || !E.hi[j]) {
            open.push_back(j);
        }
    }
    // the system of the columns cols on the rows act and the equalities
    const auto solve = [&](const std::vector<std::size_t> &cols) {
        std::vector<Qs> M;
        Qs t;
        for (const std::size_t j : cols) {
            Qs row;
            for (const std::size_t i : act) {
                row.push_back(E.A[i * E.n + j]);
            }
            for (std::size_t k = 0; k < E.me; ++k) {
                row.push_back(E.Ae[k * E.n + j]);
            }
            M.push_back(std::move(row));
            t.push_back(-r[j]);
        }
        return aux_solve_q(M, t, act.size() + E.me);
    };
    std::optional<Qs> d = solve(open);
    if (!d) {
        d = solve(bad);
    }
    if (!d) {
        return std::nullopt;
    }
    // the moved multipliers
    for (std::size_t a = 0; a < act.size(); ++a) {
        y[act[a]] = y[act[a]] + (*d)[a];
    }
    for (std::size_t k = 0; k < E.me; ++k) {
        z[k] = z[k] + (*d)[act.size() + k];
    }
    const Qs moved = aux_residual(E, c, y, z);
    return Multipliers{y, z, moved};
}

/// |q|.
Q aux_abs(const Q &q) { return q.sign() < 0 ? -q : q; }

/// Per column j without a minimum, the row outside act whose entry has the sign of -r_j and the
/// largest magnitude (the first of equal ones), if any: a facet the solver's basis left out.
std::vector<std::size_t> aux_extra_rows(const Exact &E, const Qs &r,
                                        const std::vector<std::size_t> &act) {
    std::vector<std::size_t> picks;
    const auto taken = [](const std::vector<std::size_t> &v, std::size_t i) {
        return std::find(v.begin(), v.end(), i) != v.end();
    };
    for (std::size_t j = 0; j < E.n; ++j) {
        if (aux_column_min(E, r[j], j)) {
            continue;
        }
        // the candidate rows, the one of the largest entry kept
        std::optional<std::size_t> best;
        for (std::size_t i = 0; i < E.mi; ++i) {
            const Q &a = E.A[i * E.n + j];
            if (taken(act, i) || taken(picks, i) || !((-r[j] * a).sign() > 0)) {
                continue;
            }
            if (!best || aux_abs(E.A[*best * E.n + j]) < aux_abs(a)) {
                best = i;
            }
        }
        if (best) {
            picks.push_back(*best);
        }
    }
    return picks;
}

/// The multipliers y (clamped at 0) and z repaired on the solver's rows, else with the first extra
/// row that leaves every column a minimum (a degenerate basis), else aux_extra_rows; their
/// residual.
Multipliers aux_repair(const Exact &E, const Qs &c, Qs y, const Qs &z) {
    for (Q &v : y) {
        v = v.sign() > 0 ? v : Q();
    }
    // the rows the multipliers use
    std::vector<std::size_t> act;
    for (std::size_t i = 0; i < E.mi; ++i) {
        if (y[i].sign() > 0) {
            act.push_back(i);
        }
    }
    const Qs r = aux_residual(E, c, y, z);
    if (!aux_has_bad_column(E, r)) {
        return {y, z, r};
    }
    // the solver's rows
    const Multipliers first = aux_repair_on(E, c, y, z, r, act).value_or(Multipliers{y, z, r});
    if (!aux_has_bad_column(E, first.r)) {
        return first;
    }
    // one more row of the facets the basis left out
    for (std::size_t i = 0; i < E.mi; ++i) {
        if (std::find(act.begin(), act.end(), i) != act.end()) {
            continue;
        }
        std::vector<std::size_t> wider = act;
        wider.push_back(i);
        const std::optional<Multipliers> m = aux_repair_on(E, c, y, z, r, wider);
        if (m && !aux_has_bad_column(E, m->r)) {
            return *m;
        }
    }
    // a row per column without a minimum
    std::vector<std::size_t> wider = act;
    for (const std::size_t i : aux_extra_rows(E, r, act)) {
        wider.push_back(i);
    }
    return aux_repair_on(E, c, y, z, r, wider).value_or(first);
}


// Rationals to doubles ----------------------------------------------------------------------------

/// q > 0 cut to 53 significant bits, down or up: floor or ceil of q 2^k over 2^k with
/// 2^52 <= q 2^k < 2^53.
Q aux_cut53(const Q &q, bool up) {
    // 2^(e-1) < q < 2^(e+1) from the bit lengths of the numerator and the denominator
    const std::int64_t log_num = std::max<std::int64_t>(q.num().bit_length() - 1, 0);
    const std::int64_t e = log_num - (q.den().bit_length() - 1);
    const Q two52 = Q::pow2(52);
    const std::int64_t k = q * Q::pow2(52 - e) < two52 ? 53 - e : 52 - e;
    const Q s = q * Q::pow2(k);
    return Q(up ? s.ceil() : s.floor(), ExactInt(1)) * Q::pow2(-k);
}

/// The first of the candidates that is at most q (down) or at least q (up), none if no one is. A
/// NaN, or the infinity of the other side, is no candidate: from_double reads it as a finite value.
std::optional<double> aux_first(const Q &q, bool down, const std::vector<double> &candidates) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    for (const double v : candidates) {
        const Q exact = Q::from_double(v);
        if ((down ? v < inf : v > -inf) && (down ? exact <= q : q <= exact)) {
            return v;
        }
    }
    return std::nullopt;
}

/// A double at most q: ratUp of q, the reciprocal of ratUp of 1/q, then q cut down to 53 bits.
std::optional<double> aux_round_down_checked(const Q &q) {
    if (q.sign() < 0) {
        return aux_first(q, true, {-(-q).rat_up(), -aux_cut53(-q, true).rat_up()});
    }
    if (q.is_zero()) {
        return 0.0;
    }
    return aux_first(q, true,
                     {q.rat_up(), 1.0 / q.inverse().rat_up(), aux_cut53(q, false).rat_up()});
}

/// A double at least q: ratUp of q, then q cut up to 53 bits (negated for q < 0).
std::optional<double> aux_round_up_checked(const Q &q) {
    if (q.sign() > 0) {
        return aux_first(q, false, {q.rat_up(), aux_cut53(q, true).rat_up()});
    }
    if (q.is_zero()) {
        return 0.0;
    }
    const Q p = -q;
    return aux_first(q, false,
                     {-p.rat_up(), -(1.0 / p.inverse().rat_up()), -aux_cut53(p, false).rat_up()});
}


// The point ---------------------------------------------------------------------------------------

/// Whether p is a point of the program, exactly: n entries, every row and every bound.
bool aux_is_feasible_point(const Exact &E, const std::vector<double> &p) {
    if (p.size() != E.n) {
        return false;
    }
    const Qs x = aux_rationals(p, E.n);
    // a row's value at x
    const auto value = [&](const Qs &M, std::size_t i) {
        Q s;
        for (std::size_t j = 0; j < E.n; ++j) {
            s = s + M[i * E.n + j] * x[j];
        }
        return s;
    };
    for (std::size_t i = 0; i < E.mi; ++i) {
        if (!(value(E.A, i) <= E.b[i])) {
            return false;
        }
    }
    for (std::size_t k = 0; k < E.me; ++k) {
        if (value(E.Ae, k) != E.be[k]) {
            return false;
        }
    }
    // the bounds
    for (std::size_t j = 0; j < E.n; ++j) {
        if ((E.lo[j] && x[j] < *E.lo[j]) || (E.hi[j] && *E.hi[j] < x[j])) {
            return false;
        }
    }
    return true;
}

/// The cost c at the point p, exactly.
Q aux_cost_at(const Qs &c, const std::vector<double> &p) {
    Q s;
    for (std::size_t j = 0; j < c.size(); ++j) {
        s = s + c[j] * Q::from_double(p[j]);
    }
    return s;
}


// Emptiness ---------------------------------------------------------------------------------------

/// lp's rows and the bounds lo, up as rows (-x_j <= -lo_j, then x_j <= up_j), without lb and ub.
LinProg aux_with_bound_rows(const LinProg &lp, const std::vector<std::optional<double>> &lo,
                            const std::vector<std::optional<double>> &up) {
    const std::size_t n = std::size_t(lp.n), m = aux_rows_ineq(lp);
    // the bound rows (j, s, r): s x_j <= r
    std::vector<std::tuple<std::size_t, double, double>> B;
    for (std::size_t j = 0; j < n; ++j) {
        if (j < lo.size() && lo[j]) {
            B.emplace_back(j, -1.0, -*lo[j]);
        }
    }
    for (std::size_t j = 0; j < n; ++j) {
        if (j < up.size() && up[j]) {
            B.emplace_back(j, 1.0, *up[j]);
        }
    }
    // lp's rows first, then the bound rows
    LinProg out = lp;
    out.Aineq.assign((m + B.size()) * n, 0.0);
    out.bineq.assign(m + B.size(), 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            out.Aineq[i * n + j] = aux_at(lp.Aineq, i * n + j);
        }
        out.bineq[i] = aux_at(lp.bineq, i);
    }
    for (std::size_t b = 0; b < B.size(); ++b) {
        const auto &[j, s, r] = B[b];
        out.Aineq[(m + b) * n + j] = s;
        out.bineq[m + b] = r;
    }
    out.lb.clear();
    out.ub.clear();
    return out;
}

/// The phase-1 program: minimize sum u + sum v + sum w >= 0 over Aineq x - u <= bineq,
/// Aeq x + v - w = beq and the bounds of x, the bounds as rows after the rows of lp.
LinProg aux_farkas_program(const LinProg &lp) {
    const std::size_t n = std::size_t(lp.n), mi = aux_rows_ineq(lp), me = aux_rows_eq(lp);
    const std::size_t s = mi + 2 * me;
    LinProg F;
    F.n = int(n + s);
    F.f.assign(n, 0.0);
    F.f.resize(n + s, 1.0);
    // a row of lp followed by its slack columns
    const auto row = [&](const std::vector<double> &M, std::size_t i, std::vector<double> &out) {
        for (std::size_t j = 0; j < n; ++j) {
            out.push_back(aux_at(M, i * n + j));
        }
        out.resize(out.size() + s, 0.0);
    };
    for (std::size_t i = 0; i < mi; ++i) {
        row(lp.Aineq, i, F.Aineq);
        F.Aineq[F.Aineq.size() - s + i] = -1.0;
        F.bineq.push_back(aux_at(lp.bineq, i));
    }
    for (std::size_t k = 0; k < me; ++k) {
        row(lp.Aeq, k, F.Aeq);
        F.Aeq[F.Aeq.size() - s + mi + k] = 1.0;
        F.Aeq[F.Aeq.size() - s + mi + me + k] = -1.0;
        F.beq.push_back(aux_at(lp.beq, k));
    }
    // the bounds of x, and the slacks nonnegative
    std::vector<std::optional<double>> lo(n + s, 0.0), up(n);
    for (std::size_t j = 0; j < n; ++j) {
        lo[j] = aux_bound(lp.lb, j);
        up[j] = aux_bound(lp.ub, j);
    }
    return aux_with_bound_rows(F, lo, up);
}

/// Whether the feasible set is proved empty: the multipliers of the phase-1 program, repaired, give
/// the cost 0 a positive lower bound.
bool aux_certify_empty(const LinProg &lp, const Exact &E) {
    const LinProg F = aux_farkas_program(lp);
    std::vector<LinProgResult> rs;
    // the solver's failure proves nothing
    try {
        rs = linprog_costs(F, {F.f});
    } catch (const std::exception &) {
        return false;
    }
    if (rs.size() != 1 || rs[0].status != LinProgResult::Status::optimal) {
        return false;
    }
    const Qs zero(E.n);
    const Multipliers yz = aux_repair(E, zero, aux_rationals(rs[0].dual_ineq, E.mi),
                                      aux_rationals(rs[0].dual_eq, E.me));
    const std::optional<Q> v = aux_dual_value(E, yz.r, yz.y, yz.z);
    return v && v->sign() > 0;
}


// One cost ----------------------------------------------------------------------------------------

/// An affine function o + c'x of the variables, read exactly.
struct Affine {
    Qs c;
    Q o;
};

/// What the solver's result r proves of the function F, with the emptiness found before.
LinProgCertificate aux_certify_cost(const Exact &E, const Affine &F, const LinProgResult &r,
                                    bool empty) {
    LinProgCertificate q;
    q.empty = empty;
    q.solved = r;
    if (r.status != LinProgResult::Status::optimal) {
        return q;
    }
    // the bound from the repaired multipliers, the point if it holds exactly
    const Multipliers yz =
        aux_repair(E, F.c, aux_rationals(r.dual_ineq, E.mi), aux_rationals(r.dual_eq, E.me));
    if (const std::optional<Q> v = aux_dual_value(E, yz.r, yz.y, yz.z)) {
        q.lower = aux_round_down_checked(F.o + *v);
    }
    if (aux_is_feasible_point(E, r.x)) {
        q.point = r.x;
        q.upper = aux_round_up_checked(F.o + aux_cost_at(F.c, r.x));
    }
    return q;
}

/// The solver's answers to the costs (its errors are raised), each checked against the function F_k
/// that the cost k stands for.
std::vector<LinProgCertificate> aux_certify_costs(const LinProg &lp,
                                                  const std::vector<std::vector<double>> &costs,
                                                  const std::vector<Affine> &F) {
    const std::vector<LinProgResult> rs = linprog_costs(lp, costs);
    const Exact E = aux_exact(lp);
    // a Farkas certificate, sought only where the solver found no point
    const bool infeasible = std::any_of(rs.begin(), rs.end(), [](const LinProgResult &r) {
        return r.status == LinProgResult::Status::infeasible;
    });
    const bool empty = infeasible && aux_certify_empty(lp, E);
    std::vector<LinProgCertificate> out;
    out.reserve(costs.size());
    for (std::size_t k = 0; k < costs.size(); ++k) {
        out.push_back(aux_certify_cost(E, F[k], rs[k], empty));
    }
    return out;
}


// Affine functions --------------------------------------------------------------------------------

/// The cost G'd the solver is handed for the direction d, summed over the rows in doubles.
std::vector<double> aux_hint_cost(const std::vector<double> &G, const std::vector<double> &d,
                                  std::size_t rows, std::size_t n) {
    std::vector<double> f(n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < rows; ++i) {
            f[j] += aux_at(d, i) * aux_at(G, i * n + j);
        }
    }
    return f;
}

/// The function d'(c + G x): the cost (G'd)_j and the offset d'c, exactly.
Affine aux_affine(const std::vector<double> &G, const std::vector<double> &c,
                  const std::vector<double> &d, std::size_t n) {
    Affine F{Qs(n), Q()};
    for (std::size_t i = 0; i < c.size(); ++i) {
        const Q di = Q::from_double(aux_at(d, i));
        F.o = F.o + di * Q::from_double(c[i]);
        for (std::size_t j = 0; j < n; ++j) {
            F.c[j] = F.c[j] + di * Q::from_double(aux_at(G, i * n + j));
        }
    }
    return F;
}

/// The costs the solver is handed for the directions.
std::vector<std::vector<double>> aux_hint_costs(const std::vector<double> &G,
                                                const std::vector<std::vector<double>> &directions,
                                                std::size_t rows, int n) {
    std::vector<std::vector<double>> costs;
    costs.reserve(directions.size());
    for (const std::vector<double> &d : directions) {
        costs.push_back(aux_hint_cost(G, d, rows, std::size_t(n)));
    }
    return costs;
}

/// The functions of the directions, exactly.
std::vector<Affine> aux_affines(const std::vector<double> &G, const std::vector<double> &c,
                                const std::vector<std::vector<double>> &directions, int n) {
    std::vector<Affine> F;
    F.reserve(directions.size());
    for (const std::vector<double> &d : directions) {
        F.push_back(aux_affine(G, c, d, std::size_t(n)));
    }
    return F;
}

/// The costs as functions without offsets, exactly.
std::vector<Affine> aux_linear(const std::vector<std::vector<double>> &costs, int n) {
    std::vector<Affine> F;
    F.reserve(costs.size());
    for (const std::vector<double> &f : costs) {
        F.push_back({aux_rationals(f, std::size_t(n)), Q()});
    }
    return F;
}

/// Without variables: of each function only the offset rounded down, a bound from below of every
/// point's value; no point and no upper bound are claimed.
std::vector<LinProgCertificate> aux_offsets(const std::vector<Affine> &F) {
    std::vector<LinProgCertificate> out(F.size());
    for (std::size_t k = 0; k < out.size(); ++k) {
        out[k].lower = aux_round_down_checked(F[k].o);
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<LinProgCertificate> linprog_certify(const LinProg &lp,
                                                const std::vector<std::vector<double>> &costs) {
    // 1. the functions the costs are, read exactly
    const std::vector<Affine> F = aux_linear(costs, lp.n);
    // 2. the solver's answers, each checked
    return aux_certify_costs(lp, costs, F);
}

std::vector<LinProgCertificate>
linprog_certify_affine(const LinProg &lp, const std::vector<double> &G,
                       const std::vector<double> &c,
                       const std::vector<std::vector<double>> &directions) {
    // 1. per direction the cost the solver is handed and the function read exactly
    const std::vector<std::vector<double>> costs = aux_hint_costs(G, directions, c.size(), lp.n);
    const std::vector<Affine> F = aux_affines(G, c, directions, lp.n);
    // 2. without variables the function is d'c, else the solver's answers are checked
    return lp.n == 0 ? aux_offsets(F) : aux_certify_costs(lp, costs, F);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
