// exact_simplex - a linear program solved over the rationals
//
// The least cost'y over y >= 0 with M y = t by the simplex method on the whole tableau, in two
// phases: the unknown that lowers the cost the most per unit enters, of the rows that limit it the
// one with the least unknown leaves; the number of steps is limited. It is for small programs that
// the solver in doubles cannot settle, as those with nearly equal rows.
//
// Syntax:
//           std::optional<std::vector<ExactRational>> y = exact_simplex(M, t, cost, most);
//
// Inputs:
//           M - the matrix by rows
//           t - the right-hand side
//           cost - the cost of every unknown
//           most - the most steps of a phase
//
// Outputs:
//           y - the unknowns, the best ones found within the steps; none if no point is found
//
// See also: exact_rational, priv_linprog_certify

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA trusts the solver's optimum
// CORALean: Global/LinProg/Certify/Operations/SimplexQ.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/exact_simplex.h"
#include "global/exact_rational.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <numeric>
#include <optional>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;
using Qs = std::vector<Q>;


// The tableau -------------------------------------------------------------------------------------

/// The rows, each with the unknown it is solved for, the right-hand side last; the artificial
/// unknowns come after the n others.
struct Tableau {
    std::size_t n;
    std::vector<Qs> rows;
    std::vector<std::size_t> basis;
};

/// Nonnegative right-hand sides, an artificial unknown per row.
Tableau aux_start(const std::vector<Qs> &M, const Qs &t, std::size_t n) {
    Tableau T{n, {}, std::vector<std::size_t>(M.size())};
    std::iota(T.basis.begin(), T.basis.end(), n);
    for (std::size_t i = 0; i < M.size(); ++i) {
        const bool negated = t[i].sign() < 0;
        Qs row = M[i];
        for (Q &a : row) {
            a = negated ? -a : a;
        }
        row.resize(n + M.size());
        row[n + i] = Q(1);
        row.push_back(negated ? -t[i] : t[i]);
        T.rows.push_back(std::move(row));
    }
    return T;
}

/// Solves the tableau for the unknown k in row p.
void aux_pivot(Tableau &T, std::size_t p, std::size_t k) {
    const Q pivot = T.rows[p][k];
    for (Q &a : T.rows[p]) {
        a = a / pivot;
    }
    for (std::size_t i = 0; i < T.rows.size(); ++i) {
        const Q f = T.rows[i][k];
        if (i == p || f.is_zero()) {
            continue;
        }
        for (std::size_t l = 0; l < T.rows[i].size(); ++l) {
            T.rows[i][l] = T.rows[i][l] - f * T.rows[p][l];
        }
    }
    T.basis[p] = k;
}


// The steps ---------------------------------------------------------------------------------------

/// The unknown that lowers the cost the most per unit, the first of equal ones.
std::optional<std::size_t> aux_entering(const Tableau &T,
                                        const std::function<Q(std::size_t)> &cost) {
    std::optional<std::size_t> best;
    Q least;
    for (std::size_t k = 0; k < T.n; ++k) {
        Q reduced = cost(k);
        for (std::size_t i = 0; i < T.rows.size(); ++i) {
            reduced = reduced - cost(T.basis[i]) * T.rows[i][k];
        }
        if (reduced < least) {
            least = reduced;
            best = k;
        }
    }
    return best;
}

/// The row that limits the unknown k: an artificial unknown left at zero first, else the least
/// ratio, of equal ones the least unknown.
std::optional<std::size_t> aux_leaving(const Tableau &T, std::size_t k) {
    std::optional<std::size_t> best;
    for (std::size_t i = 0; i < T.rows.size(); ++i) {
        const Qs &row = T.rows[i];
        if (T.basis[i] >= T.n && row.back().is_zero() && !row[k].is_zero()) {
            return i;
        }
    }
    for (std::size_t i = 0; i < T.rows.size(); ++i) {
        const Qs &row = T.rows[i];
        if (row[k].sign() <= 0) {
            continue;
        }
        const int less =
            !best ? -1 : (row.back() * T.rows[*best][k] - T.rows[*best].back() * row[k]).sign();
        if (less < 0 || (less == 0 && T.basis[i] < T.basis[*best])) {
            best = i;
        }
    }
    return best;
}

/// Steps until none improves, at most `most`.
void aux_run(Tableau &T, const std::function<Q(std::size_t)> &cost, std::size_t most) {
    for (std::size_t step = 0; step < most; ++step) {
        const std::optional<std::size_t> k = aux_entering(T, cost);
        const std::optional<std::size_t> p = k ? aux_leaving(T, *k) : std::nullopt;
        if (!p) {
            return;
        }
        aux_pivot(T, *p, *k);
    }
}

/// The unknowns of the tableau; none while an artificial one is not zero.
std::optional<Qs> aux_point(const Tableau &T) {
    Qs y(T.n);
    for (std::size_t i = 0; i < T.rows.size(); ++i) {
        if (T.basis[i] < T.n) {
            y[T.basis[i]] = T.rows[i].back();
        } else if (!T.rows[i].back().is_zero()) {
            return std::nullopt;
        }
    }
    return y;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<std::vector<ExactRational>>
exact_simplex(const std::vector<std::vector<ExactRational>> &M, const std::vector<ExactRational> &t,
              const std::vector<ExactRational> &cost, std::size_t most) {
    // 1. the number of unknowns
    const std::size_t n = cost.size();
    // 2. a tableau with an artificial unknown per row
    Tableau T = aux_start(M, t, n);
    // 3. these to zero
    aux_run(T, [n](std::size_t k) { return Q(k >= n ? 1 : 0); }, most);
    // 4. no point
    if (!aux_point(T)) {
        return std::nullopt;
    }
    // 5. the least cost
    aux_run(T, [&](std::size_t k) { return k < n ? cost[k] : Q(); }, most);
    // 6. the unknowns
    return aux_point(T);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
