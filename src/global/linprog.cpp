// linprog - a linear program solved, and its answer checked
//
// The one way to a linear program: the solver (priv_linprog_simplex, a suggestion) answers, and
// with the check on (linprog_checked, by default on the lean backend only) priv_linprog_certify
// sets of lower, upper, feasible and empty only what it proves in exact arithmetic. Without the
// check they repeat the solver's answer: lower = upper = fval of an optimum with a finite value,
// feasible with it, empty where the solver found no point. Data that is not finite claims nothing
// when checked. A caller that takes the answer as a candidate only, and reads none of the four,
// passes false.
//
// Syntax:
//           LinProgResult r = linprog(lp);
//           LinProgResult r = linprog(lp, check);
//           std::vector<LinProgResult> rs = linprog(lp, {f1, f2});
//           std::vector<LinProgResult> rs = linprog(lp, G, c, directions);
//           LinProg scaled = linprog_scale_rows(lp);
//           LinProg scaled = linprog_scale_rows(lp, keep);
//
// Inputs:
//           lp - the program: cost, inequality and equality constraints, bounds
//           check - optional: whether the answer is checked exactly; default: linprog_checked()
//           costs - the costs (n) to minimize over the constraints of lp, one vector per result
//           G - matrix, one row per entry of c, n columns, row-major
//           c - offset vector
//           directions - the directions d (one entry per row of G)
//           keep - rows with the largest coefficient in [1 / keep, keep] stay; default: 1
//
// Outputs:
//           r - status (optimal, infeasible, unbounded), the minimizer x (n), the value fval, the
//             multipliers, the bounds lower and upper, feasible and empty (LinProgResult)
//           rs - one such result per cost or direction
//           scaled - the program with every row of the constraints multiplied by a power of two
//
// See also: priv_linprog_certify, priv_linprog_simplex

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       30-September-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: global/functions/matlab/converter/CORAlinprog.m
// CORA.cpp: coracpp/global/linprog

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "global/priv_linprog.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The change of the answers that a test sets (priv_tamper_linprog), usually none.
std::function<void(const LinProg &, LinProgResult &)> aux_tamper;


// The answers -------------------------------------------------------------------------------------

/// The solver's answers to the costs, as a test may have changed them.
std::vector<LinProgResult> aux_answers(const LinProg &lp,
                                       const std::vector<std::vector<double>> &costs) {
    std::vector<LinProgResult> rs = detail::priv_linprog_simplex(lp, costs);
    if (aux_tamper) {
        for (LinProgResult &r : rs) {
            aux_tamper(lp, r);
        }
    }
    return rs;
}

/// The solver's answer taken as it is, plus the offset of its function: a finite optimal value as
/// both bounds with its point, its verdict of infeasibility as emptiness.
void aux_trust(LinProgResult &r, double offset) {
    r.empty = r.status == LinProgResult::Status::infeasible;
    if (r.status == LinProgResult::Status::optimal && std::isfinite(r.fval)) {
        r.lower = offset + r.fval;
        r.upper = offset + r.fval;
        r.feasible = true;
    }
}


// Data that is not finite -------------------------------------------------------------------------

/// Whether every entry is finite.
bool aux_all_finite(const std::vector<double> &v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

/// Whether no entry is NaN (an infinite bound of a variable is no bound).
bool aux_no_nan(const std::vector<double> &v) {
    return std::none_of(v.begin(), v.end(), [](double x) { return std::isnan(x); });
}

/// Whether rows and costs are finite and no bound is NaN: read bit for bit, a NaN or an infinity
/// is another number, so a certificate on it would be exact for other data.
bool aux_finite_data(const LinProg &lp, const std::vector<std::vector<double>> &costs) {
    return aux_all_finite(lp.Aineq) && aux_all_finite(lp.bineq) && aux_all_finite(lp.Aeq) &&
           aux_all_finite(lp.beq) && aux_no_nan(lp.lb) && aux_no_nan(lp.ub) &&
           std::all_of(costs.begin(), costs.end(), aux_all_finite);
}

/// Per cost a result that claims nothing: no point, no bound, no emptiness.
std::vector<LinProgResult> aux_nothing(std::size_t count) {
    LinProgResult r;
    r.status = LinProgResult::Status::unbounded;
    return std::vector<LinProgResult>(count, r);
}


// Affine functions --------------------------------------------------------------------------------

/// The cost G'd the solver is handed for the direction d, summed over the rows in doubles.
std::vector<double> aux_hint_cost(const std::vector<double> &G, const std::vector<double> &d,
                                  std::size_t rows, std::size_t n) {
    std::vector<double> f(n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < rows; ++i) {
            f[j] += (i < d.size() ? d[i] : 0.0) * (i * n + j < G.size() ? G[i * n + j] : 0.0);
        }
    }
    return f;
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

/// d'c in doubles.
double aux_offset(const std::vector<double> &d, const std::vector<double> &c) {
    double offset = 0.0;
    for (std::size_t i = 0; i < c.size(); ++i) {
        offset += (i < d.size() ? d[i] : 0.0) * c[i];
    }
    return offset;
}


// Scaling of the rows -----------------------------------------------------------------------------

/// The rows of A x <= b (A row-major with n columns) whose largest coefficient is outside
/// [1 / keep, keep], multiplied by powers of two, exactly.
void aux_scale_rows(std::vector<double> &A, std::vector<double> &b, std::size_t n, double keep) {
    for (std::size_t i = 0; i < b.size(); ++i) {
        double coefficient = 0, largest = std::abs(b[i]), smallest = kInf;
        const auto count = [&](double x) {
            largest = std::max(largest, std::abs(x));
            smallest = x != 0 ? std::min(smallest, std::abs(x)) : smallest;
        };
        count(b[i]);
        for (std::size_t j = 0; j < n; ++j) {
            coefficient = std::max(coefficient, std::abs(A[i * n + j]));
            count(A[i * n + j]);
        }
        if (!(coefficient > 0) || !std::isfinite(largest) ||
            (coefficient >= 1.0 / keep && coefficient <= keep)) {
            continue;
        }
        // up: the largest value stays finite; down: the smallest one stays a normal number
        const int wanted = -std::ilogb(coefficient);
        const int e = wanted > 0 ? std::min(wanted, 1023 - std::ilogb(largest))
                                 : std::max(wanted, std::min(0, -1022 - std::ilogb(smallest)));
        b[i] = std::ldexp(b[i], e);
        for (std::size_t j = 0; j < n; ++j) {
            A[i * n + j] = std::ldexp(A[i * n + j], e);
        }
    }
}


// The affine form ---------------------------------------------------------------------------------

/// Without variables the function is d'c: only its lower bound, rounded down.
std::vector<LinProgResult> aux_constants(const LinProg &lp, const std::vector<double> &G,
                                         const std::vector<double> &c,
                                         const std::vector<std::vector<double>> &directions) {
    std::vector<LinProgResult> rs(directions.size());
    detail::priv_linprog_certify(lp, directions, &G, &c, rs);
    return rs;
}

/// Adds d'c to the value of each answer of the costs G'd, and unchecked to the answer's bounds.
void aux_shift(std::vector<LinProgResult> &rs, const std::vector<std::vector<double>> &directions,
               const std::vector<double> &c, bool check) {
    for (std::size_t k = 0; k < rs.size(); ++k) {
        const double offset = aux_offset(directions[k], c);
        if (!check) {
            aux_trust(rs[k], offset);
        }
        rs[k].fval += offset;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Linear programs ---------------------------------------------------------------------------------

LinProgResult linprog(const LinProg &lp, bool check) {
    // 1. the program with its own cost
    return linprog(lp, {lp.f}, check).front();
}

std::vector<LinProgResult> linprog(const LinProg &lp, const std::vector<std::vector<double>> &costs,
                                   bool check) {
    // 1. the messages of the solver name this call
    const detail::NamedCall call("linprog");
    // 2. checked, data that is not finite claims nothing
    if (check && !aux_finite_data(lp, costs)) {
        return aux_nothing(costs.size());
    }
    // 3. the solver's answers
    std::vector<LinProgResult> rs = aux_answers(lp, costs);
    // 4. checked, only what is proved; else the answer as it is
    if (check) {
        detail::priv_linprog_certify(lp, costs, nullptr, nullptr, rs);
    } else {
        std::for_each(rs.begin(), rs.end(), [](LinProgResult &r) { aux_trust(r, 0.0); });
    }
    // 5. the results
    return rs;
}

std::vector<LinProgResult> linprog(const LinProg &lp, const std::vector<double> &G,
                                   const std::vector<double> &c,
                                   const std::vector<std::vector<double>> &directions, bool check) {
    // 1. the messages of the solver name this call
    const detail::NamedCall call("linprog");
    // 2. data that is not finite claims nothing
    if (!aux_finite_data(lp, directions) || !aux_all_finite(G) || !aux_all_finite(c)) {
        return aux_nothing(directions.size());
    }
    // 3. without variables there is nothing to solve
    if (lp.n == 0) {
        return aux_constants(lp, G, c, directions);
    }
    // 4. the solver's answers to the costs G'd
    std::vector<LinProgResult> rs = aux_answers(lp, aux_hint_costs(G, directions, c.size(), lp.n));
    // 5. checked against the exact functions, else as they are
    if (check) {
        detail::priv_linprog_certify(lp, directions, &G, &c, rs);
    }
    // 6. the values and, unchecked, the bounds of d'(c + G x)
    aux_shift(rs, directions, c, check);
    return rs;
}

void detail::priv_tamper_linprog(std::function<void(const LinProg &, LinProgResult &)> tamper) {
    // 1. the change of the answers, none to end it
    aux_tamper = std::move(tamper);
}

LinProg linprog_scale_rows(LinProg lp, double keep) {
    // 1. the number of columns
    const std::size_t n = std::size_t(lp.n);
    // 2. the inequalities: a positive factor keeps their direction
    aux_scale_rows(lp.Aineq, lp.bineq, n, keep);
    // 3. the equalities
    aux_scale_rows(lp.Aeq, lp.beq, n, keep);
    // 4. the program with the same cost and bounds
    return lp;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
