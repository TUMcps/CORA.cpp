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
//           std::vector<LinProgResult> rs = linprog(lp, {f1, f2}, check);
//           std::vector<LinProgResult> rs = linprog(lp, G, c, directions);
//           std::vector<LinProgResult> rs = linprog(lp, G, c, directions, check);
//
// Inputs:
//           lp - the program: cost, inequality and equality constraints, bounds
//           check - optional: whether the answer is checked; default: see linprog.h
//           costs - the costs (n) to minimize over the constraints of lp, one vector per result
//           G - matrix, one row per entry of c, n columns, row-major
//           c - offset vector
//           directions - the directions d (one entry per row of G)
//
// Outputs:
//           r - status (optimal, infeasible, unbounded), the minimizer x (n), the value fval, the
//             multipliers, the bounds lower and upper, feasible and empty (LinProgResult)
//           rs - one such result per cost or direction
//
// See also: priv_linprog_certify, priv_linprog_simplex, priv_linprog_trust, linprog_scale_rows

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       30-September-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: global/functions/matlab/converter/CORAlinprog.m
// CORA.cpp: coracpp/global/linprog
// CORALean: Global/LinProg/Certify/Operations/Certify.lean, CertifyAffine.lean: the checked answers

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "global/priv_linprog.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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


/// The answers of the solver in force, finished by `finish` (their check, or their trust). Checked,
/// a solver of one's own comes first, and the built-in one gives what the check did not confirm.
std::vector<LinProgResult>
aux_solve(const LinProg &lp, const std::vector<std::vector<double>> &costs, bool check,
          const std::function<void(std::vector<LinProgResult> &)> &finish) {
    // the solver of one's own, never unchecked
    std::vector<LinProgResult> own;
    if (const LinProgSolver *solver = check ? detail::priv_linprog_solver() : nullptr) {
        own = detail::priv_linprog_foreign(*solver, lp, costs);
        finish(own);
        if (std::all_of(own.begin(), own.end(), detail::priv_linprog_confirmed)) {
            return own;
        }
    }
    // the built-in solver
    std::vector<LinProgResult> rs = aux_answers(lp, costs);
    finish(rs);
    for (std::size_t k = 0; k < own.size(); ++k) {
        if (detail::priv_linprog_confirmed(own[k])) {
            rs[k] = std::move(own[k]);
        }
    }
    return rs;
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


// Whether to check --------------------------------------------------------------------------------

/// Numbers beyond 2^40 and rows below 2^-40 are out of reach of the solver's absolute tolerances.
constexpr int kSolverRange = 40;

/// Whether some finite entry is larger than 2^kSolverRange.
bool aux_has_huge(const std::vector<double> &v) {
    return std::any_of(v.begin(), v.end(), [](double x) {
        return std::isfinite(x) && std::abs(x) > std::ldexp(1.0, kSolverRange);
    });
}

/// Whether a row of A x <= b (or =) has entries, all of them below 2^-kSolverRange.
bool aux_has_tiny_row(const std::vector<double> &A, const std::vector<double> &b, std::size_t n) {
    for (std::size_t i = 0; i < b.size() && (i + 1) * n <= A.size(); ++i) {
        double largest = std::abs(b[i]);
        for (std::size_t j = 0; j < n; ++j) {
            largest = std::max(largest, std::abs(A[i * n + j]));
        }
        if (largest > 0 && largest < std::ldexp(1.0, -kSolverRange)) {
            return true;
        }
    }
    return false;
}

/// Whether there are costs, all of them nonzero ones below 2^-kSolverRange.
bool aux_has_tiny_cost(const std::vector<std::vector<double>> &costs) {
    return std::any_of(costs.begin(), costs.end(), [](const std::vector<double> &f) {
        double largest = 0;
        for (const double x : f) {
            largest = std::max(largest, std::abs(x));
        }
        return largest > 0 && largest < std::ldexp(1.0, -kSolverRange);
    });
}

/// Whether the answer is checked: as said, else by the setting, which under "auto" also checks a
/// program that is badly scaled.
bool aux_checks(std::optional<bool> check, const LinProg &lp,
                const std::vector<std::vector<double>> &costs) {
    if (check) {
        return *check;
    }
    const std::size_t n = std::size_t(lp.n);
    return linprog_checked_if(
        aux_has_huge(lp.Aineq) || aux_has_huge(lp.bineq) || aux_has_huge(lp.Aeq) ||
        aux_has_huge(lp.beq) || aux_has_huge(lp.lb) || aux_has_huge(lp.ub) ||
        std::any_of(costs.begin(), costs.end(), aux_has_huge) || aux_has_tiny_cost(costs) ||
        aux_has_tiny_row(lp.Aineq, lp.bineq, n) || aux_has_tiny_row(lp.Aeq, lp.beq, n));
}


/// aux_checks of the functions d'(c + G x), whose G and c count as well.
bool aux_checks_affine(std::optional<bool> check, const LinProg &lp, const std::vector<double> &G,
                       const std::vector<double> &c,
                       const std::vector<std::vector<double>> &directions) {
    return aux_checks(check, lp, directions) ||
           (!check && linprog_checked_if(aux_has_huge(G) || aux_has_huge(c)));
}


/// d'c in doubles.
double aux_offset(const std::vector<double> &d, const std::vector<double> &c) {
    double offset = 0.0;
    for (std::size_t i = 0; i < c.size(); ++i) {
        offset += (i < d.size() ? d[i] : 0.0) * c[i];
    }
    return offset;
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
            detail::priv_linprog_trust(rs[k], offset);
        }
        rs[k].fval += offset;
    }
}

/// The answers of the functions d'(c + G x): checked against them exactly, and their values and,
/// unchecked, their bounds shifted by d'c.
void aux_finish(const LinProg &lp, const std::vector<std::vector<double>> &directions,
                const std::vector<double> &G, const std::vector<double> &c,
                std::vector<LinProgResult> &rs, bool check) {
    if (check) {
        detail::priv_linprog_certify(lp, directions, &G, &c, rs);
    }
    aux_shift(rs, directions, c, check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Linear programs ---------------------------------------------------------------------------------

std::string to_string(LinProgResult::Status status) {
    // 1. the names of the statuses, in their order
    constexpr std::array<const char *, 3> names{"optimal", "infeasible", "unbounded"};
    return names[static_cast<std::size_t>(status)];
}

LinProgResult linprog(const LinProg &lp, std::optional<bool> check) {
    // 1. the program with its own cost
    return linprog(lp, {lp.f}, check).front();
}

std::vector<LinProgResult> linprog(const LinProg &lp, const std::vector<std::vector<double>> &costs,
                                   std::optional<bool> check_arg) {
    // 1. the messages of the solver name this call
    const detail::NamedCall call("linprog");
    const bool check = aux_checks(check_arg, lp, costs);
    // 2. checked, data that is not finite claims nothing
    if (check && !aux_finite_data(lp, costs)) {
        return aux_nothing(costs.size());
    }
    // 3. the solver's answers: checked, only what is proved; else as they are
    return aux_solve(lp, costs, check, [&](std::vector<LinProgResult> &rs) {
        if (check) {
            detail::priv_linprog_certify(lp, costs, nullptr, nullptr, rs);
        } else {
            std::for_each(rs.begin(), rs.end(),
                          [](LinProgResult &r) { detail::priv_linprog_trust(r, 0.0); });
        }
    });
}

std::vector<LinProgResult> linprog(const LinProg &lp, const std::vector<double> &G,
                                   const std::vector<double> &c,
                                   const std::vector<std::vector<double>> &directions,
                                   std::optional<bool> check_arg) {
    // 1. the messages of the solver name this call
    const detail::NamedCall call("linprog");
    const bool check = aux_checks_affine(check_arg, lp, G, c, directions);
    // 2. data that is not finite claims nothing
    if (!aux_finite_data(lp, directions) || !aux_all_finite(G) || !aux_all_finite(c)) {
        return aux_nothing(directions.size());
    }
    // 3. without variables there is nothing to solve
    if (lp.n == 0) {
        return aux_constants(lp, G, c, directions);
    }
    // 4. the solver's answers to the costs G'd, checked against the exact functions or as they are
    return aux_solve(
        lp, aux_hint_costs(G, directions, c.size(), lp.n), check,
        [&](std::vector<LinProgResult> &rs) { aux_finish(lp, directions, G, c, rs, check); });
}

void detail::priv_tamper_linprog(std::function<void(const LinProg &, LinProgResult &)> tamper) {
    // 1. the change of the answers, none to end it
    aux_tamper = std::move(tamper);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
