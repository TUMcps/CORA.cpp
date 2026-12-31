// priv_linprog_foreign - the answers of a linear program solver of one's own, ready to be checked
//
// Runs the solver and reads its answers: the sizes must fit the program, the value of a point is
// computed again, and a point that misses a row or a bound by more than the tolerance claims
// nothing (status unbounded, which is never confirmed). Multipliers that are not finite are
// dropped. What an answer proves is found by priv_linprog_certify, whether it suffices by
// priv_linprog_confirmed.
//
// Syntax:
//           rs = priv_linprog_foreign(solver, lp, costs);
//           ok = priv_linprog_confirmed(r);
//
// Inputs:
//           solver - the solver
//           lp - the program, finite
//           costs - the costs, n entries each
//           r - a checked answer
//
// Outputs:
//           rs - one answer per cost
//           ok - whether the check proved a bound at the value of r, or that there is no point
//
// See also: linprog, linprog_solver, priv_linprog_certify

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's solver is MATLAB's linprog or MOSEK

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tolerance.h"
#include "global/priv_linprog.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace cora::detail {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if a vector of an answer has neither `size` entries nor, where allowed, none.
void aux_check_size(const std::vector<double> &v, std::size_t size, bool optional,
                    const char *what) {
    if (v.size() != size && !(optional && v.empty())) {
        CORA_FAIL(Error::wrong_value, "the linear program solver gave " + std::string(what) +
                                          " with " + std::to_string(v.size()) + " entries, not " +
                                          std::to_string(size));
    }
}

/// Whether every entry is finite.
bool aux_finite(const std::vector<double> &v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

/// Whether x meets the rows A x <= b (equal: A x = b) up to the tolerance, relative to the largest
/// term of a row.
bool aux_meets(const std::vector<double> &A, const std::vector<double> &b,
               const std::vector<double> &x, bool equal) {
    const std::size_t n = x.size();
    for (std::size_t i = 0; i < b.size() && (i + 1) * n <= A.size(); ++i) {
        double value = -b[i], scale = std::max(1.0, std::abs(b[i]));
        for (std::size_t j = 0; j < n; ++j) {
            const double term = A[i * n + j] * x[j];
            value += term;
            scale = std::max(scale, std::abs(term));
        }
        if (!((equal ? std::abs(value) : value) <= numerics::kLinProgForeign * scale)) {
            return false;
        }
    }
    return true;
}

/// Whether x is within the bounds up to the tolerance.
bool aux_within(const LinProg &lp, const std::vector<double> &x) {
    for (std::size_t j = 0; j < x.size(); ++j) {
        const double slack = numerics::kLinProgForeign * std::max(1.0, std::abs(x[j]));
        if ((j < lp.lb.size() && x[j] < lp.lb[j] - slack) ||
            (j < lp.ub.size() && x[j] > lp.ub[j] + slack)) {
            return false;
        }
    }
    return true;
}

/// Reads one answer to the cost f: its sizes, the value of its point and its multipliers.
LinProgResult aux_read(const LinProg &lp, const std::vector<double> &f,
                       const LinProgResult &given) {
    LinProgResult r;
    r.status = given.status;
    if (r.status != LinProgResult::Status::optimal) {
        return r;
    }
    aux_check_size(given.x, std::size_t(lp.n), false, "x");
    aux_check_size(given.dual_ineq, lp.bineq.size(), true, "dual_ineq");
    aux_check_size(given.dual_eq, lp.beq.size(), true, "dual_eq");
    // a point that is none claims nothing
    if (!aux_finite(given.x) || !aux_meets(lp.Aineq, lp.bineq, given.x, false) ||
        !aux_meets(lp.Aeq, lp.beq, given.x, true) || !aux_within(lp, given.x)) {
        r.status = LinProgResult::Status::unbounded;
        return r;
    }
    // the value of the point, and the multipliers that are numbers
    r.x = given.x;
    r.fval = 0.0;
    for (std::size_t j = 0; j < r.x.size() && j < f.size(); ++j) {
        r.fval += f[j] * r.x[j];
    }
    const bool numbers = aux_finite(given.dual_ineq) && aux_finite(given.dual_eq);
    r.dual_ineq = numbers ? given.dual_ineq : std::vector<double>();
    r.dual_eq = numbers ? given.dual_eq : std::vector<double>();
    r.dual_ineq.resize(lp.bineq.size(), 0.0);
    r.dual_eq.resize(lp.beq.size(), 0.0);
    return r;
}

/// The answers of the solver, one per cost; what it asks of linprog goes to the built-in one.
std::vector<LinProgResult> aux_run(const LinProgSolver &solver, const LinProg &lp,
                                   const std::vector<std::vector<double>> &costs) {
    const LinProgSolverScope built_in(nullptr);
    std::vector<LinProgResult> rs = solver(lp, costs);
    if (rs.size() != costs.size()) {
        CORA_FAIL(Error::wrong_value, "the linear program solver gave " +
                                          std::to_string(rs.size()) + " answers to " +
                                          std::to_string(costs.size()) + " costs");
    }
    return rs;
}

/// The answers `rs` read, one per cost.
void aux_read_all(const LinProg &lp, const std::vector<std::vector<double>> &costs,
                  std::vector<LinProgResult> &rs) {
    for (std::size_t k = 0; k < rs.size(); ++k) {
        rs[k] = aux_read(lp, costs[k], rs[k]);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<LinProgResult> priv_linprog_foreign(const LinProgSolver &solver, const LinProg &lp,
                                                const std::vector<std::vector<double>> &costs) {
    // 1. the answers, one per cost
    std::vector<LinProgResult> rs = aux_run(solver, lp, costs);
    // 2. each one read
    aux_read_all(lp, costs, rs);
    return rs;
}

bool priv_linprog_confirmed(const LinProgResult &r) {
    // 1. an optimum: the proved bound is at its value
    const bool optimal =
        r.status == LinProgResult::Status::optimal &&
        std::abs(r.fval - r.lower) <= numerics::kLinProgForeign * std::max(1.0, std::abs(r.fval));
    // 2. or no point, proved
    return optimal || (r.status == LinProgResult::Status::infeasible && r.empty);
}

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
