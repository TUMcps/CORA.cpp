// linear_programs - the linear programs over a polytope cut by a box, prepared for many costs
//
// The box stays the bounds lb <= x <= ub of every program; the rows are the halfspaces of the
// polytope. Every answer is what an exact check of the solver's answers proves (linprog_certify):
// the ranges and bounds hold the true ones (+-Inf where no bound is proved), a maximum is a bound
// with a point that holds exactly (the solver's point where none does), emptiness needs a Farkas
// certificate. Without variables the programs read 0 <= b and 0 = be and are decided up to the
// simplex tolerance. The programs of different costs share the first phase of the simplex method.
// Without the check (linprog_checked: the default off the lean backend) all of these are the
// solver's answers, within its tolerance.
//
// Syntax:
//           lp = P.linear_programs(lb, ub);
//           empty = lp.is_empty();
//           r = lp.range(f);
//           best = lp.maximum(f);
//           [lo, hi] = lp.bounds();
//           x = lp.chebyshev_center();
//
// Inputs:
//           P - a single polytope in halfspace form
//           lb - lower bounds of the box (n values)
//           ub - upper bounds of the box (n values)
//           f - a cost (n values)
//
// Outputs:
//           lp - the prepared programs
//           empty - whether no point of the polytope is proved to lie in the box
//           r - bounds of the least and the largest value of f'x, none if the set is proved empty
//           best - a bound of the largest value of f'x and a point of the set, none if proved empty
//           lo - a bound of the least value of every coordinate (NaN if the set is proved empty)
//           hi - a bound of the largest value of every coordinate (NaN if proved empty)
//           x - the center of the largest ball in the polytope and the box
//
// See also: ConZonotope, linprog

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA.cpp only: the box of the factors of a constrained zonotope is part of the programs
// CORA.cpp: coracpp/polytope/box_programs
// CORALean: Global/LinProg/Certify/Theorems/CertifySound.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the box has n bounds on each side, and the refusal if not.
bool aux_box_fits(const std::vector<double> &lb, const std::vector<double> &ub, int64_t n) {
    return int64_t(lb.size()) == n && int64_t(ub.size()) == n;
}
std::string aux_box_text(const std::vector<double> &lb, const std::vector<double> &ub, int64_t n) {
    return "linear_programs: the box needs " + std::to_string(n) + " bounds per side, got " +
           std::to_string(lb.size()) + " and " + std::to_string(ub.size());
}

/// The values of a (rows, cols) matrix on the host, row-major; none for zero rows.
std::vector<double> aux_host_rows(const Tensor &T) {
    return T.shape()[0] == 0 ? std::vector<double>{} : T.data();
}

/// The program without variables: the rows read 0 <= b and 0 = be, which hold up to the
/// feasibility tolerance of the simplex method; every cost is 0 at the point of no coordinates.
LinProgCertificate aux_no_variables(const LinProg &lp) {
    const auto small = [](double x) { return std::abs(x) <= numerics::kSimplexFeasible; };
    const bool feasible = std::all_of(lp.beq.begin(), lp.beq.end(), small) &&
                          std::all_of(lp.bineq.begin(), lp.bineq.end(),
                                      [](double x) { return x >= -numerics::kSimplexFeasible; });
    LinProgCertificate none;
    none.empty = !feasible;
    if (feasible) {
        none.lower = 0.0;
        none.upper = 0.0;
        none.point = std::vector<double>{};
    }
    return none;
}

/// The certificates of the program with each of the costs (they share phase 1).
std::vector<LinProgCertificate> aux_solve(const LinProg &lp,
                                          const std::vector<std::vector<double>> &costs) {
    if (lp.n > 0) {
        return linprog_certify(lp, costs);
    }
    return std::vector<LinProgCertificate>(costs.size(), aux_no_variables(lp));
}

/// The cost negated: the maximum of f'x is the negated minimum of -f'x.
std::vector<double> aux_negated(std::vector<double> f) {
    for (double &x : f) {
        x = -x;
    }
    return f;
}


// Steps -------------------------------------------------------------------------------------------

/// The program over the rows of a single polytope in halfspace form and the box [lb, ub].
LinProg aux_program(const Polytope &P, std::vector<double> lb, std::vector<double> ub) {
    LinProg lp;
    lp.n = int(P.dim());
    lp.Aineq = aux_host_rows(P.A());
    lp.bineq = aux_host_rows(P.b());
    lp.Aeq = aux_host_rows(P.Ae());
    lp.beq = aux_host_rows(P.be());
    lp.lb = std::move(lb);
    lp.ub = std::move(ub);
    return lp;
}

/// The unit costs of both ends of every coordinate: e_j, then -e_j.
std::vector<std::vector<double>> aux_unit_costs(std::size_t n) {
    std::vector<std::vector<double>> costs;
    costs.reserve(2 * n);
    for (std::size_t j = 0; j < n; ++j) {
        std::vector<double> f(n, 0.0);
        f[j] = 1.0;
        costs.push_back(f);
        f[j] = -1.0;
        costs.push_back(f);
    }
    return costs;
}

/// The proved bounds of every coordinate from the certificates of the unit costs, +-Inf where none
/// is proved, NaN for a set proved empty.
std::pair<std::vector<double>, std::vector<double>>
aux_ends(const std::vector<LinProgCertificate> &solved, std::size_t n) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> lo(n), hi(n);
    for (std::size_t j = 0; j < n; ++j) {
        const LinProgCertificate &low = solved[2 * j], &high = solved[2 * j + 1];
        lo[j] = low.empty ? nan : low.lower.value_or(-inf);
        hi[j] = high.empty ? nan : (high.lower ? -*high.lower : inf);
    }
    return {lo, hi};
}

/// The halfspaces of the program: its rows, then the finite lower and upper sides of the box, and
/// its equalities.
HostH aux_halfspaces(const LinProg &lp) {
    const std::size_t n = std::size_t(lp.n);
    HostH H;
    H.n = lp.n;
    for (std::size_t i = 0; i < lp.bineq.size(); ++i) {
        H.A.emplace_back(lp.Aineq.begin() + std::ptrdiff_t(i * n),
                         lp.Aineq.begin() + std::ptrdiff_t((i + 1) * n));
    }
    H.b = lp.bineq;
    // the finite sides of the box as rows
    for (const double sign : {-1.0, 1.0}) {
        const std::vector<double> &side = sign < 0 ? lp.lb : lp.ub;
        for (std::size_t j = 0; j < n; ++j) {
            if (std::isinf(side[j])) {
                continue;
            }
            Row row(n, 0.0);
            row[j] = sign;
            H.A.push_back(row);
            H.b.push_back(sign * side[j]);
        }
    }
    // the equalities
    for (std::size_t i = 0; i < lp.beq.size(); ++i) {
        H.Ae.emplace_back(lp.Aeq.begin() + std::ptrdiff_t(i * n),
                          lp.Aeq.begin() + std::ptrdiff_t((i + 1) * n));
    }
    H.be = lp.beq;
    return H;
}

/// The maximum from the certificate of -f: the negated lower bound (+Inf where none is proved), and
/// the point that holds exactly, else the solver's point, else NaN.
Polytope::LinearPrograms::Maximum aux_maximum(LinProgCertificate best, int n) {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> x = best.point ? std::move(*best.point) : std::move(best.solved.x);
    if (x.size() != std::size_t(n)) {
        x.assign(std::size_t(n), std::numeric_limits<double>::quiet_NaN());
    }
    return {best.lower ? -*best.lower : inf, std::move(x)};
}

/// Fails unless the programs run on one polytope in halfspace form.
void aux_require_single_h(const Polytope &P) {
    if (!P.is_h_rep() || P.A().ndim() != 2) {
        CORA_FAIL(Error::not_supported, "a single polytope in halfspace form, not a batch");
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearPrograms::LinearPrograms are wrong.
void aux_check_inputs(const std::vector<double> &lb, const std::vector<double> &ub, int64_t n) {
    if (!(aux_box_fits(lb, ub, n))) {
        CORA_FAIL(Error::dimension_mismatch, aux_box_text(lb, ub, n));
    }
}

/// Raises if the inputs of Polytope::linear_programs are wrong.
void aux_check_inputs(const Polytope &self, const std::vector<double> &lb,
                      const std::vector<double> &ub) {
    if (!(aux_box_fits(lb, ub, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, aux_box_text(lb, ub, self.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The programs ------------------------------------------------------------------------------------

Polytope::LinearPrograms::LinearPrograms(const Polytope &P, std::vector<double> lb,
                                         std::vector<double> ub) {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(lb, ub, P.dim());
    }

    // 1. the programs run on one set, checked even inside another operation
    aux_require_single_h(P);
    // 2. the rows of the polytope, the box as bounds
    lp_ = aux_program(P, std::move(lb), std::move(ub));
}

Polytope::LinearPrograms Polytope::linear_programs(std::vector<double> lb,
                                                   std::vector<double> ub) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, lb, ub);
    }

    // 1. the programs
    return {*this, std::move(lb), std::move(ub)};
}


// Emptiness ---------------------------------------------------------------------------------------

bool Polytope::LinearPrograms::is_empty() const {
    // check inputs
    InputChecks checks;

    // 1. the box alone has a point
    if (lp_.bineq.empty() && lp_.beq.empty()) {
        return false;
    }
    // 2. a Farkas certificate of the program for a point
    return aux_solve(lp_, {std::vector<double>(std::size_t(lp_.n), 0.0)}).front().empty;
}


// Ranges and maxima -------------------------------------------------------------------------------

std::optional<std::pair<double, double>>
Polytope::LinearPrograms::range(const std::vector<double> &f) const {
    // check inputs
    InputChecks checks;

    // 1. both ends from the programs of f and -f, checked
    const std::vector<LinProgCertificate> both = aux_solve(lp_, {f, aux_negated(f)});
    // 2. a set proved empty has no range
    if (both[0].empty) {
        return std::nullopt;
    }
    // 3. the proved bounds of the two ends, +-Inf where none is proved
    const double inf = std::numeric_limits<double>::infinity();
    // 4. the range
    return std::pair{both[0].lower.value_or(-inf), both[1].lower ? -*both[1].lower : inf};
}

std::optional<Polytope::LinearPrograms::Maximum>
Polytope::LinearPrograms::maximum(const std::vector<double> &f) const {
    // check inputs
    InputChecks checks;

    // 1. the maximum of f is the negated minimum of -f: the program, checked
    LinProgCertificate best = aux_solve(lp_, {aux_negated(f)}).front();
    // 2. a set proved empty has no maximum
    if (best.empty) {
        return std::nullopt;
    }
    // 3. the proved bound (+Inf where none is) and the point that holds exactly, else the solver's
    return aux_maximum(std::move(best), lp_.n);
}

std::pair<std::vector<double>, std::vector<double>> Polytope::LinearPrograms::bounds() const {
    // check inputs
    InputChecks checks;

    // 1. the unit costs of both ends of every coordinate
    const std::vector<std::vector<double>> costs = aux_unit_costs(std::size_t(lp_.n));
    // 2. solved together, checked
    const std::vector<LinProgCertificate> solved = aux_solve(lp_, costs);
    // 3. the bounds of every coordinate
    return aux_ends(solved, std::size_t(lp_.n));
}


// The Chebyshev center ----------------------------------------------------------------------------

std::optional<std::vector<double>> Polytope::LinearPrograms::chebyshev_center() const {
    // check inputs
    InputChecks checks;

    // 1. the halfspaces of the program
    const HostH H = aux_halfspaces(lp_);
    // 2. the center of the largest ball
    return priv_chebyshev_center(H);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
