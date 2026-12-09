// linear_programs - the linear programs over a polytope cut by an interval, prepared for many costs
//
// The interval stays the bounds lb <= x <= ub of every program; the rows are the halfspaces of the
// polytope. Without variables the programs read 0 <= b and 0 = be and are decided up to the simplex
// tolerance. The programs of different costs share the first phase of the simplex method.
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
//           lb - lower bounds of the interval (n values)
//           ub - upper bounds of the interval (n values)
//           f - a cost (n values)
//
// Outputs:
//           lp - the prepared programs
//           empty - whether no point of the polytope lies in the interval
//           r - the least and the largest value of f'x, none if there is no point
//           best - the largest value of f'x and a point that takes it, none if empty or unbounded
//           lo - the least value of every coordinate
//           hi - the largest value of every coordinate
//           x - the center of the largest ball in the polytope and the interval
//
// See also: ConZonotope, linprog

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the interval of the factors of a constrained zonotope is part of the programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the interval has n bounds on each side, and the refusal if not.
bool aux_box_fits(const std::vector<double> &lb, const std::vector<double> &ub, int64_t n) {
    return int64_t(lb.size()) == n && int64_t(ub.size()) == n;
}
std::string aux_box_text(const std::vector<double> &lb, const std::vector<double> &ub, int64_t n) {
    return "linear_programs: the interval needs " + std::to_string(n) + " bounds per side, got " +
           std::to_string(lb.size()) + " and " + std::to_string(ub.size());
}

/// The values of a (rows, cols) matrix on the host, row-major; none for zero rows.
std::vector<double> aux_host_rows(const Tensor &T) {
    return T.shape()[0] == 0 ? std::vector<double>{} : T.data();
}

/// The program without variables: the rows read 0 <= b and 0 = be, which hold up to the
/// feasibility tolerance of the simplex method; the optimum is 0.
LinProgResult aux_no_variables(const LinProg &lp) {
    const auto small = [](double x) { return std::abs(x) <= numerics::kSimplexFeasible; };
    const bool feasible = std::all_of(lp.beq.begin(), lp.beq.end(), small) &&
                          std::all_of(lp.bineq.begin(), lp.bineq.end(),
                                      [](double x) { return x >= -numerics::kSimplexFeasible; });
    LinProgResult none;
    none.status = feasible ? LinProgResult::Status::optimal : LinProgResult::Status::infeasible;
    none.fval = feasible ? 0.0 : none.fval;
    return none;
}

/// The program with each of the costs (they share phase 1).
std::vector<LinProgResult> aux_solve(const LinProg &lp,
                                     const std::vector<std::vector<double>> &costs) {
    if (lp.n > 0) {
        return linprog_costs(lp, costs);
    }
    return std::vector<LinProgResult>(costs.size(), aux_no_variables(lp));
}

/// The program with the one cost f.
LinProgResult aux_solve(LinProg lp, const std::vector<double> &f) {
    if (lp.n == 0) {
        return aux_no_variables(lp);
    }
    lp.f = f;
    return linprog(lp);
}


// Steps -------------------------------------------------------------------------------------------

/// The program over the rows of a single polytope in halfspace form and the interval [lb, ub].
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

/// The bounds of every coordinate from the solutions of the unit costs.
std::pair<std::vector<double>, std::vector<double>>
aux_ends(const std::vector<LinProgResult> &solved, std::size_t n) {
    std::vector<double> lo(n), hi(n);
    for (std::size_t j = 0; j < n; ++j) {
        lo[j] = solved[2 * j].fval;
        hi[j] = -solved[2 * j + 1].fval;
    }
    return {lo, hi};
}

/// The halfspaces of the program: its rows, then the finite lower and upper sides of the interval,
/// and its equalities.
HostH aux_halfspaces(const LinProg &lp) {
    const std::size_t n = std::size_t(lp.n);
    HostH H;
    H.n = lp.n;
    for (std::size_t i = 0; i < lp.bineq.size(); ++i) {
        H.A.emplace_back(lp.Aineq.begin() + std::ptrdiff_t(i * n),
                         lp.Aineq.begin() + std::ptrdiff_t((i + 1) * n));
    }
    H.b = lp.bineq;
    // the finite sides of the interval as rows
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

/// Fails unless the programs run on one polytope in halfspace form.
void aux_require_single_h(const Polytope &P) {
    if (!P.is_h_rep() || P.A().ndim() != 2) {
        CORA_FAIL(Error::not_supported,
                  "LinearPrograms: a single polytope in halfspace form, not a batch");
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
    // 2. the rows of the polytope, the interval as bounds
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

    // 1. the interval alone has a point
    if (lp_.bineq.empty() && lp_.beq.empty()) {
        return false;
    }
    // 2. a program for the point
    return aux_solve(lp_, std::vector<double>(std::size_t(lp_.n), 0.0)).status !=
           LinProgResult::Status::optimal;
}


// Ranges and maxima -------------------------------------------------------------------------------

std::optional<std::pair<double, double>>
Polytope::LinearPrograms::range(const std::vector<double> &f) const {
    // check inputs
    InputChecks checks;

    // 1. both ends from the programs of f and -f
    std::vector<double> neg = f;
    // 2. the negated cost
    for (double &x : neg) {
        x = -x;
    }
    // 3. both programs
    const std::vector<LinProgResult> both = aux_solve(lp_, {f, neg});
    // 4. the two ends
    const LinProgResult &lower = both[0], &upper = both[1];
    // 5. no lower end
    if (lower.status != LinProgResult::Status::optimal) {
        return std::nullopt;
    }
    // 6. no upper end
    if (upper.status != LinProgResult::Status::optimal) {
        return std::nullopt;
    }
    // 7. the range
    return std::pair{lower.fval, -upper.fval};
}

std::optional<Polytope::LinearPrograms::Maximum>
Polytope::LinearPrograms::maximum(const std::vector<double> &f) const {
    // check inputs
    InputChecks checks;

    // 1. the maximum of f is the negated minimum of -f
    std::vector<double> neg = f;
    // 2. the negated cost
    for (double &x : neg) {
        x = -x;
    }
    // 3. the program
    LinProgResult best = aux_solve(lp_, neg);
    // 4. no maximum
    if (best.status != LinProgResult::Status::optimal) {
        return std::nullopt;
    }
    // 5. the maximum
    return Maximum{-best.fval, std::move(best.x)};
}

std::pair<std::vector<double>, std::vector<double>> Polytope::LinearPrograms::bounds() const {
    // check inputs
    InputChecks checks;

    // 1. the unit costs of both ends of every coordinate
    const std::vector<std::vector<double>> costs = aux_unit_costs(std::size_t(lp_.n));
    // 2. solved together
    const std::vector<LinProgResult> solved = aux_solve(lp_, costs);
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
