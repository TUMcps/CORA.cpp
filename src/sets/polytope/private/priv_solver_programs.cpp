// priv_solver_programs - the programs' answers that no theorem covers
//
// The Chebyshev center, the points of a support or a maximum, the verdicts of one dimension by
// vertices (unchecked) and the programs without variables are what the simplex method answers
// within its tolerance. While the programs are checked (linprog_checked), two answers that change a
// set are proved first: a set is bounded before an enumeration only with proved bounds, and empty
// (no Chebyshev center) only with a Farkas certificate. CORALean certifies none of these; the hulls
// of points are in priv_hull.cpp, the checked programs in priv_linear_programs.cpp and
// linear_programs.cpp.
//
// Syntax:
//           auto c = priv_chebyshev_center(H);
//           auto x = lp.chebyshev_center();
//           bool bounded = priv_solver_bounded(H);
//           auto x = priv_maximizer(std::move(best), n);
//           auto y = priv_solver_point(q, f, proved);
//           auto none = priv_no_variables(lp);
//           bool empty = priv_empty_1d(H);
//
// Inputs:
//           H - a single polytope in halfspace form
//           lp - the programs of a polytope cut by a box
//           best - the certificate of a program
//           q - the certificate of the program min f'x
//           f - its cost
//           proved - whether a bound of it is proved
//
// Outputs:
//           c - the center of the largest ball (NaN where its radius is unbounded)
//           x - the same, of the programs of a box
//           bounded - whether the set is bounded: checked proved, else as the solver finds it
//           y - the solver's point of a support
//           none - the certificate of a program without variables
//           empty - whether the vertices of a 1D set are none
//
// See also: priv_linear_programs, linprog

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@polytope/private/priv_feasiblePoint.m
// CORA.cpp: coracpp/polytope/solver_programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/polytope/private/priv.h"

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

constexpr double kInf = std::numeric_limits<double>::infinity();
/// Rows of the size one up to this factor go to the solver as they are; others are scaled for its
/// absolute tolerances.
constexpr double kKeepRows = 0x1p10;

/// The rows row-major.
std::vector<double> aux_flatten(const Rows &rows) {
    std::vector<double> flat;
    for (const Row &row : rows) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return flat;
}

/// The program over the polytope H, free variables, without a cost.
LinProg aux_program_of(const HostH &H) {
    LinProg lp;
    lp.n = int(H.n);
    lp.Aineq = aux_flatten(H.A);
    lp.bineq = H.b;
    lp.Aeq = aux_flatten(H.Ae);
    lp.beq = H.be;
    return lp;
}

/// Whether the solver finds every axis and the diagonal -(1, ..., 1) bounded above (the corners of
/// a simplex around the set), or no point at all.
bool aux_solver_finite_along_axes(const HostH &H) {
    std::vector<Row> costs;
    for (int64_t j = 0; j <= H.n; ++j) {
        // maximize e_j, then the diagonal: minimize -e_j, then the sum
        Row f(std::size_t(H.n), j < H.n ? 0.0 : 1.0);
        if (j < H.n) {
            f[std::size_t(j)] = -1.0;
        }
        costs.push_back(f);
    }
    const std::vector<LinProgResult> rs =
        linprog_costs(linprog_scale_rows(aux_program_of(H), kKeepRows), costs);
    return std::none_of(rs.begin(), rs.end(), [](const LinProgResult &r) {
        return r.status == LinProgResult::Status::unbounded;
    });
}

/// The program of the Chebyshev center: variables (x, r), maximize the radius r, a_i x + |a_i| r <=
/// b_i, Ae x = be, r >= 0.
LinProg aux_chebyshev_program(const HostH &H) {
    LinProg lp;
    lp.n = int(H.n + 1);
    lp.f.assign(std::size_t(lp.n), 0.0);
    lp.f[std::size_t(H.n)] = -1.0;
    for (Row row : H.A) {
        // the row's length multiplies the radius
        double norm = 0.0;
        for (const double a : row) {
            norm += a * a;
        }
        row.push_back(std::sqrt(norm));
        lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
    }
    lp.bineq = H.b;
    // the equalities do not involve the radius
    for (const Row &a : H.Ae) {
        lp.Aeq.insert(lp.Aeq.end(), a.begin(), a.end());
        lp.Aeq.push_back(0.0);
    }
    lp.beq = H.be;
    lp.lb.assign(std::size_t(lp.n), -kInf);
    lp.lb[std::size_t(H.n)] = 0.0;
    return lp;
}


// Programs without a set of their own -------------------------------------------------------------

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

/// Whether the rows of a program without variables, 0 <= b and 0 = be, hold: exactly while the
/// programs are checked (linprog_checked), else up to the simplex tolerance.
bool aux_rows_without_variables_hold(const LinProg &lp) {
    const double tol = linprog_checked() ? 0.0 : numerics::kSimplexFeasible;
    return std::all_of(lp.beq.begin(), lp.beq.end(),
                       [tol](double x) { return std::abs(x) <= tol; }) &&
           std::all_of(lp.bineq.begin(), lp.bineq.end(), [tol](double x) { return x >= -tol; });
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The answers that no theorem covers --------------------------------------------------------------

std::vector<double> priv_maximizer(LinProgCertificate best, std::size_t n) {
    // 1. the point that holds exactly, else the solver's
    std::vector<double> x = best.point ? std::move(*best.point) : std::move(best.solved.x);
    // 2. without either, NaN
    if (x.size() != n) {
        x.assign(n, std::numeric_limits<double>::quiet_NaN());
    }
    // 3. the point
    return x;
}

Row priv_solver_point(const LinProgCertificate &q, const Row &f, bool proved) {
    // 1. the solver's point
    Row x = q.solved.x;
    // 2. without one, where no bound is proved: the point at infinity along the improving direction
    if (x.empty() && !proved) {
        x.resize(f.size());
        for (std::size_t i = 0; i < f.size(); ++i) {
            x[i] = f[i] > 0 ? -kInf : (f[i] < 0 ? kInf : 0.0);
        }
    }
    // 3. the point
    return x;
}

LinProgCertificate priv_no_variables(const LinProg &lp) {
    // 1. the rows read 0 <= b and 0 = be: exact while checked, else up to the simplex tolerance
    const bool feasible = aux_rows_without_variables_hold(lp);
    // 2. every cost is 0 at the point of no coordinates
    LinProgCertificate none;
    none.empty = !feasible;
    // 3. a set of one point has the bounds 0 and that point
    if (feasible) {
        none.lower = 0.0;
        none.upper = 0.0;
        none.point = std::vector<double>{};
    }
    // 4. the certificate
    return none;
}


// Boundedness and emptiness in one dimension, by the vertices -------------------------------------

bool priv_empty_1d(const HostH &H) {
    // 1. the compaction of the vertices finds the empty set, within its tolerance
    bool empty = false;
    priv_vertices_1d(H, empty);
    // 2. the verdict
    return empty;
}

bool priv_bounded_1d(const HostH &H) {
    // 1. the vertices of the set
    bool empty = false;
    const Row v = priv_vertices_1d(H, empty);
    // 2. none of them infinite
    return std::none_of(v.begin(), v.end(), [](double x) { return std::isinf(x); });
}

// Boundedness, as the solver finds it -------------------------------------------------------------

bool priv_solver_bounded(const HostH &H) {
    // 1. checked, only proved bounds count: a vertex enumeration of an unbounded set would lose it
    if (linprog_checked()) {
        return priv_is_bounded(H);
    }
    // 2. in 1D no vertex is infinite
    if (H.n == 1) {
        return priv_bounded_1d(H);
    }
    // 3. a coordinate that no row restricts is free
    if (!priv_all_restricted(H)) {
        return false;
    }
    // 4. the solver finds no direction of the axes and the diagonal unbounded
    return aux_solver_finite_along_axes(H);
}


// The Chebyshev center ----------------------------------------------------------------------------

std::optional<Row> priv_chebyshev_center(const HostH &H) {
    // 1. the program in the variables (x, r) that maximizes the radius r
    const LinProg lp = aux_chebyshev_program(H);
    // 2. its solution
    const LinProgResult r = linprog(linprog_scale_rows(lp, kKeepRows));
    // 3. no solution: empty, checked only with a certificate
    if (r.status == LinProgResult::Status::infeasible && (!linprog_checked() || priv_is_empty(H))) {
        return std::nullopt;
    }
    // 4. a radius without bound, or a "no solution" without its proof: the center is not defined
    if (r.status != LinProgResult::Status::optimal || r.x.size() != std::size_t(lp.n)) {
        return Row(std::size_t(H.n), std::numeric_limits<double>::quiet_NaN());
    }
    // 5. the center x
    return Row(r.x.begin(), r.x.begin() + H.n);
}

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
