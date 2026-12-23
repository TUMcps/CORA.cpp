// priv_solver_programs - the programs' answers that no theorem covers
//
// The Chebyshev center, the points of a support or a maximum, the verdicts of one dimension by
// vertices (unchecked) and the programs without variables are what the simplex method answers
// within its tolerance. While the programs are checked (linprog_checked), three answers that change
// a set are proved first: a point is in a hull (so dropped by priv_extreme_points) only with
// weights that hold in exact arithmetic, a set is bounded before an enumeration only with proved
// bounds, and empty (no Chebyshev center) only with a Farkas certificate. Nothing here is certified
// by CORALean; the checked programs are in priv_linear_programs.cpp and linear_programs.cpp.
//
// Syntax:
//           auto c = priv_chebyshev_center(H);
//           auto x = lp.chebyshev_center();
//           bool in = priv_in_hull(points, x);
//           auto kept = priv_extreme_points(points);
//           bool bounded = priv_solver_bounded(H);
//           auto x = priv_maximizer(std::move(best), n);
//           auto y = priv_solver_point(q, f, proved);
//           auto none = priv_no_variables(lp);
//           bool empty = priv_empty_1d(H);
//
// Inputs:
//           H - a single polytope in halfspace form
//           lp - the programs of a polytope cut by a box
//           points - rows of n numbers
//           best - the certificate of a program
//           q - the certificate of the program min f'x
//           f - its cost
//           proved - whether a bound of it is proved
//
// Outputs:
//           c - the center of the largest ball (NaN where its radius is unbounded)
//           x - the same, of the programs of a box
//           in - whether x lies in the hull of the points
//           kept - the indices of the extreme points
//           bounded - whether the set is bounded: checked proved, else as the solver finds it
//           y - the solver's point of a support
//           none - the certificate of a program without variables
//           empty - whether the vertices of a 1D set are none
//
// See also: priv_linear_programs, linprog

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@polytope/private/priv_feasiblePoint.m
// CORA.cpp: coracpp/polytope/solver_programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "global/exact_rational.h"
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

/// The feasibility program of the hull: sum_k lambda_k v_k = x, sum_k lambda_k = 1, lambda >= 0. In
/// a coordinate in which all points are near x (closer than 2^-10 of its size), the point x is
/// taken off, which does not round there: the points would be equal for the solver.
LinProg aux_hull_program(const Rows &points, const Row &x) {
    const std::size_t n = x.size(), p = points.size();
    LinProg lp;
    lp.n = int(p);
    lp.f.assign(p, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const bool near = std::all_of(points.begin(), points.end(), [&](const Row &v) {
            return std::abs(v[i] - x[i]) < 0x1p-10 * std::abs(x[i]);
        });
        const double origin = near ? x[i] : 0.0;
        for (std::size_t k = 0; k < p; ++k) {
            lp.Aeq.push_back(points[k][i] - origin);
        }
        lp.beq.push_back(x[i] - origin);
    }
    for (std::size_t k = 0; k < p; ++k) {
        lp.Aeq.push_back(1.0);
    }
    lp.beq.push_back(1.0);
    lp.lb.assign(p, 0.0);
    return lp;
}


// Weights proved in exact arithmetic --------------------------------------------------------------

/// Whether the hull program's equalities, solved exactly for the weights of x above `noise` (the
/// others 0), have a nonnegative solution: then the point is a convex combination of the points.
bool aux_weights_proved(const LinProg &lp, const std::vector<double> &x, double noise) {
    std::vector<std::size_t> support;
    for (std::size_t k = 0; k < x.size(); ++k) {
        if (x[k] > noise) {
            support.push_back(k);
        }
    }
    const std::size_t p = std::size_t(lp.n);
    std::vector<std::vector<ExactRational>> M(lp.beq.size());
    std::vector<ExactRational> t;
    for (std::size_t i = 0; i < lp.beq.size(); ++i) {
        for (const std::size_t k : support) {
            M[i].push_back(ExactRational::from_double(lp.Aeq[i * p + k]));
        }
        t.push_back(ExactRational::from_double(lp.beq[i]));
    }
    const std::optional<std::vector<ExactRational>> w = exact_solve(M, t, support.size());
    return w &&
           std::all_of(w->begin(), w->end(), [](const ExactRational &q) { return q.sign() >= 0; });
}

/// The points that are still kept, except the point i.
Rows aux_others(const Rows &points, const std::vector<bool> &keep, std::size_t i) {
    Rows others;
    for (std::size_t k = 0; k < points.size(); ++k) {
        if (k != i && keep[k]) {
            others.push_back(points[k]);
        }
    }
    return others;
}

/// The indices of the true flags.
std::vector<int64_t> aux_indices(const std::vector<bool> &keep) {
    std::vector<int64_t> kept;
    for (std::size_t i = 0; i < keep.size(); ++i) {
        if (keep[i]) {
            kept.push_back(int64_t(i));
        }
    }
    return kept;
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
    if (r.status != LinProgResult::Status::optimal) {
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


// Hulls of points ---------------------------------------------------------------------------------

bool priv_in_hull(const Rows &points, const Row &x) {
    // 1. no point has no hull
    if (points.empty()) {
        return false;
    }
    // 2. the program: weights lambda >= 0 that sum to 1 and combine the points to x
    const LinProg lp = aux_hull_program(points, x);
    // 3. the program solved
    const LinProgResult r = linprog(linprog_scale_rows(lp, kKeepRows));
    // 4. without weights the point is not in the hull
    if (r.status != LinProgResult::Status::optimal) {
        return false;
    }
    // 5. checked, only weights that hold exactly: no point outside is inside, no hull shrinks
    return !linprog_checked() || aux_weights_proved(lp, r.x, 0.0) ||
           aux_weights_proved(lp, r.x, numerics::kSimplexFeasible);
}

std::vector<int64_t> priv_extreme_points(const Rows &points) {
    // 1. the number of points, and which are kept
    const std::size_t count = points.size();
    std::vector<bool> keep(count, true);
    // 2. from the back, so that of equal points the first stays: a point in the others' hull goes
    for (std::size_t i = count; i-- > 0;) {
        const Rows others = aux_others(points, keep, i);
        if (!others.empty() && priv_in_hull(others, points[i])) {
            keep[i] = false;
        }
    }
    // 3. the indices of the points that are kept
    return aux_indices(keep);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
