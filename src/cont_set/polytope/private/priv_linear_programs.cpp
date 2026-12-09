// priv_linear_programs - the linear programs of a polytope: support values, emptiness, center
//
// The Chebyshev center, boundedness, membership in a hull and the extreme points of a cloud are
// programs too.
//
// The optimum is of a linear function; the center that of the largest ball; the answers also say
// whether a point is a convex combination and the indices of the extreme points.
//
// Syntax:
//           Support s = priv_support(H, direction, true);
//           bool empty = priv_is_empty(H);
//           bool bounded = priv_is_bounded(H);
//           auto c = priv_chebyshev_center(H);
//           bool in = priv_in_hull(points, x);
//           auto kept = priv_extreme_points(points);
//
// Inputs:
//           H - a single polytope in halfspace form
//           points - rows of n numbers
//
// Outputs:
//           R - the optimum, whether the set has a point or is bounded, a center, extreme points
//
// See also: priv_compact, priv_vertices, linprog

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@polytope/private/priv_supportFunc.m
// CORA: contSet/@polytope/private/priv_representsa_emptySet.m
// CORA: contSet/@polytope/private/priv_feasiblePoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tolerance.h"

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

/// The rows row-major.
std::vector<double> aux_flatten(const Rows &rows) {
    std::vector<double> flat;
    for (const Row &row : rows) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return flat;
}

/// The program min f'x over the polytope H, free variables.
LinProgResult aux_solve(const HostH &H, const Row &f) {
    LinProg lp;
    lp.n = int(H.n);
    lp.f = f;
    lp.Aineq = aux_flatten(H.A);
    lp.bineq = H.b;
    lp.Aeq = aux_flatten(H.Ae);
    lp.beq = H.be;
    return linprog(lp);
}

/// Whether a row 0 <= b or 0 = b cannot hold (the row has only zeros).
bool aux_infeasible_zero_row(const HostH &H) {
    const auto zero_row = [](const Row &a) {
        return std::all_of(a.begin(), a.end(),
                           [](double x) { return std::abs(x) <= machine_eps(); });
    };
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        if (zero_row(H.A[i]) && H.b[i] < 0.0) {
            return true;
        }
    }
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        if (zero_row(H.Ae[i]) && std::abs(H.be[i]) > machine_eps()) {
            return true;
        }
    }
    return false;
}

/// The answer for an unbounded set: the value is the infinity of the direction.
Support aux_unbounded(bool upper) {
    Support s;
    s.status = Support::Status::unbounded;
    s.value = upper ? kInf : -kInf;
    return s;
}

/// The objective of the program: the direction, negated for the maximum.
Row aux_objective(const Row &direction, bool upper) {
    Row f = direction;
    if (upper) {
        for (double &x : f) {
            x = -x;
        }
    }
    return f;
}

/// The support value from the result of the program min f'x: its optimum and point, +-Inf for an
/// empty set, or +-Inf with the point at infinity along the improving direction when unbounded.
Support aux_support_of(const LinProgResult &r, const Row &f, bool upper) {
    Support s;
    if (r.status == LinProgResult::Status::optimal) {
        s.status = Support::Status::optimal;
        s.value = upper ? -r.fval : r.fval;
        s.x = r.x;
    } else if (r.status == LinProgResult::Status::infeasible) {
        s.status = Support::Status::infeasible;
        s.value = upper ? -kInf : kInf;
    } else {
        s.status = Support::Status::unbounded;
        s.value = upper ? kInf : -kInf;
        // the point at infinity along the improving direction
        s.x.resize(f.size());
        for (std::size_t i = 0; i < f.size(); ++i) {
            s.x[i] = f[i] > 0 ? -kInf : (f[i] < 0 ? kInf : 0.0);
        }
    }
    return s;
}

/// Whether a one-dimensional set is empty, by its vertices.
bool aux_empty_1d(const HostH &H) {
    bool empty = false;
    priv_vertices_1d(H, empty);
    return empty;
}

/// Whether a one-dimensional set is bounded: no vertex is infinite.
bool aux_bounded_1d(const HostH &H) {
    bool empty = false;
    const Row v = priv_vertices_1d(H, empty);
    return std::none_of(v.begin(), v.end(), [](double x) { return std::isinf(x); });
}

/// Whether every coordinate is restricted by some row.
bool aux_all_restricted(const HostH &H) {
    for (int64_t j = 0; j < H.n; ++j) {
        bool restricted = false;
        for (const Row &a : H.A) {
            restricted = restricted || a[j] != 0.0;
        }
        for (const Row &a : H.Ae) {
            restricted = restricted || a[j] != 0.0;
        }
        if (!restricted) {
            return false;
        }
    }
    return true;
}

/// The direction of the axis i in n dimensions, or the all-ones negative for i = n.
Row aux_axis_or_diagonal(int64_t n, int64_t i) {
    Row direction(std::size_t(n), i < n ? 0.0 : -1.0);
    if (i < n) {
        direction[i] = 1.0;
    }
    return direction;
}

/// Whether the support function along the axes and the diagonal of a simplex is finite; an
/// infeasible program means an empty set, which is bounded.
bool aux_finite_along_axes(const HostH &H) {
    for (int64_t i = 0; i <= H.n; ++i) {
        const Support s = priv_support(H, aux_axis_or_diagonal(H.n, i), true);
        if (s.status == Support::Status::unbounded) {
            return false;
        }
        if (s.status == Support::Status::infeasible) {
            return true;
        }
    }
    return true;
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

/// The unit vector of the axis i in n dimensions.
Row aux_unit_direction(int64_t n, int64_t i) {
    Row direction(std::size_t(n), 0.0);
    direction[std::size_t(i)] = 1.0;
    return direction;
}

/// The feasibility program of the hull: sum_k lambda_k v_k = x, sum_k lambda_k = 1, lambda >= 0.
LinProg aux_hull_program(const Rows &points, const Row &x) {
    const std::size_t n = x.size(), p = points.size();
    LinProg lp;
    lp.n = int(p);
    lp.f.assign(p, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = 0; k < p; ++k) {
            lp.Aeq.push_back(points[k][i]);
        }
        lp.beq.push_back(x[i]);
    }
    for (std::size_t k = 0; k < p; ++k) {
        lp.Aeq.push_back(1.0);
    }
    lp.beq.push_back(1.0);
    lp.lb.assign(p, 0.0);
    return lp;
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

} // namespace


// ===========================================  MAIN  =========================================== //

// Support values ----------------------------------------------------------------------------------

Support priv_support(const HostH &H, const Row &direction, bool upper) {
    // 1. without any constraint the set is R^n
    if (H.A.empty() && H.Ae.empty()) {
        return aux_unbounded(upper);
    }
    // 2. the objective of the program: the direction, negated for the maximum
    const Row f = aux_objective(direction, upper);
    // 3. the program min f'x over the polytope
    const LinProgResult r = aux_solve(H, f);
    // 4. its optimum, or the infinity of an empty or an unbounded set
    return aux_support_of(r, f, upper);
}


// Emptiness and boundedness -----------------------------------------------------------------------

bool priv_is_empty(const HostH &H) {
    // 1. in 1D the vertices tell
    if (H.n == 1) {
        return aux_empty_1d(H);
    }
    // 2. without rows the set is R^n
    if (H.b.empty() && H.be.empty()) {
        return false;
    }
    // 3. a row 0 <= b with b < 0 or 0 = b with b != 0 has no solution
    if (aux_infeasible_zero_row(H)) {
        return true;
    }
    // 4. without coordinates the rows are trivial
    if (H.n == 0) {
        return false;
    }
    // 5. else a program with the zero objective is infeasible
    return aux_solve(H, Row(std::size_t(H.n), 0.0)).status == LinProgResult::Status::infeasible;
}

bool priv_is_bounded(const HostH &H) {
    // 1. in 1D no vertex is infinite
    if (H.n == 1) {
        return aux_bounded_1d(H);
    }
    // 2. a coordinate that no row restricts is free
    if (!aux_all_restricted(H)) {
        return false;
    }
    // 3. the support function along the axes and the diagonal of a simplex is finite
    return aux_finite_along_axes(H);
}

std::optional<Row> priv_chebyshev_center(const HostH &H) {
    // 1. the program in the variables (x, r) that maximizes the radius r
    const LinProg lp = aux_chebyshev_program(H);
    // 2. its solution
    const LinProgResult r = linprog(lp);
    // 3. no solution: empty
    if (r.status == LinProgResult::Status::infeasible) {
        return std::nullopt;
    }
    // 4. a radius without bound: the center is not defined
    if (r.status == LinProgResult::Status::unbounded) {
        return Row(std::size_t(H.n), std::numeric_limits<double>::quiet_NaN());
    }
    // 5. the center x
    return Row(r.x.begin(), r.x.begin() + H.n);
}

std::optional<std::pair<Row, Row>> priv_box_bounds(const HostH &H) {
    // 1. the bounds of every coordinate
    Row lower(static_cast<std::size_t>(H.n)), upper(static_cast<std::size_t>(H.n));
    // 2. each coordinate's largest value first, which reveals an empty set, then its least
    for (int64_t i = 0; i < H.n; ++i) {
        const Row direction = aux_unit_direction(H.n, i);
        const Support up = priv_support(H, direction, true);
        // no point: the set is empty
        if (up.status == Support::Status::infeasible) {
            return std::nullopt;
        }
        upper[std::size_t(i)] = up.value;
        lower[std::size_t(i)] = priv_support(H, direction, false).value;
    }
    // 3. the interval
    return std::pair{lower, upper};
}


// Hulls of points ---------------------------------------------------------------------------------

bool priv_in_hull(const Rows &points, const Row &x) {
    // 1. no point has no hull
    if (points.empty()) {
        return false;
    }
    // 2. the program: weights lambda >= 0 that sum to 1 and combine the points to x
    const LinProg lp = aux_hull_program(points, x);
    // 3. the point is in the hull if the program has a solution
    return linprog(lp).status == LinProgResult::Status::optimal;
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
