// robustness - the signed distance of points to the boundary of a specification
//
// The set of the specification is converted to a polytope. A point inside a safe set or an
// invariant has the distance to the nearest facet hyperplane (rows normalized), positive. A point
// outside has minus its Euclidean distance to the set. An unsafe set reverses the signs.
// Equalities count as two inequalities. For a trajectory only the points inside the window count;
// if none is, the trajectory is interpolated at the center of the window. A custom or logic
// specification is Error::not_supported, a timed one without one time per point
// Error::special_error. For a list, the least value.
//
// Syntax:
//           values = robustness(spec, points);
//           val = robustness(spec, points, times);
//           val = robustness(specs, points, times);
//           val = robustness(specs, trajectory);
//
// Inputs:
//           spec - a specification with a set
//           specs - a list of specifications with sets
//           points - the points (N, n), one per row
//           times - the time of each point, one per point; optional
//           trajectory - trajectories: the least value over them, of the outputs y or, without
//             outputs, of the states x
//
// Outputs:
//           values - the robustness of each point (N), the least over the list for a list
//           val - the least robustness over the points in the window, Inf if there is none
//
// See also: Specification::check_points

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       24-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/robustness.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/specification.h"
#include "specification/private/priv_polytope_of.h"
#include "specification/private/priv_project_polytope.h"
#include "specification/private/priv_runs.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

using namespace cora::sets;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// std::min, and NaN if either is NaN (std::min drops a NaN in its second argument).
double aux_min(double a, double b) { return std::isnan(b) ? b : std::min(a, b); }


// The halfspaces and the distance to them ---------------------------------------------------------

/// The halfspaces C x <= d of the set with unit rows; an equality is two of them.
struct Halfspaces {
    int64_t n = 0;
    std::vector<double> C, d; ///< (m, n) row-major, (m)
};

Halfspaces aux_halfspaces(const Polytope &P) {
    const Polytope::Constraints c = P.constraints();
    std::vector<Tensor> A{c.A}, b{c.b};
    if (c.Ae.numel() > 0) {
        A.push_back(c.Ae);
        b.push_back(c.be);
        A.push_back(-c.Ae);
        b.push_back(-c.be);
    }
    const Polytope unit =
        Polytope(Tensor::concat(A, 0), Tensor::concat(b, 0)).normalize_constraints("A");
    if (unit.b().numel() == 0) {
        CORA_FAIL(Error::wrong_value, "the set of the specification has no halfspaces");
    }
    return {unit.A().shape()[1], unit.A().data(), unit.b().data()};
}

/// The Euclidean distance of the point p outside {x | C x <= d}: to its nearest point q. CORA
/// takes a distance to one hyperplane, to a vertex or in the 1-norm by the number of violated rows,
/// which is not one metric (CORALean Specification.distancePolyPointCora_norm_counterexample).
double aux_distance(const Halfspaces &H, const std::vector<double> &p) {
    std::vector<double> q;
    if (!priv_project_polytope(H.C, H.d, p.size(), p, q)) {
        CORA_FAIL(Error::solver_issue, "the distance to the set could not be computed");
    }
    double sum = 0;
    for (std::size_t j = 0; j < p.size(); ++j) {
        sum += (q[j] - p[j]) * (q[j] - p[j]);
    }
    return std::sqrt(sum);
}


// The points and their window ---------------------------------------------------------------------

/// The robustness of one point.
double aux_point(const Specification &spec, const Polytope &P, const Halfspaces &H,
                 const Tensor &p) {
    const std::vector<double> x = p.data();
    const bool inside = P.contains(p).all();
    double nearest = 0;
    if (inside) {
        nearest = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < H.d.size(); ++i) {
            double v = -H.d[i];
            for (std::size_t j = 0; j < x.size(); ++j) {
                v += H.C[i * x.size() + j] * x[j];
            }
            nearest = aux_min(nearest, std::abs(v));
        }
    } else {
        nearest = aux_distance(H, x);
    }
    const bool safe = spec.type() != SpecType::unsafe_set;
    // inside a safe set is positive, outside it negative; an unsafe set the other way around
    return inside == safe ? nearest : -nearest;
}

/// The values of the points in the window, with their times (those of the interpolated one).
void aux_window(const Specification &spec, const Tensor &points, const std::vector<double> &times,
                double tol, std::vector<std::size_t> &active, Tensor &used) {
    const std::size_t N = static_cast<std::size_t>(points.shape()[0]);
    const int64_t n = points.shape()[1];
    used = points;
    for (std::size_t i = 0; i < N; ++i) {
        if (!spec.time() ||
            (spec.time()->first - tol <= times[i] && times[i] <= spec.time()->second + tol)) {
            active.push_back(i);
        }
    }
    if (!spec.time() || !active.empty()) {
        return;
    }
    // no point in the window: linear interpolation at its center
    const double center = 0.5 * (spec.time()->first + spec.time()->second);
    std::vector<std::size_t> order(N);
    for (std::size_t i = 0; i < N; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return times[a] < times[b]; });
    if (N < 2 || center < times[order.front()] || center > times[order.back()]) {
        CORA_FAIL(Error::special_error, "the window lies outside the times given");
    }
    std::size_t hi = 1;
    while (hi + 1 < N && times[order[hi]] < center) {
        ++hi;
    }
    const std::size_t a = order[hi - 1], b = order[hi];
    const double w = (center - times[a]) / (times[b] - times[a]);
    const std::vector<double> d = points.data();
    std::vector<double> row(static_cast<std::size_t>(n));
    for (std::size_t j = 0; j < row.size(); ++j) {
        row[j] = (1 - w) * d[a * row.size() + j] + w * d[b * row.size() + j];
    }
    used = Tensor::like(points, row, {1, n});
    active = {0};
}

/// The values of the points the specification is active for.
std::vector<double> aux_values(const Specification &spec, const Tensor &points,
                               const std::vector<double> &times, double tol) {
    // the inputs, which the public entries pass on
    if (spec.type() == SpecType::custom || spec.type() == SpecType::logic) {
        CORA_FAIL(Error::not_supported, "not supported for custom or logic specifications");
    }
    if (points.ndim() != 2) {
        CORA_FAIL(Error::wrong_value, "give the points as (N, n), one per row");
    }
    if (spec.time() && times.size() != static_cast<std::size_t>(points.shape()[0])) {
        CORA_FAIL(Error::special_error, "a timed specification needs one time per point");
    }
    if (std::any_of(times.begin(), times.end(), [](double t) { return std::isnan(t); })) {
        CORA_FAIL(Error::wrong_value, "a time is NaN, which lies in no window");
    }
    const Polytope P = priv_polytope_of(spec.set());
    const Halfspaces H = aux_halfspaces(P);
    std::vector<std::size_t> active;
    Tensor used;
    aux_window(spec, points, times, tol, active, used);
    const int64_t n = used.shape()[1];
    const std::vector<double> d = used.data();
    // the value of each point the specification is active for
    std::vector<double> out;
    for (const std::size_t i : active) {
        const std::vector<double> row(d.begin() + i * n, d.begin() + (i + 1) * n);
        out.push_back(aux_point(spec, P, H, Tensor::like(points, row, {n})));
    }
    return out;
}


/// The least value over the specifications, point by point.
std::vector<double> aux_least_values(const std::vector<Specification> &specs, const Tensor &points,
                                     double tol) {
    std::vector<double> val;
    for (std::size_t k = 0; k < specs.size(); ++k) {
        const std::vector<double> v = aux_values(specs[k], points, {}, tol);
        if (k == 0) {
            val = v;
        }
        // not an input check: the number of points follows from the windows
        if (v.size() != val.size()) {
            CORA_FAIL(Error::special_error, "the specifications are active for different points");
        }
        for (std::size_t i = 0; i < v.size(); ++i) {
            val[i] = aux_min(val[i], v[i]);
        }
    }
    return val;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of robustness are wrong.
void aux_check_inputs() { check_tol(std::nullopt); }

/// Raises if a trajectory has no values.
void aux_check_inputs(const dynamics::Trajectory &trajectory) {
    if (!trajectory.y() && !trajectory.x()) {
        CORA_FAIL(Error::wrong_value, "the trajectory has neither outputs y nor states x");
    }
}

/// Raises if the inputs of robustness are wrong.
void aux_check_inputs(const std::vector<double> &times, const Tensor &points) {
    check_tol(std::nullopt);
    if (!(times.size() == static_cast<std::size_t>(points.ndim() == 2 ? points.shape()[0] : 0))) {
        CORA_FAIL(Error::special_error, std::string("give one time per point"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Of one specification and of a list --------------------------------------------------------------

Tensor robustness(const Specification &spec, const Tensor &points) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs();
    }

    // 1. tolerance
    const double tol = resolve_tol(std::nullopt);
    // 2. the value of each point in the window
    const std::vector<double> v = aux_values(spec, points, {}, tol);
    // 3. the values as a tensor
    return Tensor::like(points, v, {static_cast<int64_t>(v.size())});
}

double robustness(const Specification &spec, const Tensor &points,
                  const std::vector<double> &times) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(times, points);
    }

    // 1. tolerance
    const double tol = resolve_tol(std::nullopt);
    // 2. the least value starts at infinity
    double val = std::numeric_limits<double>::infinity();
    // 3. the least value over the points in the window
    for (const double v : aux_values(spec, points, times, tol)) {
        val = aux_min(val, v);
    }
    // 4. the robustness of the trajectory
    return val;
}

Tensor robustness(const std::vector<Specification> &specs, const Tensor &points) {
    // check inputs
    InputChecks checks;

    // 1. tolerance
    const double tol = resolve_tol(std::nullopt);
    // 2. the least value over the specifications, point by point
    const std::vector<double> val = aux_least_values(specs, points, tol);
    // 3. the values as a tensor
    return Tensor::like(points, val, {static_cast<int64_t>(val.size())});
}

double robustness(const std::vector<Specification> &specs, const Tensor &points,
                  const std::vector<double> &times) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs();
    }

    // 1. tolerance
    const double tol = resolve_tol(std::nullopt);
    // 2. the least value starts at infinity
    double val = std::numeric_limits<double>::infinity();
    // 3. the least value over the specifications and the points in their windows
    for (const Specification &spec : specs) {
        for (const double v : aux_values(spec, points, times, tol)) {
            val = aux_min(val, v);
        }
    }
    // 4. the robustness of the trajectory
    return val;
}

double robustness(const std::vector<Specification> &specs, const dynamics::Trajectory &trajectory) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(trajectory);
    }

    // 1. the least value starts at infinity
    double val = std::numeric_limits<double>::infinity();
    // 2. the least value over the runs of the outputs, or of the states without outputs
    for (const Run &run :
         priv_runs(trajectory.y() ? *trajectory.y() : *trajectory.x(), trajectory.t())) {
        val = aux_min(val, robustness(specs, run.points, run.times));
    }
    // 3. the robustness of the trajectories
    return val;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
