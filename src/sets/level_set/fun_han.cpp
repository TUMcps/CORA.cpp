// fun_han - the values of the constraints at points or over an interval
//
//           y_i = f_i(x),  i = 1..m
//
// For points the values are exact evaluations of the expressions; for an interval they are the
// interval evaluation of each f_i over it, so each value is an enclosure of the range. Over a
// finite box, a function of the operations of priv_dyn_expr's trees is evaluated on its tree,
// unbounded where an operation is not certainly defined on the box; other functions and unbounded
// boxes by Expr::enclose, without a proof. Raises Error::dimension_mismatch if the points are not
// (..., n) or the interval is not a single interval of dimension n.
//
// Syntax:
//           y = L.fun_han(x);
//           J = L.fun_han(I);
//
// Inputs:
//           L - a level set of dimension n with m constraints
//           x - points (..., n)
//           I - a single interval of dimension n
//
// Outputs:
//           y - the values of the m constraints at each point (..., m)
//           J - an interval of dimension m that holds the values of the constraints over I
//
// See also: contains, is_intersecting

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of LevelSet, split from level_set.cpp
// CORA.cpp: coracpp/levelSet/functions
// CORALean: HybridDynamics/Operations/LevelSetFunHanFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "global/expr/private/priv_dyn_expr.h"
#include "global/format.h"
#include "global/nearest_interval.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/level_set/private/priv_bounds.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>


using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LevelSet::fun_han are wrong.
void aux_check_inputs(const LevelSet &self, const Tensor &x) {
    if (!(is_vector(x, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the points must be (..., " + std::to_string(self.dim()) +
                      "), one per row, got the shape " + shape_text(x.shape()));
    }
}

/// Raises if the inputs of LevelSet::fun_han are wrong.
void aux_check_inputs(const LevelSet &self, const Interval &I) {
    // the bounds of the interval as the ranges of the states
    if (!(I.elem_rank() == 1 && I.inf().shape() == std::vector<int64_t>({self.dim()}))) {
        CORA_FAIL(Error::dimension_mismatch, "the interval must be a single interval of " +
                                                 std::to_string(self.dim()) + " states");
    }
}


// The ranges ------------------------------------------------------------------------------------

/// The range of the tree over the box: unbounded where an operation is not certainly defined.
Iv aux_certified_range(const DynExpr &tree, const std::vector<Iv> &box, bool differentiated) {
    if (differentiated) {
        CORA_FAIL(Error::not_supported, "the certified range of a level set computes on host "
                                        "numbers and is not differentiable");
    }
    DynRanges checked, ranges;
    if (!priv_dyn_regular(tree, box, checked)) {
        constexpr double inf = std::numeric_limits<double>::infinity();
        return {-inf, inf};
    }
    return priv_dyn_range(tree, box, ranges);
}

/// The range of a function with an operation that the trees lack, or over an unbounded box.
Iv aux_other_range(const Expr &f, const Interval &I) {
    const Tensor inf = I.inf().expand_dims(-1), sup = I.sup().expand_dims(-1);
    std::vector<Range> state;
    state.reserve(std::size_t(I.dim()));
    for (int64_t j = 0; j < I.dim(); ++j) {
        state.emplace_back(inf.slice(0, j, j + 1), sup.slice(0, j, j + 1));
    }
    const Range r = Expr::enclose({f}, state).front();
    return {r.lo.item(), r.hi.item()};
}

/// The tree of every function that has one, built once for all boxes.
std::vector<std::optional<DynExpr>> aux_trees(const std::vector<Expr> &eq) {
    std::vector<std::optional<DynExpr>> trees;
    trees.reserve(eq.size());
    for (const Expr &f : eq) {
        trees.push_back(priv_dyn_expr(f));
    }
    return trees;
}

/// The lower and upper bounds of the functions over the box [lower, upper], appended to lo and hi;
/// the certified evaluation takes finite boxes. `like` gives the box as an interval where a
/// function has no tree.
void aux_bounds(const std::vector<Expr> &eq, const std::vector<std::optional<DynExpr>> &trees,
                const std::vector<double> &lower, const std::vector<double> &upper,
                const std::function<Interval()> &like, bool differentiated, std::vector<double> &lo,
                std::vector<double> &hi) {
    std::vector<Iv> box;
    box.reserve(lower.size());
    bool finite = true;
    for (std::size_t j = 0; j < lower.size(); ++j) {
        box.push_back({lower[j], upper[j]});
        finite = finite && std::isfinite(lower[j]) && std::isfinite(upper[j]);
    }
    for (std::size_t i = 0; i < eq.size(); ++i) {
        const Iv r = finite && trees[i] ? aux_certified_range(*trees[i], box, differentiated)
                                        : aux_other_range(eq[i], like());
        lo.push_back(r.lo);
        hi.push_back(r.hi);
    }
}

/// The range of f at every point (..., n), each as the box with equal ends; `p` holds the points on
/// the host. All points at once on the tree of f, else one box per point.
std::vector<Iv> aux_at_points(const Expr &f, const std::optional<DynExpr> &tree,
                              const Tensor &points, const std::vector<double> &p, int64_t n) {
    bool finite = true;
    for (const double v : p) {
        finite = finite && std::isfinite(v);
    }
    const std::size_t dim = std::size_t(n);
    if (finite && tree && !points.requires_grad()) {
        return priv_dyn_point_ranges(*tree, p, dim);
    }
    std::vector<Iv> ranges(p.size() / dim);
    for (std::size_t j = 0; j < ranges.size(); ++j) {
        const std::vector<double> x(p.begin() + std::ptrdiff_t(j * dim),
                                    p.begin() + std::ptrdiff_t((j + 1) * dim));
        const Tensor at = Tensor::like(points, x, {n});
        std::vector<double> lo, hi;
        aux_bounds(
            {f}, {tree}, x, x, [&] { return Interval(at, at); }, points.requires_grad(), lo, hi);
        ranges[j] = {lo.front(), hi.front()};
    }
    return ranges;
}

/// The bounds of every function at every point, count * eq.size() values each, the functions of a
/// point together.
void aux_points_bounds(const std::vector<Expr> &eq, const Tensor &points,
                       const std::vector<double> &p, int64_t n, std::vector<double> &lo,
                       std::vector<double> &hi) {
    const std::vector<std::optional<DynExpr>> trees = aux_trees(eq);
    const std::size_t count = p.size() / std::size_t(n), m = eq.size();
    lo.resize(count * m);
    hi.resize(count * m);
    for (std::size_t i = 0; i < m; ++i) {
        const std::vector<Iv> ranges = aux_at_points(eq[i], trees[i], points, p, n);
        for (std::size_t j = 0; j < count; ++j) {
            lo[j * m + i] = ranges[j].lo;
            hi[j * m + i] = ranges[j].hi;
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor LevelSet::fun_han(const Tensor &x) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x);
    }

    // 1. one tensor per state, all of one shape, then one entry per constraint
    std::vector<Tensor> state;
    // 2. room for the states
    state.reserve(std::size_t(dim()));
    // 3. one per state
    for (int64_t j = 0; j < dim(); ++j) {
        state.push_back(x.slice(-1, j, j + 1));
    }
    // 4. the values
    return Tensor::concat(Expr::eval_tensor(eq_, state), -1);
}

std::pair<std::vector<double>, std::vector<double>> priv_level_bounds(const std::vector<Expr> &eq,
                                                                      const Interval &I) {
    // 1. room for a bound per function
    std::vector<double> lo, hi;
    // 2. per function, on its tree where it has one and the box is finite
    aux_bounds(
        eq, aux_trees(eq), I.inf().data(), I.sup().data(), [&] { return I; },
        I.inf().requires_grad() || I.sup().requires_grad(), lo, hi);
    // 3. the bounds
    return {std::move(lo), std::move(hi)};
}

std::pair<std::vector<double>, std::vector<double>>
priv_point_level_bounds(const std::vector<Expr> &eq, const Tensor &points, int64_t n) {
    // 1. the points on the host
    const std::vector<double> p = points.data();
    // 2. per function, all points
    std::vector<double> lo, hi;
    aux_points_bounds(eq, points, p, n, lo, hi);
    // 3. none of them is NaN
    priv_check_points(Tensor::like(points, lo, {int64_t(lo.size())}));
    priv_check_points(Tensor::like(points, hi, {int64_t(hi.size())}));
    return {std::move(lo), std::move(hi)};
}


std::pair<std::vector<double>, std::vector<double>>
priv_finite_level_bounds(const std::vector<Expr> &eq, const Interval &I) {
    // 1. the bounds
    auto [lo, hi] = priv_level_bounds(eq, I);
    // 2. none of them is NaN
    priv_check_points(Tensor::like(I.inf(), lo, {int64_t(lo.size())}));
    priv_check_points(Tensor::like(I.inf(), hi, {int64_t(hi.size())}));
    // 3. as computed
    return {std::move(lo), std::move(hi)};
}


Interval LevelSet::fun_han(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I);
    }

    // 1. a bound per constraint: its tree over the box, or the interval evaluation without one
    auto [lo, hi] = priv_level_bounds(eq_, I);
    // 2. at nearest the two ends of a point's range can cross by an ulp: ordered
    for (std::size_t i = 0; i < lo.size(); ++i) {
        if (hi[i] < lo[i]) {
            std::swap(lo[i], hi[i]);
        }
    }
    // 3. the interval
    const Shape shape{int64_t(eq_.size())};
    return {Tensor::like(I.inf(), lo, shape), Tensor::like(I.sup(), hi, shape)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
