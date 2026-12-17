// mink_diff - the Minkowski difference of an ellipsoid and a vector or an ellipsoid
//
//                    E - S2 = {x | x + S2 in E}
//
// A vector shifts the center by -v. For an ellipsoid S2 two points give a point, a point minuend
// with a proper S2 the empty set, a point S2 a shift, a smaller minuend the empty set, and equal
// shape matrices a point. The general case runs over directions L (rows; the bad ones are dropped):
// the intersection of the outer ellipsoids of the directions (lmink_diff), or the inner ellipsoid
// of the first direction. Without L, the first 2 n directions of an equal-area partition of the
// sphere that are not bad are taken (CORA drops no bad direction there, docs/cora-differences.md).
// An empty S2 gives the whole space.
//
// Syntax:
//           Eres = E.mink_diff(v);
//           Eres = E.mink_diff(S2);
//           Eres = E.mink_diff(S2, method);
//           Eres = E.mink_diff(S2, method, L);
//
// Inputs:
//           E - ellipsoid of dimension n
//           v - vector (..., n)
//           S2 - ellipsoid of dimension n
//           method - which approximation is returned (optional):
//             "outer" (default)   the intersection of the outer ellipsoids of the directions
//             "inner"             the inner ellipsoid of the first direction
//           L - directions (k, n), one per row; optional, default 2 n of the equal-area partition
//
// Outputs:
//           Eres - the difference as an ellipsoid
//
// See also: plus, is_bigger
//
// References:
//    [1] A. A. Kurzhanskiy, P. Varaiya. "Ellipsoidal toolbox (ET)", CDC 2006, pp. 1498-1503.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   17-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/minkDiff.m
// CORA: contSet/@ellipsoid/private/priv_minkDiffEllipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/set.h"
#include "global/eq_point_set.h"
#include "global/format.h"
#include "sets/ellipsoid/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::mink_diff are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tensor &v) {
    if (!(v.defined() && is_vector(v, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "the vector must be (..., " +
                                                 std::to_string(self.dim()) + "), got the shape " +
                                                 (v.defined() ? shape_text(v.shape()) : "()"));
    }
}

/// Raises if the method or the directions of Ellipsoid::mink_diff are wrong.
void aux_check_directions(const Ellipsoid &self, const std::string &method, const Tensor &L) {
    if (!(method == "outer" || method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'outer' or 'inner', got '" + method + "'");
    }
    if (!(!L.defined() || (L.ndim() == 2 && L.shape()[1] == self.dim()))) {
        CORA_FAIL(Error::wrong_value,
                  "L must have " + std::to_string(self.dim()) + " columns, one row per direction");
    }
}


// Directions --------------------------------------------------------------------------------------

/// How many more points of the partition are tried when directions are bad.
constexpr int64_t kMoreDirections = 200;

/// The rows of the directions D that are not bad for the difference of S1 and S2.
std::vector<int64_t> aux_good_rows(const Ellipsoid &S1, const Ellipsoid &S2, const Tensor &D) {
    const std::vector<bool> bad = S1.is_bad_dir(S2, D);
    std::vector<int64_t> good;
    for (std::size_t i = 0; i < bad.size(); ++i) {
        if (!bad[i]) {
            good.push_back(int64_t(i));
        }
    }
    return good;
}

/// The difference of two ellipsoids by the directions L (rows), the bad ones dropped: the
/// intersection of the outer ellipsoids of the directions, or the inner ellipsoid of the first.
Ellipsoid aux_by_directions(const Ellipsoid &S1, const Ellipsoid &S2, const std::string &method,
                            const Tensor &L) {
    // 1. the directions that are not bad
    const std::vector<int64_t> good = aux_good_rows(S1, S2, L);
    if (good.empty()) {
        CORA_FAIL(Error::empty_set, std::string("every direction is bad: the difference is empty"));
    }
    // 2. the ellipsoid of every direction, intersected
    const std::vector<Ellipsoid> list = S1.lmink_diff(S2, L.take(good, 0), method);
    Ellipsoid out = list.front();
    for (std::size_t i = 1; method == "outer" && i < list.size() && !priv_is_empty(out); ++i) {
        out = out.intersect(list[i], "outer");
    }
    return out;
}

/// The points (total, n) of the equal-area partition of the sphere S^(n-1), one per row.
Tensor aux_partition(const Tensor &like, int64_t n, int64_t total) {
    std::vector<double> flat;
    for (const std::vector<double> &p : eq_point_set(int(n - 1), int(total))) {
        flat.insert(flat.end(), p.begin(), p.end());
    }
    return Tensor::like(like, flat, {total, n});
}

/// 2 n directions that are not bad: the points of the equal-area partition of the sphere, taking
/// more of them until 2 n are good (in one dimension -1 and 1, those that are good).
Tensor aux_default_directions(const Ellipsoid &S1, const Ellipsoid &S2) {
    const int64_t n = S1.dim(), count = 2 * n;
    // 1. one dimension: the two ends
    if (n == 1) {
        const Tensor D = Tensor::like(S1.Q(), {-1.0, 1.0}, {2, 1});
        return D.take(aux_good_rows(S1, S2, D), 0);
    }
    // 2. more points of the partition until 2 n of them are good
    for (int64_t total = count; total <= count + kMoreDirections; ++total) {
        const Tensor D = aux_partition(S1.Q(), n, total);
        const std::vector<int64_t> good = aux_good_rows(S1, S2, D);
        if (int64_t(good.size()) >= count) {
            return D.take(std::vector<int64_t>(good.begin(), good.begin() + count), 0);
        }
    }
    CORA_FAIL(Error::empty_set, std::string("no directions that are not bad were found"));
}


// Difference --------------------------------------------------------------------------------------

/// The difference of two ellipsoids of equal shape (the point of S1 at the center difference);
/// another shape by the directions L, the default ones if there are none.
Ellipsoid aux_difference(const Ellipsoid &S1, const Ellipsoid &S2, const std::string &method,
                         const Tensor &L) {
    const double tol = std::min(S1.tol(), S2.tol());
    if (within_tol(S1.Q(), S2.Q(), tol).min().item() != 0.0) {
        return {S1.q() - S2.q(), S1.Q().zeros_like(), S1.tol()};
    }
    return aux_by_directions(S1, S2, method,
                             L.defined() && L.shape()[0] > 0 ? L : aux_default_directions(S1, S2));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid Ellipsoid::mink_diff(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, v);
    }

    // 1. empty
    if (priv_is_empty(*this)) {
        return *this;
    }
    // 2. shifted
    return {q_ - v, Q_, tol_};
}

Ellipsoid Ellipsoid::mink_diff(const Ellipsoid &S2, const std::string &method,
                               const Tensor &L) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_pair(*this, S2);
        aux_check_directions(*this, method, L);
    }

    // 1. ranks
    const int64_t rank1 = static_cast<int64_t>(priv_rank(Q_, tol_).item()),
                  rank2 = static_cast<int64_t>(priv_rank(S2.Q_, S2.tol_).item());
    // 2. points: the difference of the centers, or nothing fits a proper S2 into a point
    if (rank1 == 0 && rank2 == 0) {
        return {q_ - S2.q_, Q_.zeros_like(), tol_};
    }
    // 3. a point minus
    if (rank1 == 0) {
        return Ellipsoid::empty(dim());
    }
    // 4. minus a point
    if (rank2 == 0) {
        return {q_ - S2.q_, Q_, tol_};
    }
    // 5. not bigger: empty
    if (!is_bigger(S2)) {
        return Ellipsoid::empty(dim());
    }
    // 6. equal shapes, or the directions
    return aux_difference(*this, S2, method, L);
}

Set Ellipsoid::mink_diff_impl(const ContSet &S2, const std::optional<std::string> &type) const {
    // 1. the method
    const std::string method = type.value_or("outer");
    // 2. only outer and inner
    if (method != "outer" && method != "inner") {
        CORA_FAIL(Error::wrong_value, "the type must be 'outer' or 'inner', got '" + method + "'");
    }
    // 3. only ellipsoids
    if (S2.class_id() != ClassId::ellipsoid) {
        CORA_FAIL(Error::noops,
                  "mink_diff is not implemented for Ellipsoid and " + S2.class_name());
    }
    // 4. the other ellipsoid
    const Ellipsoid &E2 = static_cast<const Ellipsoid &>(S2);
    // 5. subtracting the empty set leaves everything
    if (priv_is_empty(E2)) {
        return Fullspace(dim());
    }
    // 6. the difference
    return mink_diff(E2, method);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
