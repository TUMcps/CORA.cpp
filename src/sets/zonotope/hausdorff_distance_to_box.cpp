// hausdorff_distance_to_box - a bound on the Hausdorff distance between a zonotope and its box
//
// "exact" is the largest gap between the support functions of the box and of Z over about 10000
// directions of a sphere grid, the other values are bounds [1, 2, 3].
//
// Syntax:
//           dH = Z.hausdorff_distance_to_box();
//           dH = Z.hausdorff_distance_to_box(method);
//
// Inputs:
//           Z - a zonotope of dimension n
//           method - how the distance is bounded (optional):
//             "exact"     the support-function gap (the default for dimension <= 3)
//             "naive"     the 2-norm of the radius of the box (the default above)
//             "wgreedy"   a bound from the generators
//             "wopt"      a bound from the generators
//             "ell"       Error::not_supported
//
// Outputs:
//           dH - the distance (...); the 2-norm for "naive", "wgreedy" and "wopt"
//
// See also: interval, box
//
// References:
//    [1] X. Yang, J. K. Scott. "A comparison of zonotope order reduction techniques", Automatica
//        95, 2018, pp. 378-384.
//    [2] M. Wetzlinger, A. Kulmburg, M. Althoff. "Adaptive parameter tuning for reachability
//        analysis of nonlinear systems", HSCC 2021.
//    [3] V. Gassmann, M. Althoff. "Scalable zonotope-ellipsoid conversions using the Euclidean
//        zonotope norm", ACC 2020.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonotope/dH2box.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kDirections = 10000;
constexpr double kPi = 3.14159265358979323846;


// Directions --------------------------------------------------------------------------------------

/// The equidistant directions on the sphere as columns (n, sections^(n-1)):
/// the first axis rotated in the planes (i, i+1) by multiples of pi / (sections + 1).
std::vector<double> aux_directions(int64_t n, int64_t sections) {
    std::vector<std::vector<double>> dirs{std::vector<double>(n, 0.0)};
    dirs[0][0] = 1.0;
    const double increment = kPi / double(sections + 1);
    for (int64_t axis = 0; axis + 1 < n; ++axis) {
        std::vector<std::vector<double>> rotated;
        for (int64_t k = 1; k <= sections; ++k) {
            const double c = std::cos(double(k) * increment), s = std::sin(double(k) * increment);
            for (const std::vector<double> &d : dirs) {
                std::vector<double> r = d;
                r[axis] = c * d[axis] - s * d[axis + 1];
                r[axis + 1] = s * d[axis] + c * d[axis + 1];
                rotated.push_back(r);
            }
        }
        dirs = rotated;
    }
    std::vector<double> flat;
    for (const std::vector<double> &d : dirs) {
        flat.insert(flat.end(), d.begin(), d.end());
    }
    // the directions, rotated if asked, are concatenated into one list of numbers
    return flat;
}

/// The largest | |l' Gbox|_1 - |l' G|_1 | over the grid of directions l.
Tensor aux_exact(const Tensor &G) {
    const int64_t n = G.shape()[G.ndim() - 2];
    if (n == 1) {
        return G.abs_sum().zeros_like();
    }
    // nthroot(10000, n - 1), cut to an integer; at least one section
    const double root = std::pow(double(kDirections), 1.0 / double(n - 1)) + numerics::kRootFloor;
    const int64_t sections = std::max<int64_t>(int64_t(std::floor(root)), 1);
    const std::vector<double> flat = aux_directions(n, sections);
    const int64_t count = int64_t(flat.size()) / n;
    const Tensor L = Tensor::like(G, flat, {count, n});
    const Tensor box_norm = L.abs().matmul(G.abs_sum()); // |l' diag(r)|_1 for r the row sums of |G|
    const Tensor norm = L.matmul(G).abs_sum();           // |l' G|_1
    return (box_norm - norm).abs().max(-2, true);
}


// Bounds from the generators ----------------------------------------------------------------------

/// 2 |sum_k |g_k| without the largest entry of each generator|_2.
Tensor aux_wgreedy(const Tensor &G) {
    const int64_t n = G.shape()[G.ndim() - 2];
    const Tensor magnitude = G.abs();
    const Tensor largest = magnitude.detach().argmax(-2, true);
    const Tensor rows = G.arange_like(n).reshape({n, 1});
    const Tensor truncated = Tensor::where(rows.equal(largest), magnitude.zeros_like(), magnitude);
    return truncated.sum(-1, true).vector_norm(Tensor::Norm::two, -2, true) * 2.0;
}

/// 2 sqrt(sum_i (sum_k |G_ik| (1 - G_ik^2 / |g_k|^2))^2).
Tensor aux_wopt(const Tensor &G) {
    const Tensor lsquared = G.square().sum(-2, true);
    const Tensor zero = lsquared.detach().equal(lsquared.zeros_like());
    const Tensor safe = Tensor::where(zero, lsquared.ones_like(), lsquared);
    const Tensor terms = G.abs().multiply(G.square().divide(safe).negative() + 1.0);
    const Tensor summand = Tensor::where(zero, terms.zeros_like(), terms).sum(-1, true);
    return summand.square().sum(-2, true).sqrt() * 2.0;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::hausdorff_distance_to_box are wrong.
void aux_check_inputs(const std::optional<std::string> &chosen, int64_t n) {
    const std::string method = chosen.value_or(n <= 3 ? "exact" : "naive");
    if (!(method == "exact" || method == "naive" || method == "ell" || method == "wgreedy" ||
          method == "wopt")) {
        CORA_FAIL(Error::wrong_value, "the method must be 'exact', 'naive', "
                                      "'ell', 'wgreedy' or 'wopt', got '" +
                                          method + "'");
    }
    if (!(method != "ell")) {
        CORA_FAIL(Error::not_supported, std::string("method 'ell' (a row reduced echelon form "
                                                    "for the parallelepipeds) is not supported"));
    }
}

/// The bound of the method wgreedy or wopt.
Tensor aux_from_lengths(const Tensor &G, const std::string &method) {
    return method == "wgreedy" ? aux_wgreedy(G) : aux_wopt(G);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::hausdorff_distance_to_box(const std::optional<std::string> &chosen) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(chosen, dim());
    }

    // 1. a matrix zonotope by the entries of its matrices
    if (elem_rank_ == 2) {
        return stacked().hausdorff_distance_to_box(chosen);
    }

    // 2. method: given, or the exact one in low dimension
    const std::string method = chosen.value_or(dim() <= 3 ? "exact" : "naive");
    // 3. exact: on the generators as columns, (..., 1, 1) as (...)
    if (method == "exact") {
        return aux_exact(G_.matrix_transpose()).squeeze(-1).squeeze(-1);
    }
    // 4. naive: the box's ball radius
    if (method == "naive") {
        return interval().half_width().vector_norm(Tensor::Norm::two, -1);
    }
    // 5. wgreedy and wopt: on the generators as columns
    if (method == "wgreedy" || method == "wopt") {
        return aux_from_lengths(G_.matrix_transpose(), method).squeeze(-1).squeeze(-1);
    }
    // 6. no other method is known (reached with the checks off)
    CORA_FAIL(Error::wrong_value,
              "the method '" + method + "' is not one of exact, naive, wgreedy, wopt");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
