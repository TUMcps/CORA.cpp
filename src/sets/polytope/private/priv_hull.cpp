// priv_hull - whether a point is in the hull of points, and the extreme points of a cloud
//
// One algorithm on every backend: the solver of the hull program says whether x is in the hull. In
// a coordinate in which all points are near x (closer than 2^-10 of its size) the program is
// shifted to x, which does not round there, and a row whose largest coefficient is outside [2^-10,
// 2^10] is scaled by a power of two, without which a tiny or huge cloud has no answer. While the
// programs are checked (linprog_checked) the answer only proposes which points carry a weight
// (those above 0, then those above 1e-8), and the weights are solved exactly on them, on the points
// as given: true is then a proof, false refutes nothing. Unchecked, the answer is the solver's
// within its tolerance.
//
// Syntax:
//           bool in = priv_hull_weights(points, x, support);
//           bool in = priv_in_hull(points, x);
//           auto kept = priv_extreme_points(points);
//
// Inputs:
//           points - rows of n finite numbers
//           x - n finite numbers
//           support - the positions of the points that may have a weight
//
// Outputs:
//           in - whether x is a convex combination of the points of the support, or of the points
//           kept - the indices of the extreme points; of equal points the first is kept
//
// See also: Polytope::contains, priv_solver_programs

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA takes its solver's answer
// CORALean: Global/LinProg/Certify/Operations/HullWeights.lean, InHullCertified.lean and
// CORALean: ExtremePointsCertified.lean, bit for bit at nearest where no row is scaled
// CORA.cpp: coracpp/polytope/hull

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/exact_rational.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The program -------------------------------------------------------------------------------------

/// Rows of the size one up to this factor go to the solver as they are; others are scaled by powers
/// of two for its absolute tolerances.
constexpr double kKeepRows = 0x1p10;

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


// Weights and extreme points ----------------------------------------------------------------------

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

/// The sum of the weights of the points at the positions `support`, one row per coordinate, then
/// the row of ones, and its right-hand side, in exact arithmetic.
std::pair<std::vector<std::vector<ExactRational>>, std::vector<ExactRational>>
aux_weight_rows(const Rows &points, const Row &x, const std::vector<std::size_t> &support) {
    std::vector<std::vector<ExactRational>> M(x.size() + 1);
    std::vector<ExactRational> t;
    for (std::size_t i = 0; i < x.size(); ++i) {
        for (const std::size_t k : support) {
            M[i].push_back(ExactRational::from_double(points[k][i]));
        }
        t.push_back(ExactRational::from_double(x[i]));
    }
    M[x.size()].assign(support.size(), ExactRational::from_double(1.0));
    t.push_back(ExactRational::from_double(1.0));
    return {std::move(M), std::move(t)};
}

/// Whether exact weights on the points above the solver's noise in `lambda` prove x in the hull:
/// first without noise, then with 1e-8 rounded up.
bool aux_proved(const Rows &points, const Row &x, const std::vector<double> &lambda) {
    for (const double noise : {0.0, numerics::kSimplexFeasible}) {
        std::vector<std::size_t> support;
        for (std::size_t k = 0; k < lambda.size(); ++k) {
            if (lambda[k] > noise) {
                support.push_back(k);
            }
        }
        if (priv_hull_weights(points, x, support)) {
            return true;
        }
    }
    return false;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_hull_weights(const Rows &points, const Row &x, const std::vector<std::size_t> &support) {
    // 1. the positions are points
    if (std::any_of(support.begin(), support.end(),
                    [&](std::size_t k) { return k >= points.size(); })) {
        return false;
    }
    // 2. one row per coordinate, then the sum of the weights
    const auto [M, t] = aux_weight_rows(points, x, support);
    // 3. the weights solved exactly
    const std::optional<std::vector<ExactRational>> w = exact_solve(M, t, support.size());
    // 4. a convex combination if none is negative
    return w &&
           std::all_of(w->begin(), w->end(), [](const ExactRational &q) { return q.sign() >= 0; });
}

bool priv_in_hull(const Rows &points, const Row &x) {
    // 1. no point has no hull
    if (points.empty()) {
        return false;
    }
    // 2. the program: weights lambda >= 0 that sum to 1 and combine the points to x, solved
    const LinProgResult r =
        linprog(linprog_scale_rows(aux_hull_program(points, x), kKeepRows), false);
    // 3. without weights the point is not in the hull
    if (r.status != LinProgResult::Status::optimal) {
        return false;
    }
    // 4. checked, only weights that hold exactly: no point outside is inside, no hull shrinks
    return !linprog_checked() || aux_proved(points, x, r.x);
}

Tensor priv_flatten_pairs(const Tensor &pairs) {
    // 1. the axes of the two vertex counts become one
    std::vector<int64_t> shape = pairs.shape();
    const std::size_t at = shape.size() - 4;
    // 2. their product, the second axis gone
    shape[at] *= shape[at + 1];
    shape.erase(shape.begin() + static_cast<std::ptrdiff_t>(at) + 1);
    // 3. the list of pairs
    return pairs.reshape(shape);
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
