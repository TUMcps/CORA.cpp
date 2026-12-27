// zonotope - a zonotope that contains an ellipsoid or lies in it
//
// Method "outer:box" is the parallelotope q + sqrt(Q) [-1, 1]^n that contains the ellipsoid, taken
// on the range of Q for a degenerate one. Method "inner:box" is the same scaled by 1 / sqrt(rank),
// which lies in it. The norm methods [1] take m directions p_j spread evenly over the half sphere
// of the range (the first m of the 2 m centers of an equal-area partition; the axes for m = rank),
// and scale the zonotope <0, p_1 ... p_m> until the unit ball just fits into it ("outer:norm", by
// Zonotope::minnorm) or it just fits into the ball ("inner:norm" by its norm, "inner:norm_bnd" by
// an upper bound of it, sqrt(m) times the largest singular value of the directions, where CORA
// solves a semidefinite program); sqrt(Q) maps both. More generators give a closer zonotope. The
// empty ellipsoid is Error::empty_set, there is no empty zonotope. Not a batch.
//
// Syntax:
//           Z = E.zonotope();
//           Z = E.zonotope(method);
//           Z = E.zonotope(method, number_of_generators);
//
// Inputs:
//           E - ellipsoid of dimension n, not a batch
//           method - how the zonotope is found (optional):
//             "outer:box" (default)   the parallelotope that contains E
//             "inner:box"             the parallelotope inside E
//             "outer:norm"            m directions scaled to contain E
//             "inner:norm"            m directions scaled to lie in E, at most 24
//             "inner:norm_bnd"        the same by an upper bound of the norm, for any number
//             "outer:norm_bnd"        Error::not_supported, as in CORA
//           number_of_generators - the number m of directions, at least the rank of Q, for the norm
//             methods; optional, default the rank
//
// Outputs:
//           Z - the zonotope
//
// See also: interval, Capsule::zonotope, Zonotope::minnorm, Zonotope::norm
//
// References:
//    [1] V. Gassmann, M. Althoff. "Scalable zonotope-ellipsoid conversions using the Euclidean
//        zonotope norm", ACC 2020.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/zonotope.m
// CORA: contSet/@ellipsoid/private/priv_encParallelotope.m
// CORA: contSet/@ellipsoid/private/priv_inscParallelotope.m
// CORA: contSet/@ellipsoid/private/priv_encZonotope.m
// CORA: contSet/@ellipsoid/private/priv_inscZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "global/eq_point_set.h"
#include "sets/ellipsoid/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::zonotope are wrong.
void aux_check_inputs(const Ellipsoid &self, const std::string &method,
                      const std::optional<int64_t> &number_of_generators, const Tensor &Q) {
    if (!(method == "outer:box" || method == "outer:norm" || method == "outer:norm_bnd" ||
          method == "inner:box" || method == "inner:norm" || method == "inner:norm_bnd")) {
        CORA_FAIL(Error::wrong_value, "unknown method '" + method + "'");
    }
    if (!(!number_of_generators || *number_of_generators >= 1)) {
        CORA_FAIL(Error::wrong_value, std::string("the number of generators must be positive"));
    }
    if (!(!priv_is_empty(self))) {
        CORA_FAIL(Error::empty_set,
                  std::string("the ellipsoid is empty and CORA.cpp has no empty zonotope"));
    }
    if (method == "outer:norm_bnd") {
        CORA_FAIL(Error::not_supported,
                  "the method 'outer:norm_bnd' is not supported; use 'outer:norm' or 'outer:box'");
    }
    if (!(Q.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single ellipsoid, not a batch"));
    }
}


// The norm methods --------------------------------------------------------------------------------

/// m directions (m, rank) spread over the half sphere: the axes for m = rank.
Tensor aux_directions(const Tensor &like, int64_t rank, int64_t m) {
    if (m < rank) {
        CORA_FAIL(Error::wrong_value, "the number of generators must be at least the rank " +
                                          std::to_string(rank) + " of the ellipsoid, got " +
                                          std::to_string(m));
    }
    if (m == rank) {
        return like.eye_like(rank);
    }
    if (rank == 1) {
        return like.full_like({m, 1}, 1.0);
    }
    // opposite points give the same generator: the first half of twice as many
    const std::vector<std::vector<double>> points = eq_point_set(int(rank - 1), int(2 * m));
    std::vector<double> flat;
    for (std::size_t j = 0; j < std::size_t(m); ++j) {
        flat.insert(flat.end(), points[j].begin(), points[j].end());
    }
    return Tensor::like(like, flat, {m, rank});
}

/// The directions P (m, rank) scaled so that their zonotope contains the unit ball of R^rank, or
/// lies in it.
Tensor aux_scaled(const Tensor &P, const std::string &method) {
    const Zonotope Z(P.zeros_like({P.size(1)}), P);
    if (method == "outer:norm") {
        return P.divide(Z.minnorm().first);
    }
    if (method == "inner:norm") {
        return P.divide(Z.norm(Tensor::Norm::two, "exact"));
    }
    // |P' b| <= s |b| <= s sqrt(m) for the largest singular value s of P and |b_j| <= 1
    return P / (P.svd()[1].max().item() * std::sqrt(static_cast<double>(P.size(0))));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Ellipsoid::zonotope(const std::string &method,
                             std::optional<int64_t> number_of_generators) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, method, number_of_generators, Q_);
    }

    // 1. the range factor
    const Tensor G = priv_range_factor(*this);
    // 2. rank and dimension
    const int64_t rank = G.shape().back(), n = dim();
    // 3. no extent
    if (rank == 0) {
        return Zonotope(q_, G.matrix_transpose());
    }
    // 4. the generators: the range factor, the symmetric root if full rank
    const Tensor generators = rank == n ? G.matmul(Q_.svd()[0].matrix_transpose()) : G;
    // 5. directions scaled by the norm of their zonotope
    if (method != "outer:box" && method != "inner:box") {
        const Tensor P = aux_directions(Q_, rank, number_of_generators.value_or(rank));
        return Zonotope(q_, aux_scaled(P, method).matmul(generators.matrix_transpose()));
    }
    // 6. or the box, scaled to lie inside
    const Tensor box =
        method == "inner:box" ? generators / std::sqrt(static_cast<double>(rank)) : generators;
    return Zonotope(q_, box.matrix_transpose());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
