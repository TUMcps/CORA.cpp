// zonotope - a zonotope that contains an ellipsoid or lies in it
//
// Method "outer:box" is the parallelotope q + sqrt(Q) [-1, 1]^n that contains the ellipsoid, taken
// on the range of Q for a degenerate one. Method "inner:box" is the same scaled by 1 / sqrt(rank),
// which lies in it. The norm methods need the equal-area partition of the sphere and the zonotope
// norm: Error::not_supported. The empty ellipsoid is Error::empty_set, there is no empty zonotope.
// Not a batch.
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
//             "outer:norm", "outer:norm_bnd", "inner:norm", "inner:norm_bnd"
//                                     Error::not_supported
//           number_of_generators - positive integer, for the norm methods; optional, default none
//
// Outputs:
//           Z - the zonotope
//
// See also: interval, Capsule::zonotope
//
// References:
//    [1] V. Gassmann, M. Althoff. "Scalable zonotope-ellipsoid conversions using the Euclidean
//        zonotope norm", ACC 2020.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::zonotope are wrong.
void aux_check_inputs(const Ellipsoid &self, const std::string &method,
                      const std::optional<int64_t> &number_of_generators, const Tensor &Q) {
    if (!(method == "outer:box" || method == "outer:norm" || method == "outer:norm_bnd" ||
          method == "inner:box" || method == "inner:norm" || method == "inner:norm_bnd")) {
        CORA_FAIL(Error::wrong_value, "zonotope: unknown method '" + method + "'");
    }
    if (!(!number_of_generators || *number_of_generators >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("zonotope: the number of generators must be positive"));
    }
    if (!(!priv_is_empty(self))) {
        CORA_FAIL(
            Error::empty_set,
            std::string("zonotope: the ellipsoid is empty and CORA.cpp has no empty zonotope"));
    }
    if (!(method == "outer:box" || method == "inner:box")) {
        CORA_FAIL(Error::not_supported, "zonotope: the method '" + method +
                                            "' needs the equal-area partition of the sphere");
    }
    if (!(Q.ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("zonotope: it supports a single ellipsoid, not a batch"));
    }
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
    // 4. the generators: the range factor
    Tensor generators = G;
    // 5. the symmetric root if full rank
    if (rank == n) {
        generators = G.matmul(Q_.svd()[0].matrix_transpose());
    }
    // 6. an interval inside
    if (method == "inner:box") {
        generators = generators / std::sqrt(static_cast<double>(rank));
    }
    // 7. the zonotope
    return Zonotope(q_, generators.matrix_transpose());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
