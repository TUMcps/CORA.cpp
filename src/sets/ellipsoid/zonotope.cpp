// zonotope - a zonotope that contains an ellipsoid or lies in it
//
// Method "outer:box" is the parallelotope q + sqrt(Q) [-1, 1]^n that contains the ellipsoid, taken
// on the range of Q for a degenerate one. Method "inner:box" is the same scaled by 1 / sqrt(rank),
// which lies in it. The norm methods scale a zonotope of directions spread over the sphere until it
// touches the ellipsoid [1] (priv_norm_zonotope); for as many generators as the rank they are the
// box methods. The empty ellipsoid is Error::empty_set, there is no empty zonotope. Not a batch.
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
//             "outer:norm"            around E, by the distance to the boundary
//             "outer:norm_bnd"        Error::not_supported, no lower bound of that distance is
//             known "inner:norm"            inside E, by the exact norm, at most 24 generators
//             "inner:norm_bnd"        inside E, by the bound "ub_convex" of the norm
//           number_of_generators - positive integer, for the norm methods, at least the rank for
//             "outer:norm"; optional, default: n
//
// Outputs:
//           Z - the zonotope
//
// See also: interval, Capsule::zonotope
//
// References:
//    [1] V. Gassmann, M. Althoff. "Scalable zonotope-ellipsoid conversions using the Euclidean
//        zonotope norm", ACC 2020.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       06-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/zonotope.m
// CORA: contSet/@ellipsoid/private/priv_encParallelotope.m
// CORA: contSet/@ellipsoid/private/priv_encZonotope.m
// CORA: contSet/@ellipsoid/private/priv_inscParallelotope.m
// CORA: contSet/@ellipsoid/private/priv_inscZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/ellipsoid/methods.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/ellipsoid/private/priv.h"
#include "sets/ellipsoid/private/priv_meet_held.h"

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
    if (!(methods::ellipsoid_zonotope().has(method) || method == "outer:norm_bnd")) {
        CORA_FAIL(Error::wrong_value, "unknown method '" + method + "'");
    }
    if (!(!number_of_generators || *number_of_generators >= 1)) {
        CORA_FAIL(Error::wrong_value, std::string("the number of generators must be positive"));
    }
    if (!(!priv_is_empty(self))) {
        CORA_FAIL(Error::empty_set,
                  std::string("the ellipsoid is empty and CORA.cpp has no empty zonotope"));
    }
    if (!(Q.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single ellipsoid, not a batch"));
    }
}


// Steps -------------------------------------------------------------------------------------------

/// The box around E; while the programs are checked, one around an ellipsoid with an interior is
/// grown until it is proved to hold it.
Zonotope aux_proved_box(const Ellipsoid &E, const Tensor &generators) {
    const Zonotope Z(E.q(), generators);
    if (!linprog_checked() || Z.nr_generators() != E.dim()) {
        return Z;
    }
    for (const double growth : {0.0, 0x1p-46, 0x1p-40, 0x1p-30, 0x1p-20}) {
        const Zonotope R = growth > 0 ? Zonotope(E.q(), generators * (1.0 + growth)) : Z;
        if (priv_box_proved(R, E)) {
            return R;
        }
    }
    CORA_FAIL(Error::solver_issue, "the zonotope is not proved to hold the ellipsoid");
}

/// The symmetric root of Q, for a flat ellipsoid the range factor (n, r); one generator per column.
Tensor aux_root(const Ellipsoid &E) {
    const Tensor G = priv_range_factor(E);
    return G.shape()[1] == E.dim() ? G.matmul(E.Q().svd()[0].matrix_transpose()) : G;
}

/// The scale of a norm method, none for a box method; "outer:norm_bnd" is refused.
std::optional<NormScale> aux_scale(const std::string &method) {
    if (method == "outer:norm_bnd") {
        CORA_FAIL(Error::not_supported,
                  std::string("the method 'outer:norm_bnd' needs a lower bound "
                              "of the zonotope norm; use 'outer:norm'"));
    }
    if (method == "outer:norm") {
        return NormScale::distance;
    }
    if (method == "inner:norm") {
        return NormScale::norm;
    }
    return method == "inner:norm_bnd" ? std::optional(NormScale::norm_bound) : std::nullopt;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope priv_zonotope_by(const Ellipsoid &E, const std::string &method,
                          std::optional<int64_t> number_of_generators) {
    // check inputs
    InputChecks checks;

    // 1. a root of the shape matrix, one generator per column
    const Tensor R = aux_root(E);
    const int64_t rank = R.shape().back();
    // 2. how a norm method scales
    const std::optional<NormScale> scale = aux_scale(method);
    const int64_t m = number_of_generators.value_or(E.dim());
    // 3. more or fewer generators than a box
    if (rank > 0 && scale && m != rank) {
        return Zonotope(E.q(), priv_norm_zonotope(R, m, *scale));
    }
    // 4. the box inside
    if (method.rfind("inner", 0) == 0 && rank > 0) {
        return Zonotope(E.q(), R.matrix_transpose() * (1.0 / std::sqrt(static_cast<double>(rank))));
    }
    // 5. the box around it
    return aux_proved_box(E, R.matrix_transpose());
}


Zonotope Ellipsoid::zonotope(const std::string &method,
                             std::optional<int64_t> number_of_generators) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, method, number_of_generators, Q_);
        priv_check_range({q_, Q_.abs().sqrt()});
    }

    // 1. by the method of that name, of the library or an own one; a refused name raises there
    const methods::Zonotopes &table = methods::ellipsoid_zonotope();
    return table.has(method) ? table.call(method, *this, number_of_generators)
                             : priv_zonotope_by(*this, method, number_of_generators);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
