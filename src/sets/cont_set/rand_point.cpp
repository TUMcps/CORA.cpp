// rand_point - random points of a set
//
// The class draws the points with the generator: an interval uniformly per coordinate, a zonotope
// and a polynomial zonotope by random factors, a polytope and a constrained zonotope by random
// convex weights of their vertices, an ellipsoid as the image of a point of a ball, a polygon
// uniformly by area, the whole space from the standard normal distribution; the empty set gives no
// point. The class also decides what a batch does. Error::wrong_value for a negative num_samples.
//
// Extreme points are the maximizers of random directions or, where the class lists its vertices,
// the vertices first and then points of the boundary. The type "gaussian" is not supported.
//
// Syntax:
//           P = S.rand_point();
//           P = S.rand_point(num_samples);
//           P = S.rand_point(num_samples, rng);
//           P = S.rand_point(num_samples, type);
//           P = S.rand_point(num_samples, type, rng);
//           P = S.rand_point("all");
//
// Inputs:
//           S - a set of dimension n
//           num_samples - the number of points, nonnegative, optional (default 1), or a string:
//             "all"   every extreme point, of a class that has finitely many
//           type - the kind of the points, optional:
//             "standard" (default)   points of the whole set
//             "extreme"              points of the boundary; the default for "all"
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//
// Outputs:
//           P - the points as rows (..., N, n), N = num_samples
//
// See also: Zonotope::rand_point, Interval::rand_point

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       02-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@contSet/randPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The points of a fresh generator Rng(kSeed): the same at each call.
Tensor aux_fresh_points(const ContSet &S, int64_t num_samples) {
    Rng rng(kSeed);
    return S.rand_point(num_samples, rng);
}

/// The points of the type of a fresh generator Rng(kSeed): the same at each call.
Tensor aux_fresh_points(const ContSet &S, int64_t num_samples, const std::string &type) {
    Rng rng(kSeed);
    return S.rand_point(num_samples, type, rng);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::rand_point are wrong.
void aux_check_inputs(int64_t num_samples) {
    if (!(num_samples >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "the number of points must be nonnegative, got " + std::to_string(num_samples));
    }
}

/// Raises unless num_samples is "all" and the type "extreme".
void aux_check_all(const std::string &num_samples, const std::string &type) {
    if (num_samples != "all") {
        CORA_FAIL(Error::wrong_value,
                  "the number of points must be a number or 'all', got '" + num_samples + "'");
    }
    if (type != "extreme") {
        CORA_FAIL(Error::wrong_value,
                  "all points are the extreme ones: the type must be 'extreme', got '" + type +
                      "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ContSet::rand_point(int64_t num_samples, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(num_samples);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return rand_point_impl(num_samples, rng);
}

Tensor ContSet::rand_point(int64_t num_samples) const {
    // 1. the points of a fresh generator
    return aux_fresh_points(*this, num_samples);
}

Tensor ContSet::rand_point(int64_t num_samples, const std::string &type, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(num_samples);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return type == "standard" ? rand_point_impl(num_samples, rng)
                              : rand_point_type_impl(num_samples, type, rng);
}

Tensor ContSet::rand_point(int64_t num_samples, const std::string &type) const {
    // 1. the points of a fresh generator
    return aux_fresh_points(*this, num_samples, type);
}

Tensor ContSet::rand_point(const std::string &num_samples, const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_all(num_samples, type);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return rand_point_all_impl();
}

Tensor ContSet::rand_point_type_impl(int64_t, const std::string &type, Rng &) const {
    // 1. the class has the standard points only
    CORA_FAIL(Error::not_supported,
              "the random points of the type '" + type + "' are not supported for " + class_name());
}

Tensor ContSet::rand_point_all_impl() const {
    // 1. the class has no list of its extreme points
    CORA_FAIL(Error::not_supported,
              "the number of points 'all' is not supported for " + class_name());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
