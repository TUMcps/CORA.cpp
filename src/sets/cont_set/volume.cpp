// volume - the volume of a set
//
// The class computes the volume: a zonotope exactly or by the volume of an enclosure ("reduce",
// "alamo"), the others have one method. If the class cannot (or has none) and the set is empty,
// the volume is 0. Error::wrong_value for an unknown method or an order below 1,
// Error::noops for a class without a volume that is not empty.
//
// Syntax:
//           vol = S.volume();
//           vol = S.volume(method);
//           vol = S.volume(method, order);
//
// Inputs:
//           S - a set
//           method - how the volume is computed, as far as the class has the choice (optional):
//             "exact"    (default) the volume itself
//             "reduce"   the volume of a reduction of the set
//             "alamo"    an upper bound by the method of Alamo
//           order - the order of the reduction of "reduce", an integer >= 1; optional, default: 5
//
// Outputs:
//           vol - the volume (...)
//
// See also: Zonotope::volume, Interval::volume, Polytope::volume

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Niklas Kochdumper
// CORA: contSet/@contSet/volume.m
// CORA: contSet/@contSet/volume_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "sets/cont_set/private/priv_noops.h"

#include <exception>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::volume are wrong.
void aux_check_inputs(const std::string &method, int order) {
    if (!(method == "exact" || method == "reduce" || method == "alamo")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'exact', 'reduce' or 'alamo', got '" + method + "'");
    }
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the order must be a positive integer, got " + std::to_string(order));
    }
}

/// The volume 0 if the set is empty, else the failure of the volume raised again.
CORA_FROM_NUMBERS Tensor aux_volume_of_empty(const ContSet &S, const std::exception_ptr &failure) {
    bool empty = false;
    try {
        empty = S.representsa("emptySet", machine_eps());
    } catch (const Error &) {
        empty = false;
    }
    if (!empty) {
        std::rethrow_exception(failure);
    }
    return Tensor::from_data({0.0}, Shape{});
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ContSet::volume(const std::string &method, int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, order);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation; a failure of an empty set is the volume 0
    try {
        return volume_impl(method, order);
    } catch (const Error &) {
        return aux_volume_of_empty(*this, std::current_exception());
    }
}

CORA_FROM_NUMBERS Tensor ContSet::volume_number_impl(double v) {
    // 1. the volume as a tensor
    return Tensor::from_data({v}, Shape{});
}

Tensor ContSet::volume_impl(const std::string &, int) const {
    // 1. no volume
    priv_noops("volume", *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
