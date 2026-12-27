// reshape - the entries of an interval in another shape
//
// The entries of each bound in a vector or a matrix of the given shape, in row-major order. A batch
// keeps its batch axes.
//
// Syntax:
//           Interval J = I.reshape(shape);
//
// Inputs:
//           I - an interval
//           shape - the new element shape {n} or {rows, cols}, of as many entries
//
// Outputs:
//           J - the interval of that shape
//
// Guarantee: exact
//
// See also: take

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/reshape.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises unless the shape is that of a vector or matrix with as many entries.
void aux_check_inputs(const Interval &I, const Shape &shape) {
    if (!(shape.size() == 1 || shape.size() == 2)) {
        CORA_FAIL(Error::wrong_value, "the shape must be that of a vector or a matrix");
    }
    int64_t entries = 1, wanted = 1;
    for (const int64_t s : I.elem_shape()) {
        entries *= s;
    }
    for (const int64_t s : shape) {
        if (!(s >= 0)) {
            CORA_FAIL(Error::wrong_value, "the sizes must be nonnegative");
        }
        wanted *= s;
    }
    if (!(entries == wanted)) {
        CORA_FAIL(Error::dimension_mismatch, "an interval of " + std::to_string(entries) +
                                                 " entries cannot have " + std::to_string(wanted));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::reshape(const Shape &shape) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, shape);
    }

    // 1. the batch axes, then the new shape
    Shape full = batch_shape();
    // 2. the new element axes after them
    for (const int64_t s : shape) {
        // one element axis after the other
        full.push_back(s);
    }
    // 3. both bounds
    return {inf_.reshape(full), sup_.reshape(full), int(shape.size()), empty_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
