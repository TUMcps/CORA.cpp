// priv_check_expm - why the matrix zonotope or the order of an exponential is refused
//
// Syntax:
//           priv_check_expm(A, max_order, "expm");
//
// Inputs:
//           A - the matrix zonotope
//           max_order - the order of the series, nonnegative
//           operation - the name of the operation in the message
//
// See also: expm, expm_independent

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "global/format.h"

#include <cstdint>
#include <string>

namespace cora::dynamics {

inline void priv_check_expm(const sets::Zonotope &A, int64_t max_order, const char *operation) {
    if (A.center().size(-2) != A.center().size(-1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(operation) + ": the matrix zonotope must be square, got the shape " +
                      shape_text(A.center().shape()));
    }
    if (max_order < 0) {
        CORA_FAIL(Error::wrong_value, std::string(operation) +
                                          ": the order must be nonnegative, got " +
                                          std::to_string(max_order));
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
