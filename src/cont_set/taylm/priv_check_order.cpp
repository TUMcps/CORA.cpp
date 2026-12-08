// priv_check_order - the check of the degree of a Taylor model
//
// Raises Error::wrong_value for a degree below 1. It is called by the functions that make models,
// and only when the checks are on.
//
// Syntax:
//           priv_check_order(max_order, operation);
//
// Inputs:
//           max_order - the highest degree of the polynomial part
//           operation - the name of the calling operation, for the message
//
// Outputs:
//           error - Error::wrong_value if max_order < 1, else nothing
//
// See also: taylm

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Taylm, split from taylm.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/taylm/private/priv_check_order.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of priv_check_order are wrong.
void aux_check_inputs(int max_order, const char *operation) {
    if (!(max_order >= 1)) {
        CORA_FAIL(Error::wrong_value, std::string(operation) +
                                          ": max_order must be at least 1, got " +
                                          std::to_string(max_order));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_check_order(int max_order, const char *operation) {
    // 1. the order is checked when the checks are on
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(max_order, operation);
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
