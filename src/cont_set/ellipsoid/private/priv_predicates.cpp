// priv_predicates - whether an ellipsoid is empty or a point, and the refusal of a batch
//
// Syntax:
//           bool empty = priv_is_empty(E);
//           bool point = priv_is_point(E);
//           priv_check_unbatched(E, "is_bigger");
//
// Inputs:
//           E - an ellipsoid
//           operation - the name for the message
//
// Outputs:
//           r - the answer, or the identifier and text of the refusal
//
// See also: priv.h, Ellipsoid::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Victor Gassmann
// CORA: contSet/@ellipsoid/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool priv_is_empty(const Ellipsoid &E) { return E.empty_mask().all(); }

bool priv_is_point(const Ellipsoid &E) {
    if (priv_is_empty(E)) {
        return false;
    }
    // CORA's representsa_(E, 'point', eps): every entry of Q within eps of 0
    const Tensor near_zero = within_tol(E.Q(), E.Q().zeros_like(), machine_eps(E.Q().dtype()));
    return near_zero.reshape({near_zero.numel()}).all(0).item() != 0.0;
}

void priv_check_unbatched(const Ellipsoid &E, const char *operation) {
    if (E.Q().ndim() == 2) {
        return;
    }
    CORA_FAIL(Error::not_supported,
              std::string(operation) + ": it decides one ellipsoid; a batch is not supported");
}

void priv_check_pair(const Ellipsoid &E1, const Ellipsoid &E2, const char *operation) {
    const std::string name = operation;
    if (E1.dim() != E2.dim()) {
        CORA_FAIL(Error::dimension_mismatch, name + ": the ellipsoids differ in dimension, " +
                                                 std::to_string(E1.dim()) + " and " +
                                                 std::to_string(E2.dim()));
    }
    priv_check_unbatched(E1, operation);
    priv_check_unbatched(E2, operation);
    if (priv_is_empty(E1) || priv_is_empty(E2)) {
        CORA_FAIL(Error::empty_set, name + ": an ellipsoid is empty");
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
