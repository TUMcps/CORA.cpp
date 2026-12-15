// trace - the trace of a square matrix of Taylor models
//
// The sum of the diagonal A[0][0] + ... + A[n-1][n-1], from the first to the last. The rows hold
// models of the same variables (Error::dimension_mismatch), as many as there are rows, at least
// one.
//
// Syntax:
//           S = Taylm::trace(A);
//
// Inputs:
//           A - the rows of a square matrix of models over the same variables
//
// Outputs:
//           S - the trace, a model over their variables
//
// Guarantee: outer
//
// See also: det, sum

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@taylm/trace.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_check_list.h"

#include <cstddef>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::trace are wrong.
void aux_check_inputs(const std::vector<std::vector<Taylm>> &A) { priv_check_list(A); }

} // namespace


// ===========================================  MAIN  =========================================== //

Taylm Taylm::trace(const std::vector<std::vector<Taylm>> &A) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A);
    }

    // 1. the first diagonal entry
    Taylm out = A[0][0];
    // 2. the sum with each further one
    for (std::size_t i = 1; i < A.size(); ++i) {
        out = out.plus(A[i][i]);
    }
    // 3. the trace
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
