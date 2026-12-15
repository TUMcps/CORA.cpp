// sum - Taylm sum: one model added up from a list of models
//
// The sum of the models T[0], ..., T[n-1], formed from the first to the last with plus.
// The models must range over the same variables (Error::dimension_mismatch), and there must be
// at least one (Error::wrong_value). CORA sums a matrix of models along a dimension; a model here
// is a scalar, so the sum is over a list.
//
// Syntax:
//           S = Taylm::sum(T);
//
// Inputs:
//           T - the models, a list of at least one, over the same variables
//
// Outputs:
//           S - the sum, a model over their variables
//
// Guarantee: outer
//
// See also: plus, times, det, trace

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/sum.m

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

/// Raises if the inputs of Taylm::sum are wrong.
void aux_check_inputs(const std::vector<Taylm> &T) { priv_check_list(T); }

} // namespace


// ===========================================  MAIN  =========================================== //

Taylm Taylm::sum(const std::vector<Taylm> &T) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(T);
    }

    // 1. the first model
    Taylm out = T.front();
    // 2. the sum with each further one
    for (std::size_t i = 1; i < T.size(); ++i) {
        out = out.plus(T[i]);
    }
    // 3. the sum
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
