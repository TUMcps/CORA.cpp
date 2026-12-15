// prod - the product of Taylor models
//
// The product of the models T[0], ..., T[n-1], formed from the first to the last with times: every
// product truncates at the order of the first model and moves the rest to the remainder.
// The models must range over the same variables (Error::dimension_mismatch), and there must be
// at least one (Error::wrong_value). CORA sums a matrix of models along a dimension; a model here
// is a scalar, so the product is over a list.
//
// Syntax:
//           S = Taylm::prod(T);
//
// Inputs:
//           T - the models, a list of at least one, over the same variables
//
// Outputs:
//           S - the product, a model over their variables, an enclosure
//
// Guarantee: outer
//
// See also: plus, times, det, trace
//
// References:
//    [1] K. Makino, M. Berz. "Taylor models and other validated functional inclusion methods",
//        International Journal of Pure and Applied Mathematics, 2003.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/prod.m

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

/// Raises if the inputs of Taylm::prod are wrong.
void aux_check_inputs(const std::vector<Taylm> &T) { priv_check_list(T); }

} // namespace


// ===========================================  MAIN  =========================================== //

Taylm Taylm::prod(const std::vector<Taylm> &T) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(T);
    }

    // 1. the first model
    Taylm out = T.front();
    // 2. the product with each further one
    for (std::size_t i = 1; i < T.size(); ++i) {
        out = out.times(T[i]);
    }
    // 3. the product
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
