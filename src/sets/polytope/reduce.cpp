// reduce - an enclosure of a polytope by few random halfspaces
//
// The set is compacted; the empty set stays empty. Method "rand" draws 2 * order * n Gaussian
// directions and takes the support function of the set along each as the offset, so the result
// contains the set (a direction without bound drops its row). Not a batch.
//
// Syntax:
//           Pres = P.reduce(order, method);
//           Pres = P.reduce(order, method, rng);
//
// Inputs:
//           P - polytope of dimension n, not a batch
//           order - a positive integer: the number of rows is 2 * order * n
//           method - how the rows are chosen:
//             "rand"   random directions
//           rng - pointer to the generator that draws the directions; optional, default: a
//             generator of seed 0
//
// Outputs:
//           Pres - a polytope with at most 2 * order * n rows that contains P
//
// Guarantee: outer
//
// See also: Polytope::compact, Polytope::support_function

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polytope/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/methods.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::reduce are wrong.
void aux_check_inputs(const std::string &method, int order) {
    methods::polytope_reduce().require(method);
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the order must be a positive integer, got " + std::to_string(order));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::reduce(int order, const std::string &method, Rng *rng_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, order);
    }

    // 1. without a generator, a fixed seed gives the same directions every time
    Rng fallback(0);
    // 2. the generator
    Rng &rng = rng_arg ? *rng_arg : fallback;
    // 3. the compact set
    const Polytope P = compact();
    // 4. the empty set stays
    if (P.representsa("emptySet")) {
        return empty(dim());
    }
    // 5. the method of that name, of the library or an own one
    return methods::polytope_reduce().call(method, P, order, &rng);
}

Set Polytope::reduce_impl(int order) const { return reduce(order, "rand"); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
