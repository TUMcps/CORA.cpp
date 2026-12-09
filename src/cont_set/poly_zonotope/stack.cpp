// stack - polynomial zonotopes one below the other, sharing their factors
//
// The sets are placed one below the other in pairs: two sets of dimensions n1 and n2 are padded
// with zeros to n1 + n2 coordinates and added by exact_plus, so that equal identifiers stay one
// factor. Sets that are independent need different identifiers: the conversions and fresh_ids give
// them; cart_prod places the factors of the sets side by side. A set without dependent generators
// is added to the center only. The first two sets, the next two and so on are stacked in turn and
// each pair is stacked below the result so far.
//
// Syntax:
//           S = PolyZonotope::stack(sets);
//
// Inputs:
//           sets - one or more polynomial zonotopes, a list (Error::wrong_value if empty)
//
// Outputs:
//           S - the stacked set, of the sum of the dimensions
//
// See also: exact_plus, cart_prod

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polyZonotope/stack.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows of the matrix (rows, n) with `before` zero columns in front and `after` behind.
Tensor aux_pad(const Tensor &M, int64_t before, int64_t after) {
    const int64_t rows = M.shape()[0];
    return Tensor::concat({M.zeros_like({rows, before}), M, M.zeros_like({rows, after})}, -1);
}

/// The set with `before` zero coordinates in front and `after` behind.
PolyZonotope aux_extend(const PolyZonotope &S, int64_t before, int64_t after) {
    const Tensor &c = S.center();
    return {Tensor::concat({c.zeros_like({before}), c, c.zeros_like({after})}, -1),
            aux_pad(S.generators(), before, after),
            aux_pad(S.independent_generators(), before, after), S.exponents(), S.ids()};
}

/// The two sets one below the other.
PolyZonotope aux_stack2(const PolyZonotope &A, const PolyZonotope &B) {
    const PolyZonotope a = aux_extend(A, 0, B.dim()), b = aux_extend(B, A.dim(), 0);
    if (a.num_dependent() == 0) {
        return {b.center() + a.center(), b.generators(), b.independent_generators(), b.exponents(),
                b.ids()};
    }
    if (b.num_dependent() == 0) {
        return {a.center() + b.center(), a.generators(), a.independent_generators(), a.exponents(),
                a.ids()};
    }
    return a.exact_plus(b);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::stack are wrong.
void aux_check_inputs(const std::vector<PolyZonotope> &sets) {
    if (!(!sets.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("stack: at least one set is needed"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::stack(const std::vector<PolyZonotope> &sets) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(sets);
    }

    // 1. the stacked set
    std::optional<PolyZonotope> result;
    // 2. pair by pair
    for (std::size_t i = 0; i < sets.size(); i += 2) {
        const PolyZonotope pair = i + 1 < sets.size() ? aux_stack2(sets[i], sets[i + 1]) : sets[i];
        result = result ? aux_stack2(*result, pair) : pair;
    }
    // 3. the result
    return *result;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
