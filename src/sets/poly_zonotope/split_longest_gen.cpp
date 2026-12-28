// split_longest_gen - the halves of a polynomial zonotope along the factor of its longest generator
//
// The longest dependent generator is the one with the largest sum of squares of its entries; the
// factor is the one of its largest exponent. Ties go to the first. The set is split along that
// factor (split_dep_factor).
//
// Syntax:
//           [S1, S2] = pZ.split_longest_gen();
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n with at least one dependent generator
//             (Error::wrong_value otherwise)
//
// Outputs:
//           S1 - the half where the factor lies in [0, 1]
//           S2 - the half where the factor lies in [-1, 0]
//
// See also: split_dep_factor

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/splitLongestGen.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::split_longest_gen are wrong.
void aux_check_inputs(const PolyZonotope &self) {
    if (!(self.num_dependent() > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("the set has no dependent generator"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int64_t PolyZonotope::longest_gen_factor() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the longest generator by the sum of squares of its entries
    const int64_t n = dim(), h = num_dependent();
    // 2. generator entries
    const std::vector<double> G = G_.data();
    // 3. sums of squares
    std::vector<double> sq(static_cast<std::size_t>(h), 0.0);
    // 4. per generator
    for (int64_t j = 0; j < h; ++j) {
        for (int64_t r = 0; r < n; ++r) {
            sq[std::size_t(j)] += G[std::size_t(j * n + r)] * G[std::size_t(j * n + r)];
        }
    }
    // 5. the longest generator
    const auto longest = std::size_t(std::max_element(sq.begin(), sq.end()) - sq.begin());
    // 6. its factor of the largest exponent
    const std::vector<int> &e = E_[longest];
    // 7. its factor
    const auto row = std::size_t(std::max_element(e.begin(), e.end()) - e.begin());
    // 8. its identifier
    return id_[row];
}

std::pair<PolyZonotope, PolyZonotope> PolyZonotope::split_longest_gen() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. split along the factor of the longest generator
    return split_dep_factor(longest_gen_factor());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
