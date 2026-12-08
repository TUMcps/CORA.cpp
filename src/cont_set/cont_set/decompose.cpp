// decompose - the projections of a set onto blocks of coordinates
//
// Each block is a range of consecutive coordinates; the projection onto it is project of the class,
// so its exactness is the class's. A single block is projected too, where CORA returns the whole
// set for one block (docs/cora-differences.md). Error::wrong_value for no block, a block with first
// > last, or a coordinate outside 0..n-1.
//
// Syntax:
//           Sub = S.decompose({{0, 1}, {2, 4}});
//
// Inputs:
//           S - a set of dimension n
//           blocks - first and last coordinate of each block, 0-based, both inclusive, in 0..n-1
//
// Outputs:
//           Sub - the projection of S onto each block, in the order of blocks
//
// See also: project

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/decompose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::decompose are wrong.
void aux_check_inputs(const ContSet &self, const std::vector<std::array<int64_t, 2>> &blocks) {
    if (!(!blocks.empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("decompose: name at least one block, e.g. {{0, 1}}"));
    }
    for (const std::array<int64_t, 2> &block : blocks) {
        if (!(0 <= block[0] && block[0] <= block[1] && block[1] < self.dim())) {
            CORA_FAIL(Error::wrong_value, "decompose: the block {" + std::to_string(block[0]) +
                                              ", " + std::to_string(block[1]) +
                                              "} must satisfy 0 <= first <= last < " +
                                              std::to_string(self.dim()));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Set> ContSet::decompose(const std::vector<std::array<int64_t, 2>> &blocks) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, blocks);
    }

    // 1. the parts
    std::vector<Set> parts;
    // 2. one per block
    for (const std::array<int64_t, 2> &block : blocks) {
        std::vector<int64_t> dims;
        for (int64_t d = block[0]; d <= block[1]; ++d) {
            dims.push_back(d);
        }
        parts.push_back(project(dims));
    }
    // 3. all parts
    return parts;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
