// filter_out - the zonotopes of a list without those that another one contains
//
// A cell is dropped when another single cell, not dropped itself, contains it; of two equal cells
// the first stays, so every cell lies in a kept one. A union of several cells that covers a
// cell is not detected. The indices come in order.
//
// Syntax:
//           std::vector<int64_t> kept = Zonotope::filter_out(Zs);
//
// Inputs:
//           Zs - a nonempty list of zonotopes of one dimension n, no batch
//
// Outputs:
//           kept - the indices (0-based) of the cells that stay
//
// See also: Zonotope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/filterOut.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The cells that another one contains which stays: from the last cell on, so that of two equal
/// cells the first stays and every cell lies in a kept one.
std::vector<bool> aux_covered(const std::vector<Zonotope> &Zs) {
    std::vector<bool> removed(Zs.size(), false);
    for (std::size_t i = Zs.size(); i-- > 0;) {
        for (std::size_t j = 0; j < Zs.size() && !removed[i]; ++j) {
            removed[i] = j != i && !removed[j] && Zs[j].contains(Zs[i]);
        }
    }
    return removed;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::filter_out are wrong.
void aux_check_inputs(const std::vector<Zonotope> &Zs) {
    if (!(!Zs.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("the list of zonotopes must not be empty"));
    }
    for (const Zonotope &Z : Zs) {
        if (!(Z.dim() == Zs.front().dim() && Z.center().ndim() == 1)) {
            CORA_FAIL(Error::wrong_value,
                      "the zonotopes must be single sets of one dimension, got " +
                          shape_text(Z.center().shape()));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<int64_t> Zonotope::filter_out(const std::vector<Zonotope> &Zs) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Zs);
    }

    // 1. the cells that go
    const std::vector<bool> removed = aux_covered(Zs);
    // 2. the others, in order
    std::vector<int64_t> kept;
    // 3. their indices
    for (std::size_t i = 0; i < Zs.size(); ++i) {
        if (!removed[i]) {
            kept.push_back(int64_t(i));
        }
    }
    // 4. the cells that stay
    return kept;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
