// filter_out - the zonotopes of a list that no other contains, as CORA's zonotope.filterOut
//
// CORA keeps a cell that has a remainder after the set differences with all the others, which
// decides whether a union covers the cell. A union of polytopes is not decided here, only the easy
// cover: a cell is dropped when another single cell contains it (so two equal cells drop each
// other, as in CORA). The cells kept are a superset of CORA's. CORA lists the cells sorted by
// volume; the indices are in order.
//
// Syntax:
//           std::vector<int64_t> kept = Zonotope::filter_out(Zs);
//
// Inputs:
//           Zs - a nonempty list of zonotopes of one dimension (no batch)
//
// Outputs:
//           kept - the indices (0-based) of the cells that no other cell contains
//
// See also: Zonotope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/filterOut.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::filter_out are wrong.
void aux_check_inputs(const std::vector<Zonotope> &Zs) {
    if (!(!Zs.empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("filter_out: the list of zonotopes must not be empty"));
    }
    for (const Zonotope &Z : Zs) {
        if (!(Z.dim() == Zs.front().dim() && Z.center().ndim() == 1)) {
            CORA_FAIL(Error::wrong_value,
                      "filter_out: the zonotopes must be single sets of one dimension, got " +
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

    // 1. indices of the cells that stay
    std::vector<int64_t> kept;
    // 2. a cell stays unless another one contains it
    for (std::size_t i = 0; i < Zs.size(); ++i) {
        bool covered = false;
        for (std::size_t j = 0; j < Zs.size() && !covered; ++j) {
            covered = j != i && Zs[j].contains(Zs[i]);
        }
        if (!covered) {
            kept.push_back(int64_t(i));
        }
    }
    // 3. indices
    return kept;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
