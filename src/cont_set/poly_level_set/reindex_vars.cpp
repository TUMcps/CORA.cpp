// reindex_vars - the constraint system with the factors renamed or selected
//
// Factor k of the result reads factor f[k] of the system: the exponent of every monomial in factor
// k is its old exponent in factor f[k]. A factor that f does not name is dropped, so no monomial
// may read it (the rows at y o f are the rows at y only then). Raises Error::wrong_value if an
// entry of f is not a factor, or a factor that f leaves out is read by a monomial.
//
// Syntax:
//           R = S.reindex_vars(f);
//
// Inputs:
//           S - a constraint system on p factors
//           f - the old factor that each new factor reads, 0-based, entries in [0, p), which
//             include every factor that a monomial reads
//
// Outputs:
//           R - the same rows on f.size() factors
//
// See also: pad_vars

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: an operation on the constraints of conPolyZono (CORA's fields A, b and EC)
// CORALean: ContSet/PolyLevelSet/Float/Operations/ReindexVars.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyLevelSet::reindex_vars are wrong.
void aux_check_inputs(const PolyLevelSet &self, const std::vector<int64_t> &f) {
    const int64_t p = self.num_vars();
    // the entries of f are factors
    std::vector<bool> named(std::size_t(p), false);
    for (const int64_t k : f) {
        if (!(k >= 0 && k < p)) {
            CORA_FAIL(Error::wrong_value, "reindex_vars: the factor " + std::to_string(k) +
                                              " is not in [0, " + std::to_string(p) + ")");
        }
        named[std::size_t(k)] = true;
    }
    // a factor that f leaves out must be read by no monomial
    for (const std::vector<int> &monomial : self.exponents()) {
        for (std::size_t k = 0; k < monomial.size(); ++k) {
            if (!named[k] && monomial[k] != 0) {
                CORA_FAIL(Error::wrong_value, "reindex_vars: the factor " + std::to_string(k) +
                                                  " is read by a monomial, so f must name it");
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyLevelSet PolyLevelSet::reindex_vars(const std::vector<int64_t> &f) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, f);
    }

    // 1. factor k of the new system reads the old factor f[k]
    Exponents R;
    // 2. each monomial
    for (const std::vector<int> &col : R_) {
        std::vector<int> e;
        e.reserve(f.size());
        for (const int64_t k : f) {
            e.push_back(col[std::size_t(k)]);
        }
        R.push_back(std::move(e));
    }
    // 3. the system
    return {A_, b_, std::move(R), int64_t(f.size())};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
