// spectra_shadow - the spectrahedral shadow of a polytope
//
// A row b_i - a_i x >= 0 per halfspace, then both signs of the equalities.
//
// Syntax:
//           SpectraShadow S = P.spectra_shadow();
//
// Inputs:
//           P - a polytope of dimension n, not a batch
//
// Outputs:
//           S - the same set
//
// Guarantee: exact
//
// See also: SpectraShadow::SpectraShadow

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@polytope/spectraShadow.m
// CORALean: ContSet/Conversion/Float/Operations/HPolytope_to_SpectraShadow.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/spectra_shadow/private/priv.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises unless the set is one, not a batch.
void aux_check_inputs(const Tensor &c) {
    if (c.ndim() != 1) {
        CORA_FAIL(Error::not_supported,
                  std::string("a spectrahedral shadow is made of one set, not of a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

SpectraShadow Polytope::spectra_shadow() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(is_h_rep() ? b() : V().sum(0));
    }

    // 1. the halfspaces, computed from the vertices if there are none
    const Constraints H = constraints();
    // 2. as rows in the point itself
    return SpectraShadow(priv_rows(Tensor::concat({H.b, H.be, priv_negated(H.be)}, 0),
                                   Tensor::concat({H.A, H.Ae, H.Ae * -1.0}, 0)));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
