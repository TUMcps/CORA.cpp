// spectra_shadow - the spectrahedral shadow of a zonotope
//
// The variables are the factors: 1 + beta_j >= 0 for all j, then 1 - beta_j >= 0.
//
// Syntax:
//           SpectraShadow S = Z.spectra_shadow();
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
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
// CORA: contSet/@zonotope/spectraShadow.m
// CORALean: ContSet/Conversion/Float/Operations/Zonotope_to_SpectraShadow.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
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

SpectraShadow Zonotope::spectra_shadow() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(center());
    }

    // 1. the rows -beta <= 1 and beta <= 1
    const Tensor &G = generators();
    const Tensor E = G.eye_like(G.size(0));
    const Tensor rows = Tensor::concat({E * -1.0, E}, 0);
    // 2. the center and the generators
    return SpectraShadow(priv_rows(G.full_like({2 * G.size(0)}, 1.0), rows), center(), G);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
