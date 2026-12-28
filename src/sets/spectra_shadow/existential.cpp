// existential - the set as the solutions of a matrix inequality with further variables
//
//           S = { x | B_0 + sum x_i B_i + sum y_j C_j >= 0 for some y }
//
// The variables beta of the set become y, and x = c + G' beta two rows per dimension.
//
// Syntax:
//           auto [B, C] = S.existential();
//
// Inputs:
//           S - a spectrahedral shadow
//
// Outputs:
//           B - the matrices of the points, (n + 1, l, l) with l = k + 2 n
//           C - the matrices of the other variables, (m, l, l)
//
// Guarantee: exact
//
// See also: SpectraShadow::from_existential

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/generateESumRep.m
// CORA: contSet/@spectraShadow/private/priv_translateSpectrahedron.m
// CORA: contSet/@spectraShadow/private/priv_mtimesIsomorphism.m
// CORALean: ContSet/SpectraShadow/Float/Operations/GenerateESumRep.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv.h"

#include <cstdint>
#include <utility>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> SpectraShadow::existential() const {
    // check inputs
    InputChecks checks;

    // 1. the rows G' beta - x = -c in the variables (x, beta)
    const int64_t n = dim(), m = num_generators();
    const Tensor R = Tensor::concat({c_.eye_like(n) * -1.0, G_.matrix_transpose()}, 1);
    // 2. with the inequality of beta
    const Tensor A =
        priv_blocks({priv_with_variables(A_, n, 0), priv_equalities(priv_negated(c_), R)});
    // 3. the matrices of x and those of beta
    return {A.slice(0, 0, n + 1), A.slice(0, n + 1, n + 1 + m)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
