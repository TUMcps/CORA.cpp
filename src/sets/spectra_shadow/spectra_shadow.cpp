// spectra_shadow - the constructors of a spectrahedral shadow
//
//           S = { c + G' beta | A_0 + beta_1 A_1 + ... + beta_m A_m is positive semidefinite }
//
// Syntax:
//           SpectraShadow S(A);
//           SpectraShadow S(A, c);
//           SpectraShadow S(A, c, G);
//           SpectraShadow S = SpectraShadow::from_existential(B, C);
//           SpectraShadow S(set);
//
// Inputs:
//           A - the symmetric matrices A_0, ..., A_m, (m + 1, k, k)
//           c - the center (n); optional, default: 0
//           G - the generators (m, n), one per row; optional, default: the identity
//           B - the symmetric matrices B_0, ..., B_n of the points, (n + 1, k, k)
//           C - the symmetric matrices of the other variables, (p, k, k); (0, k, k) for none
//           set - an Interval, Zonotope, ConZonotope, ZonoBundle, Polytope, Ellipsoid or Capsule
//
// Outputs:
//           S - the set
//
// See also: existential, conversions
//
// References:
//    [1] T. Netzer. "Spectrahedra and their shadows", Habilitation, University of Leipzig, 2011.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/spectraShadow.m
// CORA: contSet/@spectraShadow/copy.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises unless A holds at least `least` finite symmetric matrices.
void aux_check_matrices(const Tensor &A, int64_t least, const std::string &name) {
    bool valid = A.ndim() == 3 && A.size(0) >= least && A.size(1) >= 1 && A.size(1) == A.size(2);
    if (valid && A.numel() > 0) {
        const double size = A.abs().max().item();
        valid = (A - A.matrix_transpose()).abs().max().item() <= numerics::kSymmetricMatrix * size;
    }
    if (!valid) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  name + " must be finite symmetric matrices (count, k, k), at least " +
                      std::to_string(least));
    }
}

/// Raises if the inputs of SpectraShadow::SpectraShadow are wrong.
void aux_check_inputs(const Tensor &A, const std::optional<Tensor> &c,
                      const std::optional<Tensor> &G) {
    aux_check_matrices(A, 1, "A");
    const int64_t m = A.size(0) - 1;
    const bool generators = !G || (G->ndim() == 2 && G->size(0) == m);
    const bool center = !c || (c->ndim() == 1 && c->size(0) == (G && generators ? G->size(1) : m));
    if (!generators || !center) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "G must have a row for each of the " + std::to_string(m) +
                      " matrices after A_0, and c the length of its rows");
    }
}

/// Raises if the inputs of SpectraShadow::from_existential are wrong.
void aux_check_inputs(const Tensor &B, const Tensor &C) {
    aux_check_matrices(B, 1, "B");
    aux_check_matrices(C, 0, "C");
    if (B.size(1) != C.size(1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the matrices of B and C must have one size"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

SpectraShadow::SpectraShadow(Tensor A, const std::optional<Tensor> &c,
                             const std::optional<Tensor> &G)
    : ContSet(kClassId), A_(std::move(A)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A_, c, G);
    }

    // 1. the number of variables, which is the dimension if c and G are missing
    const int64_t m = A_.size(0) - 1;
    // 2. the center and the generators, or the identity
    c_ = c ? *c : A_.zeros_like({G ? G->size(1) : m});
    G_ = G ? *G : A_.eye_like(m);
}

SpectraShadow SpectraShadow::from_existential(const Tensor &B, const Tensor &C) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(B, C);
    }

    // 1. the variables are the points and the others, which are projected out
    const int64_t n = B.size(0) - 1;
    const Tensor G = Tensor::concat({B.eye_like(n), B.zeros_like({C.size(0), n})}, 0);
    // 2. the set
    return SpectraShadow(Tensor::concat({B, C}, 0), B.zeros_like({n}), G);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
