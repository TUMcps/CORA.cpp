// test_spectra_shadow_existential - the set by a matrix inequality on its points
//
//   HAND       a small set far from the origin: its points solve the inequality, others do not
//   (CORA
//              drops generators below 1e-5 in this case)
//   STATED PROPERTY  from_existential gives the set back

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/generateESumRep.m
// CORA: contSet/@spectraShadow/private/priv_translateSpectrahedron.m
// CORA: contSet/@spectraShadow/private/priv_mtimesIsomorphism.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/spectra_testing.h"
#include "testing.h"

#include <utility>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    // 1 + 1e-6 beta with |beta| <= 1
    const Tensor A = Tensor::concat({Tensor({{1.0, 0.0}, {0.0, 1.0}}).expand_dims(0),
                                     Tensor({{-1.0, 0.0}, {0.0, 1.0}}).expand_dims(0)},
                                    0);
    const SpectraShadow S(A, vec({1.0}), Tensor({{1e-6}}));
    const auto [B, D] = S.existential();
    const SpectraShadow back = SpectraShadow::from_existential(B, D);
    check(B.size(0) == 2 && D.size(0) == 1 && back.dim() == 1, "the sizes");
    // the variables are the point and beta
    check(test::holds(back, {1.0 + 5e-7, 0.5}) && !test::holds(back, {1.0, 0.5}) &&
              !test::holds(back, {1.0 + 2e-6, 2.0}) && close(test::point(back, {2.0, 0.5}), {2.0}),
          "the points and their variables");
    check(test::raises([&] { SpectraShadow::from_existential(B, Tensor::zeros({1, 1, 1})); },
                       Error::wrong_input_in_constructor),
          "refused: other matrices");
    ChecksScope off(false);
    check(S.existential().first.size(1) == 4, "valid with checks off");
    return test::finish("spectra_shadow existential");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
