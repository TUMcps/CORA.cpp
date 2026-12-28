// test_con_zonotope_spectra_shadow - the spectrahedral shadow of the class ConZonotope
//
//   PROPERTY   random factors: those that satisfy the constraint, and no others; the empty set
//   ERROR      a batch

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@conZonotope/spectraShadow.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/spectra_testing.h"
#include "testing.h"

#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    const ConZonotope K(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}),
                        Tensor({{1.0, 1.0, 1.0}}), vec({1.0}));
    const SpectraShadow S = K.spectra_shadow();
    Rng rng(4);
    for (int i = 0; i < 20; ++i) {
        const std::vector<double> u = rng.uniform(2, -1.0, 1.0);
        const double last = 1 - u[0] - u[1];
        check(test::holds(S, {u[0], u[1], last}) == (last >= -1 && last <= 1),
              "the factors that satisfy the constraint");
        check(!test::holds(S, {u[0], u[1], last + 0.1}), "and no others");
    }
    check(!test::holds(ConZonotope::empty(2).spectra_shadow(), {}), "the empty set");
    check(test::raises(
              [] { ConZonotope(Tensor({{0.0}, {1.0}}), Tensor::ones({2, 1, 1})).spectra_shadow(); },
              Error::not_supported),
          "refused: a batch");
    ChecksScope off(false);
    check(test::holds(ConZonotope(vec({0.0}), Tensor({{1.0}})).spectra_shadow(), {0.5}),
          "valid with checks off");
    return test::finish("con_zonotope spectra_shadow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
