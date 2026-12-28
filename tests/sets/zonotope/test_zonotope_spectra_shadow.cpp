// test_zonotope_spectra_shadow - the spectrahedral shadow of the class Zonotope
//
//   HAND       a point by its factors, factors beyond 1
//   ERROR      a batch

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@zonotope/spectraShadow.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/spectra_shadow/spectra_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    const SpectraShadow S =
        Zonotope(vec({1.0, 0.0}), Tensor({{1.0, 1.0}, {0.0, 2.0}, {1.0, 0.0}})).spectra_shadow();
    check(S.A().size(1) == 6 && test::holds(S, {1.0, -1.0, 1.0}) &&
              close(test::point(S, {1.0, -1.0, 1.0}), {3.0, -1.0}),
          "a point");
    check(!test::holds(S, {1.1, 0.0, 0.0}) && !test::holds(S, {0.0, -1.1, 0.0}), "the factors");
    // a point has no factors
    check(close(Zonotope(vec({2.0}), Tensor::zeros({0, 1})).spectra_shadow().c(), {2.0}),
          "a point as a zonotope");
    check(test::raises(
              [] { Zonotope(Tensor({{0.0}, {1.0}}), Tensor::ones({2, 1, 1})).spectra_shadow(); },
              Error::not_supported),
          "refused: a batch");
    ChecksScope off(false);
    check(test::holds(Zonotope(vec({0.0}), Tensor({{1.0}})).spectra_shadow(), {0.5}),
          "valid with checks off");
    return test::finish("zonotope spectra_shadow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
