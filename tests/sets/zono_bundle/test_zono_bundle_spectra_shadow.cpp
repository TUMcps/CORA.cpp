// test_zono_bundle_spectra_shadow - the spectrahedral shadow of the class ZonoBundle
//
//   HAND       two intervals that overlap: the factors of both and the common point
//   ERROR      a batch

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@zonoBundle/spectraShadow.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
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
    const ZonoBundle B(
        {Zonotope(vec({0.0}), Tensor({{1.0}})), Zonotope(vec({1.0}), Tensor({{1.0}}))});
    const SpectraShadow S = B.spectra_shadow();
    check(test::holds(S, {0.5, -0.5, 0.5}) && close(test::point(S, {0.5, -0.5, 0.5}), {0.5}),
          "a common point");
    check(!test::holds(S, {-0.5, -1.0, -0.5}) && !test::holds(S, {0.5, 0.5, 0.5}),
          "a point of one zonotope only");
    check(test::raises(
              [] {
                  ZonoBundle({Zonotope(Tensor({{0.0}, {1.0}}), Tensor::ones({2, 1, 1}))})
                      .spectra_shadow();
              },
              Error::not_supported),
          "refused: a batch");
    ChecksScope off(false);
    check(test::holds(ZonoBundle({Zonotope(vec({0.0}), Tensor({{1.0}}))}).spectra_shadow(), {0.5}),
          "valid with checks off");
    return test::finish("zono_bundle spectra_shadow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
