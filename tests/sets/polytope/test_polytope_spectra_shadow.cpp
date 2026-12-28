// test_polytope_spectra_shadow - the spectrahedral shadow of the class Polytope
//
//   HAND       a ray with an equality, a triangle by its vertices, a set without bounds
//   ERROR      a batch

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@polytope/spectraShadow.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/spectra_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    const SpectraShadow ray =
        Polytope(Tensor({{1.0, 0.0}}), vec({1.0}), Tensor({{1.0, 1.0}}), vec({3.0}))
            .spectra_shadow();
    check(test::holds(ray, {0.0, 3.0}) && !test::holds(ray, {0.0, 2.9}) &&
              !test::holds(ray, {2.0, 1.0}) && test::holds(ray, {-50.0, 53.0}),
          "a ray");
    // by its vertices
    const SpectraShadow triangle =
        Polytope(Tensor({{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}})).spectra_shadow();
    check(test::holds(triangle, {0.5, 0.5}) && !test::holds(triangle, {0.6, 0.5}), "a triangle");
    // all points and none
    check(test::holds(Polytope::inf(2).spectra_shadow(), {1e6, -1e6}) &&
              !test::holds(Polytope::empty(2).spectra_shadow(), {0.0, 0.0}),
          "the whole space and the empty set");
    check(test::raises(
              [] { Polytope(Tensor::ones({2, 1, 1}), Tensor::ones({2, 1})).spectra_shadow(); },
              Error::not_supported),
          "refused: a batch");
    ChecksScope off(false);
    check(test::holds(Polytope(Tensor({{1.0}}), vec({1.0})).spectra_shadow(), {0.5}),
          "valid with checks off");
    return test::finish("polytope spectra_shadow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
