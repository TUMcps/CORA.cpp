// test_ellipsoid_spectra_shadow - the spectrahedral shadow of the class Ellipsoid
//
//   HAND       an ellipse; a segment as an ellipsoid without volume, where CORA inverts its matrix
//   ERROR      a batch

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@ellipsoid/spectraShadow.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/spectra_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    const SpectraShadow E =
        Ellipsoid(vec({1.0, 0.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}})).spectra_shadow();
    check(test::holds(E, {3.0, 0.0}) && test::holds(E, {1.0, 1.0}) && !test::holds(E, {3.1, 0.0}),
          "an ellipse");
    const SpectraShadow flat =
        Ellipsoid(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 0.0}})).spectra_shadow();
    check(test::holds(flat, {3.0, 2.0}) && !test::holds(flat, {1.0, 2.1}), "without volume");
    check(!test::holds(Ellipsoid::empty(1).spectra_shadow(), {0.0}), "the empty ellipsoid");
    check(test::raises(
              [] { Ellipsoid(Tensor({{0.0}, {1.0}}), Tensor::ones({2, 1, 1})).spectra_shadow(); },
              Error::not_supported),
          "refused: a batch");
    ChecksScope off(false);
    check(test::holds(Ellipsoid(vec({0.0}), Tensor({{1.0}})).spectra_shadow(), {0.5}),
          "valid with checks off");
    return test::finish("ellipsoid spectra_shadow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
