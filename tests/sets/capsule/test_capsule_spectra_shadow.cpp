// test_capsule_spectra_shadow - the spectrahedral shadow of the class Capsule
//
//   HAND       a point of the ball plus one of the segment; one beyond the ball or the segment
//   ERROR      a batch

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@capsule/spectraShadow.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/spectra_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    const SpectraShadow S = Capsule(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.5).spectra_shadow();
    // the point (0.3, 0.4) of the ball and the end of the segment
    check(test::holds(S, {0.3, 0.4, 1.0}) && close(test::point(S, {0.3, 0.4, 1.0}), {1.3, 0.4}),
          "a point");
    check(!test::holds(S, {0.4, 0.4, 1.0}) && !test::holds(S, {0.0, 0.0, 1.1}),
          "beyond the ball or the segment");
    check(!test::holds(Capsule::empty(1).spectra_shadow(), {0.0}), "the empty capsule");
    check(test::raises(
              [] {
                  Capsule(Tensor({{0.0}, {1.0}}), Tensor({{0.0}, {1.0}}), Tensor({1.0, 1.0}))
                      .spectra_shadow();
              },
              Error::not_supported),
          "refused: a batch");
    ChecksScope off(false);
    check(test::holds(Capsule(vec({0.0}), vec({1.0}), 1.0).spectra_shadow(), {0.5, 0.5}),
          "valid with checks off");
    return test::finish("capsule spectra_shadow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
