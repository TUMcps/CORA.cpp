// test_spectra_shadow_zonotope - zonotopes around a spectrahedral shadow and the conversions that
//
// start from them
//
//   HAND       a disk and a box
//   EDGE       the empty set
//   ERROR      an unbounded set

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/zonotope.m
// CORA: contSet/@spectraShadow/conZonotope.m
// CORA: contSet/@spectraShadow/conPolyZono.m
// CORA: contSet/@spectraShadow/polyZonotope.m
// CORA: contSet/@spectraShadow/zonoBundle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "testing.h"

#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include <cmath>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The unit disk around (1, 2): a semidefinite program.
SpectraShadow aux_disk() {
    return SpectraShadow(Ellipsoid(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})));
}

/// The box [0, 1] x [2, 4]: a linear program.
SpectraShadow aux_box() { return SpectraShadow(Interval(vec({0.0, 2.0}), vec({1.0, 4.0}))); }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const SpectraShadow S = aux_disk();
    const Interval box = S.zonotope().interval();
    check(close(box.inf(), {0.0, 1.0}, 1e-4) && close(box.sup(), {2.0, 3.0}, 1e-4) &&
              box.sup().data()[0] >= 2.0 - 1e-12,
          "the box of the disk");
    check(close(aux_box().zonotope().interval().sup(), {1.0, 4.0}), "the box");
    // every class that starts from the zonotope
    const Tensor d = vec({1.0, 0.0});
    check(close(ConZonotope(S).support_function(d).item(), 2.0, 1e-4) &&
              close(PolyZonotope(S).interval().sup(), {2.0, 3.0}, 1e-4) &&
              close(ConPolyZono(S).interval().sup(), {2.0, 3.0}, 1e-4) &&
              S.zono_bundle().parallel_sets() == 1 &&
              close(Zonotope(S).support_function(d).item(), 2.0, 1e-4),
          "the conversions");
    // what has no zonotope
    check(test::raises([&] { SpectraShadow::empty(2).zonotope(); }, Error::empty_set), "empty");
    check(test::raises([&] { SpectraShadow::inf(2).zonotope(); }, Error::not_supported),
          "refused: the whole space");
    check(test::raises([&] { SpectraShadow(Tensor::from_data({1.0, 0.0}, {2, 1, 1})).zonotope(); },
                       Error::not_supported),
          "refused: unbounded");
    ChecksScope off(false);
    check(aux_box().zono_bundle().parallel_sets() == 1, "with checks off");
    return test::finish("spectra_shadow zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
