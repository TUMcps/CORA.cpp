// test_spectra_shadow_representsa - whether a shadow is the empty set, the origin, a point or the
//
// space
//
//   HAND       each kind, and the conversion of a point
//   ERROR      another kind

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "testing.h"

#include <cmath>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The unit disk around (1, 2): a semidefinite program.
SpectraShadow aux_disk() {
    return SpectraShadow(Ellipsoid(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const Tensor zero = Tensor({{0.0, 0.0}, {0.0, 0.0}});
    const SpectraShadow S = aux_disk(), point = S.linear_map(zero).plus(vec({1.0, -1.0}));
    check(SpectraShadow::empty(2).representsa("emptySet") && !S.representsa("emptySet"), "empty");
    check(point.representsa("point") && !point.representsa("origin") && !S.representsa("point"),
          "a point");
    check(S.linear_map(zero).representsa("origin"), "the origin");
    check(SpectraShadow::inf(2).representsa("fullspace") && !S.representsa("fullspace"),
          "the whole space");
    check(!SpectraShadow::empty(2).representsa("point"), "the empty set is no point");
    check(point.representsa_as("point").has_value(), "as an interval");
    check(test::raises([&] { S.representsa("zonotope"); }, Error::not_supported),
          "refused: another kind");
    ChecksScope off(false);
    check(!S.representsa("emptySet"), "with checks off");
    return test::finish("spectra_shadow representsa");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
