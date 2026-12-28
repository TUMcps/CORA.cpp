// test_spectra_shadow_conversions - the constructors from the other sets
//
//   STATED PROPERTY  each is the member of the other set
//   ERROR      a batch

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the constructor gives the set of the member.
template <class S>
bool aux_same(const S &set) {
    const SpectraShadow a(set), b = set.spectra_shadow();
    return close(a.A(), b.A()) && close(a.c(), b.c()) && close(a.generators(), b.generators());
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const Tensor E({{1.0, 0.0}, {0.0, 1.0}});
    const Zonotope Z(vec({1.0, 2.0}), E);
    check(aux_same(Interval(vec({0.0, 1.0}), vec({2.0, 3.0}))) && aux_same(Z) &&
              aux_same(ConZonotope(Z)) && aux_same(ZonoBundle({Z, Z})),
          "zonotopes and their kind");
    check(aux_same(Polytope(E, vec({1.0, 1.0}))) && aux_same(Ellipsoid(vec({0.0, 0.0}), E)) &&
              aux_same(Capsule(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.5)),
          "a polytope, an ellipsoid, a capsule");
    check(test::raises([] { SpectraShadow(Interval(Tensor({{0.0}}), Tensor({{1.0}}))); },
                       Error::not_supported),
          "refused: an interval matrix");
    ChecksScope off(false);
    check(aux_same(Z), "valid with checks off");
    return test::finish("spectra_shadow conversions");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
