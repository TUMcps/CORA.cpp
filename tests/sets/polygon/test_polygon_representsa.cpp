// test_polygon_representsa - Polygon::representsa: the empty set and polygon

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       25-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@polygon/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "polygon_testing.h"
#include "testing.h"

#include <cmath>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void types() {
    check(Polygon::empty().representsa("emptySet") && !test::l_shape().representsa("emptySet") &&
              test::l_shape().representsa("polygon"),
          "representsa: emptySet and polygon");
    check(!test::l_shape().representsa("fullspace"), "representsa: fullspace");
    // a point is a polygon of one vertex, twice; CORA calls the empty polygon the origin
    const Polygon p({Polytope(Tensor({{1.0, 2.0}})), Polytope(Tensor({{1.0, 2.0}}))});
    const Polygon o({Polytope(Tensor({{0.0, 1e-9}}))});
    check(p.representsa("point") && !p.representsa("origin"), "representsa: a point");
    check(o.representsa("point") && !o.representsa("origin") && o.representsa("origin", 1e-8),
          "representsa: the origin up to a distance");
    check(!Polygon::empty().representsa("origin") && !Polygon::empty().representsa("point") &&
              !test::l_shape().representsa("point"),
          "representsa: neither a point nor the origin");
    check(test::raises([] { test::l_shape().representsa("zonotope"); }, Error::not_supported),
          "representsa: another type is not supported");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    types();
    {
        ChecksScope off(false);
        check(Polygon::empty().representsa("emptySet"),
              "representsa: the same with the checks off");
    }
    return test::finish("polygon representsa");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
