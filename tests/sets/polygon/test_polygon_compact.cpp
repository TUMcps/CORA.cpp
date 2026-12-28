// test_polygon_compact - compact of a polygon
//
// A square with a vertex just off an edge, thinned by every method.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/compact_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/set.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Every method on a square with a vertex just off an edge.
void thinned() {
    const Polygon square(
        Tensor({{0.0, 0.0}, {1.0, 0.0}, {2.0, 0.001}, {3.0, 0.0}, {3.0, 3.0}, {0.0, 3.0}}));
    for (const char *method : {"all", "simplify", "douglasPeucker"}) {
        const Set R = square.compact(method, 0.01);
        check(std::abs(R.as<Polygon>().volume() - 9.0) < 0.2, std::string("compact ") + method);
    }
    check(square.compact().as<Polygon>().vertices().size(0) <= 5, "compact: fewer vertices");
    check(test::raises([&] { square.compact("zeros"); }, Error::wrong_value),
          "compact: unknown method");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    thinned();
    ChecksScope off(false);
    check(Polygon::empty().compact().as<Polygon>().num_pieces() == 0, "compact, checks off");
    return test::finish("polygon compact");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
