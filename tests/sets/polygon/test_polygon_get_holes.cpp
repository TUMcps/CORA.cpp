// test_polygon_get_holes - the holes of polygons

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/getHoles.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The square [lo, hi]^2.
Polygon square(double lo, double hi) {
    return Polygon(Tensor({{lo, lo}, {hi, lo}, {hi, hi}, {lo, hi}}));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Polygon frame = square(0, 6).set_difference(square(2, 4));
        const std::vector<Polygon> holes = frame.get_holes();
        check(holes.size() == 1, b + ": one hole");
        check(!holes.empty() && test::close(holes[0].volume(), 4.0), b + ": its area");
        const Polygon two = square(0, 9).set_difference(square(1, 2)).set_difference(square(5, 7));
        check(two.get_holes().size() == 2, b + ": two holes");
        check(square(0, 1).get_holes().empty(), b + ": no hole");
        check(Polygon::empty().get_holes().empty(), b + ": the empty polygon");
    });
    check(
        test::raises([] { Polygon(Tensor({{1.0, 2.0, 3.0}})); }, Error::wrong_input_in_constructor),
        "a boundary that is not of the plane");
    ChecksScope off(false);
    check(square(0, 1).get_holes().empty(), "get_holes with the checks off");
    return test::finish("polygon get holes");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
