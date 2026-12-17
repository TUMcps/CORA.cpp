// test_polygon_get_regions - Polygon::get_regions
//
// Hand cases: two squares apart are two regions, two touching are one, the L is one, the empty
// polygon has none; the stated property: the regions partition the pieces.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/getRegions.m
// PROPERTY: contSet/@polygon/getRegions.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/polygon/polygon.h"
#include "polygon_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Squares apart, touching, the L and nothing.
void hand_cases(const std::string &b) {
    const Polygon apart = test::unit_square().unite(test::unit_square().plus(vec({3.0, 0.0})));
    check(apart.get_regions().size() == 2, b + ": two squares apart are two regions");
    const Polygon touching = test::unit_square().unite(test::unit_square().plus(vec({1.0, 0.0})));
    check(touching.get_regions().size() == 1, b + ": touching squares are one");
    check(test::l_shape().get_regions().size() == 1, b + ": the L");
    check(Polygon::empty().get_regions().empty(), b + ": the empty polygon");
    std::vector<Polygon> two = apart.get_regions();
    check(close(two[0].volume() + two[1].volume(), 2.0), b + ": the areas add");
}

/// The regions of random polygons hold all their pieces, each piece once.
void partition(const std::string &b) {
    Rng rng(4);
    for (int k = 0; k < 5; ++k) {
        const Polygon P = test::random_polygon(rng, 4);
        int64_t pieces = 0;
        for (const Polygon &R : P.get_regions()) {
            pieces += R.num_pieces();
        }
        check(pieces == P.num_pieces(), b + ": the regions partition the pieces");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        hand_cases(b);
        partition(b);
    });
    {
        ChecksScope off(false);
        check(test::l_shape().get_regions().size() == 1,
              "get_regions: the same with the checks off");
    }
    return test::finish("polygon get_regions");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
