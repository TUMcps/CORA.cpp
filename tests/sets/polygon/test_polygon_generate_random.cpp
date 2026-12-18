// test_polygon_generate_random - Polygon::generate_random
//
// The stated property: the polygon is convex, of one piece, has area, and the same seed gives the
// same polygon.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/generateRandom.m
// PROPERTY: contSet/@polygon/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/polygon/polygon.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Random polygons are convex of one piece with an area; a seed repeats.
void random_polygons(const std::string &b) {
    Rng rng(1), again(1);
    for (int k = 0; k < 5; ++k) {
        const Polygon pgon = Polygon::generate_random(rng);
        check(pgon.num_pieces() == 1 && pgon.is_convex() && pgon.volume() > 0.0,
              b + ": a convex polygon with area");
        check(close(pgon.volume(), Polygon::generate_random(again).volume()),
              b + ": the seed repeats");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { random_polygons(b); });
    check(test::raises(
              [] {
                  Rng rng(1);
                  Polygon::generate_random(rng, 2);
              },
              Error::wrong_value),
          "generate_random: fewer than three points");
    {
        ChecksScope off(false);
        Rng rng(1);
        check(Polygon::generate_random(rng).num_pieces() == 1,
              "generate_random: with the checks off");
    }
    return test::finish("polygon generate_random");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
