// test_polygon_interval - Polygon::interval: the interval enclosure of the pieces

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"
#include "polygon_testing.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void boxes(const std::string &b) {
    const Interval I = test::l_shape().interval();
    check(close(I.inf(), {0.0, 0.0}) && close(I.sup(), {2.0, 2.0}),
          b + ": the interval enclosure of the L");
    check(Polygon::empty().interval().is_empty(), b + ": no piece, the empty interval");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { boxes(b); });
    {
        ChecksScope off(false);
        check(close(test::unit_square().interval().sup(), {1.0, 1.0}),
              "interval: the same with the checks off");
    }
    return test::finish("polygon interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
