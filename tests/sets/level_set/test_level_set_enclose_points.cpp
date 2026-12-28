// test_level_set_enclose_points - level sets around points

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@levelSet/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Points around the unit circle and inside it.
Tensor points() {
    return Tensor(
        {{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}, {0.7, 0.7}, {-0.7, -0.7}, {0.2, 0.1}});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        for (const char *method : {"multiple", "single"}) {
            const LevelSet ls = LevelSet::enclose_points(points(), method);
            check(ls.contains(points(), 1e-6).all(), b + ": " + method + " holds the points");
            check(!ls.contains(Tensor({{3.0, 3.0}}), 1e-6).all(),
                  b + ": " + method + " is not all");
        }
        check(LevelSet::enclose_points(points()).num_equations() == 5, b + ": with the box");
    });
    check(test::raises([] { LevelSet::enclose_points(points(), "other"); }, Error::wrong_value),
          "an unknown method");
    check(test::raises([] { LevelSet::enclose_points(points(), "single", 0); }, Error::wrong_value),
          "order 0");
    ChecksScope off(false);
    check(LevelSet::enclose_points(points(), "multiple", 2).dim() == 2, "with the checks off");
    return test::finish("level set enclose points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
