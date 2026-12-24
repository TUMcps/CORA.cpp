// test_taylm_representsa - Taylm::representsa

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@taylm/representsa.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-checked: a box is neither, a constant is a point, the empty models hold no point.
void known_values(const std::string &b) {
    const std::vector<Taylm> box =
        Taylm::from_interval(Interval(Tensor({1.0, -1.0}), Tensor({3.0, 1.0})));
    check(!Taylm::representsa(box, "point") && !Taylm::representsa(box, "emptySet"),
          b + ": a box is neither");
    check(Taylm::representsa({Taylm::constant(2.0, 1)}, "point"), b + ": a constant is a point");
    const std::vector<Taylm> narrow{Taylm::from_range(0.0, 1e-9, 1)};
    check(!Taylm::representsa(narrow, "point") && Taylm::representsa(narrow, "point", 1e-8),
          b + ": a narrow range is a point within a tolerance");
    check(Taylm::representsa(Taylm::empty(2), "emptySet"), b + ": the empty models");
}

/// Wrong inputs are refused.
void wrong_calls_are_refused(const std::string &b) {
    check(test::raises([&] { Taylm::representsa({Taylm::constant(1.0, 1)}, "origin"); },
                       Error::not_supported),
          b + ": another type");
    check(test::raises([&] { Taylm::representsa({}, "point"); }, Error::wrong_value),
          b + ": no model");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        known_values(b);
        wrong_calls_are_refused(b);
    });
    ChecksScope off(false);
    check(Taylm::representsa(Taylm::empty(1), "emptySet"), "with the checks off");
    return test::finish("taylm representsa");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
