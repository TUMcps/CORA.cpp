// test_taylm_queries - empty Taylor models, what they are proven to be and their bounds

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg, Niklas Kochdumper
// CORA: contSet/@taylm/empty.m
// CORA: contSet/@taylm/representsa.m
// CORA: contSet/@taylm/supportFunc_.m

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
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-checked: the box [1, 3] x [-1, 1], a point and the empty models.
void known_values(const std::string &b) {
    const std::vector<Taylm> box =
        Taylm::from_interval(Interval(Tensor({1.0, -1.0}), Tensor({3.0, 1.0})));
    const Tensor dir({1.0, 2.0});
    check(close(Taylm::support_function(box, dir), 5.0) &&
              close(Taylm::support_function(box, dir, "lower"), -1.0),
          b + ": the bounds of the box");
    check(!Taylm::representsa(box, "point") && !Taylm::representsa(box, "emptySet"),
          b + ": a box is neither");
    const std::vector<Taylm> point{Taylm::constant(2.0, 1)};
    check(Taylm::representsa(point, "point"), b + ": a constant is a point");
    const std::vector<Taylm> narrow{Taylm::from_range(0.0, 1e-9, 1)};
    check(!Taylm::representsa(narrow, "point") && Taylm::representsa(narrow, "point", 1e-8),
          b + ": a narrow range is a point within a tolerance");
    const std::vector<Taylm> none = Taylm::empty(2);
    check(none.size() == 2 && none[0].num_vars() == 2 && Taylm::representsa(none, "emptySet"),
          b + ": the empty models");
}

/// Wrong inputs are refused.
void wrong_calls_are_refused(const std::string &b) {
    const std::vector<Taylm> one{Taylm::constant(1.0, 1)};
    check(test::raises([&] { Taylm::empty(0); }, Error::wrong_value), b + ": no dimension");
    check(test::raises([&] { Taylm::representsa(one, "origin"); }, Error::not_supported),
          b + ": another type");
    check(test::raises([&] { Taylm::support_function(one, Tensor({1.0, 1.0})); },
                       Error::dimension_mismatch),
          b + ": the direction");
    check(test::raises([&] { Taylm::support_function(one, Tensor({1.0}), "range"); },
                       Error::wrong_value),
          b + ": the type");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        known_values(b);
        wrong_calls_are_refused(b);
    });
    ChecksScope off(false);
    check(Taylm::empty(1).size() == 1, "with the checks off");
    return test::finish("taylm queries");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
