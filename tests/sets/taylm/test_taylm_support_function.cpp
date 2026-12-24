// test_taylm_support_function - Taylm::support_function

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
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

/// Hand-checked: the box [1, 3] x [-1, 1] in the direction (1, 2).
void known_values(const std::string &b) {
    const std::vector<Taylm> box =
        Taylm::from_interval(Interval(Tensor({1.0, -1.0}), Tensor({3.0, 1.0})));
    const Tensor dir({1.0, 2.0});
    check(close(Taylm::support_function(box, dir), 5.0) &&
              close(Taylm::support_function(box, dir, "lower"), -1.0),
          b + ": the bounds of the box");
}

/// Wrong inputs are refused.
void wrong_calls_are_refused(const std::string &b) {
    const std::vector<Taylm> one{Taylm::constant(1.0, 1)};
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
    check(Taylm::support_function({Taylm::constant(1.0, 1)}, Tensor({1.0})) == 1.0,
          "with the checks off");
    return test::finish("taylm support_function");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
