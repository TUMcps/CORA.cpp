// test_cont_set_mink_diff - ContSet::mink_diff: {x | x + S2 in S}

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "unregistered_set.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// An interval minus an interval subtracts the bounds; a zonotope minus an interval or a zonotope
/// keeps the sum inside the minuend.
void the_difference_of_any_pair(const std::string &b) {
    const Interval I(vec({-1.0, 0.0}), vec({1.0, 2.0})), S(vec({-0.5, 0.0}), vec({0.5, 0.5}));
    const Set R = static_cast<const ContSet &>(I).mink_diff(S);
    check(test::close(R.as<Interval>().inf(), {-0.5, 0.0}) &&
              test::close(R.as<Interval>().sup(), {0.5, 1.5}),
          b + ": an interval minus an interval");
    const Zonotope Z(vec({0.0, 0.0}), Tensor::from_data({1.0, 0.0, 0.0, 1.0}, {2, 2}));
    const Zonotope Q(vec({0.0, 0.0}), Tensor::from_data({0.5, 0.0, 0.0, 0.25}, {2, 2}));
    const Interval box(vec({-0.5, -0.25}), vec({0.5, 0.25}));
    for (const ContSet *T :
         {static_cast<const ContSet *>(&Q), static_cast<const ContSet *>(&box)}) {
        const Set D = static_cast<const ContSet &>(Z).mink_diff(*T, "inner");
        check(D.is<Zonotope>(), b + ": a zonotope minus a zonotope or an interval");
        for (const std::vector<double> &d : {std::vector<double>{1, 0}, {0, 1}, {1, 1}, {1, -1}}) {
            check(test::support(D, d) + test::support(*T, d) <= test::support(Z, d) + 1e-9,
                  b + ": the difference plus the subtrahend lies in the minuend");
        }
        check(test::close(test::support(D, {1.0, 0.0}), 0.5), b + ": the exact width in x");
    }
}

/// A set of another dimension is refused; a pair without an algorithm raises noops; the checks off
/// skip the dimension check.
void errors_and_their_switch() {
    const Interval I(vec({0.0, 0.0}), vec({1.0, 1.0})), I3(vec({0.0}), vec({1.0}));
    const Zonotope Z(vec({0.0, 0.0}), Tensor::from_data({1.0, 0.0, 0.0, 1.0}, {2, 2}));
    check(test::raises([&] { static_cast<const ContSet &>(I).mink_diff(I3); },
                       Error::dimension_mismatch),
          "dimensions 2 and 1");
    check(test::raises([&] { static_cast<const ContSet &>(Z).mink_diff(test::UnregisteredSet()); },
                       Error::noops),
          "a zonotope minus a custom set");
    check(
        test::raises([] { test::UnregisteredSet().mink_diff(Interval::origin(2)); }, Error::noops),
        "a custom minuend");
    ChecksScope off(false);
    check(static_cast<const ContSet &>(I).mink_diff(I).is<Interval>(), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(the_difference_of_any_pair);
    errors_and_their_switch();
    return test::finish("cont_set mink_diff");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
