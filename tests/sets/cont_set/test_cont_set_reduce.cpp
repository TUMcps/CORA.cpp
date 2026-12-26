// test_cont_set_reduce - ContSet::reduce: an enclosure with fewer generators, in the class of the
//
// set

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       03-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"
#include "unregistered_set.h"

#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A zonotope of seven generators reduces to two (order 1 in two dimensions) and still contains
/// itself; an interval stays the same interval.
void reduce_keeps_the_class_and_encloses(const std::string &b) {
    Rng rng(5);
    const Zonotope Z = Zonotope::generate_random(rng, 2, std::nullopt, 7);
    const ContSet &S = Z;
    const Set R = S.reduce(1);
    check(R.is<Zonotope>() && R.as<Zonotope>().generators().matrix_transpose().shape().back() == 2,
          b + ": two generators remain");
    for (int k = 0; k < 6; ++k) {
        const std::vector<double> d = test::random_direction(rng, 2);
        check(test::support(R, d) >= test::support(Z, d) - 1e-12, b + ": the reduction encloses");
    }
    const Interval I(vec({-1.0, 0.0}), vec({1.0, 2.0}));
    const Set B = static_cast<const ContSet &>(I).reduce(3);
    check(B.is<Interval>() && test::close(B.as<Interval>().sup(), I.sup(), 0.0),
          b + ": an interval is its own reduction");
}

/// An order below 1 is refused; a class without reduce raises noops; the checks off skip the order.
void errors_and_their_switch() {
    const Interval I(vec({0.0}), vec({1.0}));
    const ContSet &S = I;
    check(test::raises([&] { S.reduce(0); }, Error::wrong_value) &&
              test::raises([&] { S.reduce(-1); }, Error::wrong_value),
          "an order below 1");
    check(test::raises([] { test::UnregisteredSet().reduce(1); }, Error::noops), "noops");
    // the order is refused before the class is asked
    check(test::raises([] { test::UnregisteredSet().reduce(0); }, Error::wrong_value),
          "order 0 of a class without reduce");
    ChecksScope off(false);
    check(S.reduce(0).is<Interval>(), "the checks off skip the order");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(reduce_keeps_the_class_and_encloses);
    errors_and_their_switch();
    return test::finish("cont_set reduce");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
