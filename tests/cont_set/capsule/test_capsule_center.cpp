// test_capsule_center - Capsule center: the middle of the axis

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "capsule_testing.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The center is the stored c, for a segment, a ball and a batch; the empty capsule has none.
void center_known(const std::string &b) {
    const Capsule C(vec({1.0, 2.0}), vec({3.0, 4.0}), 0.5);
    check(close(C.center(), {1, 2}, 0), b + ": the stored center");
    check(close(Capsule(vec({5.0})).center(), {5}, 0), b + ": a point is its own center");
    check(Capsule::empty(2).center().shape() == Shape{2} &&
              std::isnan(Capsule::empty(2).center().data()[0]),
          b + ": empty: NaN, as the empty interval");
    const Tensor c = Tensor::from_data({1, 2, 3, 4}, {2, 2});
    check(close(Capsule(c, c, 0.1).center(), c, 0), b + ": a batch gives the stored centers");
    check(Capsule(vec({1.0, 2.0})).center().shape() == Shape{2}, b + ": a vector");
}

/// The center is a point of the capsule: random capsules contain their centers.
void center_property(const std::string &b) {
    Rng rng(11);
    for (int k = 0; k < 8; ++k) {
        const Capsule C = test::random_capsule(rng, 3);
        check(C.contains(C.center()), b + ": the center is in the capsule");
    }
}

/// With the checks off a valid call gives the same center.
void checks_and_their_switch() {
    const Capsule C(vec({1.0, 2.0}), vec({3.0, 4.0}), 0.5);
    const Tensor on = C.center();
    ChecksScope off(false);
    check(close(C.center(), on, 0), "center: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        center_known(b);
        center_property(b);
    });
    checks_and_their_switch();
    return test::finish("capsule center");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
