// test_interval_capsule - Interval::capsule: the capsule of an interval

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/capsule.m
// PROPERTY: contSet/@interval/capsule.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <limits>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The segment runs along the widest edge and the ball covers the others.
void along_the_widest_edge(const std::string &b) {
    const Interval I(vec({-1.0, 0.0}), vec({3.0, 1.0}));
    const Capsule C = I.capsule();
    check(close(C.c(), {1, 0.5}, 0) && close(C.generator(), {2, 0}, 0) && close(C.r(), {0.5}, 0),
          b + ": the center, the widest half-width and the norm of the others");
    check(C.contains(I) && Capsule(I).isequal(C),
          b + ": the capsule holds the interval, as the constructor");
}

/// Stated property: the capsule of a random interval holds the interval.
void holds_a_random_box(const std::string &b) {
    cora::Rng rng(121);
    for (int trial = 0; trial < 10; ++trial) {
        const Interval I = Interval::generate_random(rng, 4);
        check(I.capsule().contains(I), b + ": the capsule holds the interval");
    }
}

/// An empty interval and an interval matrix are refused; with the checks off a valid call is the
/// same.
void checks_and_their_switch() {
    check(test::raises([] { Interval::empty(2).capsule(); }, Error::empty_set), "capsule: empty");
    const Tensor lo = Tensor::from_data({1, 2, 3, 4}, {2, 2});
    check(test::raises([&] { Interval::matrix(lo, lo + 1.0).capsule(); }, Error::not_supported),
          "capsule: a matrix");
    const Interval I(vec({0.0, 1.0}), vec({2.0, 3.0}));
    const Capsule on = I.capsule();
    const double kInf = std::numeric_limits<double>::infinity();
    const Interval ray(vec({0.0, 1.0}), vec({kInf, 3.0}));
    check(test::raises([&] { ray.capsule(); }, Error::wrong_value),
          "capsule: an interval with an infinite bound has no center (#470)");
    ChecksScope off(false);
    check(I.capsule().isequal(on), "capsule: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        along_the_widest_edge(b);
        holds_a_random_box(b);
    });
    checks_and_their_switch();
    return test::finish("interval capsule");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
