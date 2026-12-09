// test_interval_polytope - Interval::polytope: the polytope of an interval

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/polytope.m
// PROPERTY: contSet/@interval/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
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

/// The rows are x <= sup above -x <= -inf; a side without a bound gives no row.
void the_halfspaces(const std::string &b) {
    const Interval I(vec({0.0, 1.0}), vec({2.0, 3.0}));
    const Polytope P = I.polytope();
    check(close(P.A(), {1, 0, 0, 1, -1, 0, 0, -1}, 0) && close(P.b(), {2, 3, 0, -1}, 0),
          b + ": the rows [I; -I] and the offsets [sup; -inf]");
    check(Polytope(I).isequal(P), b + ": the constructor forwards to the member");
    const double inf = std::numeric_limits<double>::infinity();
    const Interval half(vec({0.0, -inf}), vec({inf, 3.0}));
    check(close(half.polytope().A(), {0, 1, -1, 0}, 0) && close(half.polytope().b(), {3, 0}, 0),
          b + ": the rows of an infinite offset are dropped");
}

/// Stated property: the polytope of a random interval holds the interval and its points.
void holds_a_random_box(const std::string &b) {
    cora::Rng rng(123);
    for (int trial = 0; trial < 10; ++trial) {
        const Interval I = Interval::generate_random(rng, 4);
        const Polytope P = I.polytope();
        check(P.contains(I) && P.contains(I.rand_point(20, rng)).all(),
              b + ": the polytope holds the interval");
    }
}

/// The empty interval is the empty polytope and an interval matrix is refused; with the checks off
/// a valid call is the same.
void checks_and_their_switch() {
    check(Interval::empty(2).polytope().V().shape() == Shape{0, 2}, "polytope: the empty interval");
    const Tensor lo = Tensor::from_data({1, 2, 3, 4}, {2, 2});
    check(test::raises([&] { Interval::matrix(lo, lo + 1.0).polytope(); }, Error::wrong_value),
          "polytope: a matrix");
    const Interval I(vec({0.0, 1.0}), vec({2.0, 3.0}));
    const Polytope on = I.polytope();
    ChecksScope off(false);
    check(I.polytope().isequal(on), "polytope: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_halfspaces(b);
        holds_a_random_box(b);
    });
    checks_and_their_switch();
    return test::finish("interval polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
