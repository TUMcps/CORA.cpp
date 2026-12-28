// test_interval_ellipsoid - Interval::ellipsoid: the ellipsoid of an interval

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann, Tobias Ladner
// CORA: contSet/@interval/ellipsoid.m
// PROPERTY: contSet/@interval/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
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

/// The center of the interval and n diag(r^2) for the radii r; a thin edge is widened to 5e-3.
void shape_matrix(const std::string &b) {
    const Interval I(vec({0.0, 0.0}), vec({2.0, 1.0}));
    const Ellipsoid E = I.ellipsoid();
    check(close(E.Q(), {2, 0, 0, 0.5}, 1e-14) && close(E.q(), {1, 0.5}, 0),
          b + ": n diag(rad^2) around the center");
    const Interval thin(vec({0.0, 0.0}), vec({2.0, 0.002}));
    check(close(thin.ellipsoid().Q(), {2, 0, 0, 2 * 5e-3 * 5e-3}, 1e-14),
          b + ": a thin edge is widened to 5e-3");
    check(Ellipsoid(I).isequal(E), b + ": the constructor forwards to the member");
}

/// Stated property: the ellipsoid of a random interval holds the interval.
void holds_a_random_box(const std::string &b) {
    cora::Rng rng(122);
    for (int trial = 0; trial < 10; ++trial) {
        const Interval I = Interval::generate_random(rng, 4);
        check(I.ellipsoid().contains(I), b + ": the ellipsoid holds the interval");
    }
}

/// The inner ellipsoid has the radii as semi-axes; flat edges count as no dimension.
void inner_and_flat(const std::string &b) {
    const Interval I(vec({0.0, 0.0, 0.0}), vec({2.0, 0.002, 0.0}));
    check(close(I.ellipsoid("inner").Q().diagonal(), {1, 1e-6, 0}, 1e-15), b + ": inner");
    check(close(I.ellipsoid().Q().diagonal(), {2, 2 * 5e-3 * 5e-3, 0}, 1e-15), b + ": a flat edge");
    check(close(Interval(vec({1.0}), vec({1.0})).ellipsoid().Q(), {0}, 0), b + ": a point");
}

/// A wrong method, an empty and an unbounded interval are refused; the checks off do not change a
/// valid call.
void checks_and_their_switch() {
    const Interval flat(vec({0.0, 0.0}), vec({1.0, 0.0}));
    check(test::raises([&] { flat.ellipsoid("middle"); }, Error::wrong_value), "ellipsoid: method");
    check(test::raises([] { Interval::empty(2).ellipsoid(); }, Error::empty_set),
          "ellipsoid: empty");
    const Interval I(vec({0.0, 1.0}), vec({2.0, 3.0}));
    const Ellipsoid on = I.ellipsoid();
    const double kInf = std::numeric_limits<double>::infinity();
    const Interval ray(vec({0.0, 1.0}), vec({kInf, 3.0}));
    check(test::raises([&] { ray.ellipsoid(); }, Error::wrong_value),
          "ellipsoid: an interval with an infinite bound has no center (#470)");
    ChecksScope off(false);
    check(I.ellipsoid().isequal(on), "ellipsoid: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        shape_matrix(b);
        holds_a_random_box(b);
        inner_and_flat(b);
    });
    checks_and_their_switch();
    return test::finish("interval ellipsoid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
