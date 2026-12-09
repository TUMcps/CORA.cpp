// test_interval_is_intersecting - interval is_intersecting: whether two intervals meet

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contSet/@interval/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/registry.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void is_intersecting_compares_the_bounds(const std::string &b) {
    const Interval I(vec({0.0, 0.0}), vec({2.0, 2.0}));
    check(I.is_intersecting(Interval(vec({1.0, 1.0}), vec({3.0, 3.0}))).all(), b + ": overlapping");
    check(I.is_intersecting(Interval(vec({-1.0, -1.0}), vec({3.0, 3.0}))).all(),
          b + ": the second contains the first");
    check(I.is_intersecting(Interval(vec({-1.0, 0.5}), vec({1.0, 1.5}))).all(),
          b + ": the second starts first");
    check(I.is_intersecting(Interval(vec({2.0, 2.0}), vec({3.0, 3.0}))).all(), b + ": touching");
    const Interval apart(vec({2.5, 0.0}), vec({3.0, 1.0}));
    check(!I.is_intersecting(apart).all(), b + ": disjoint in one coordinate");
    check(!apart.is_intersecting(I).all(), b + ": symmetric");
    check(I.is_intersecting(apart, 0.6).all() && !I.is_intersecting(apart, 0.2).all(),
          b + ": tol bridges a gap");
    check(I.is_intersecting(Interval(vec({2.0 + 1e-9, 0.0}), vec({3.0, 1.0})), 1e-8).all(),
          b + ": a gap of 1e-9 within tol 1e-8 (CORA's default)");
    check(!I.is_intersecting(Interval(vec({2.0 + 1e-9, 0.0}), vec({3.0, 1.0})), 0.0).all(),
          b + ": tol 0 is strict");
    // an empty interval meets nothing
    check(!I.is_intersecting(Interval::empty(2)).all() &&
              !Interval::empty(2).is_intersecting(I).all(),
          b + ": an empty interval meets nothing");
}

void is_intersecting_with_points_and_batches(const std::string &b) {
    const Interval I(vec({0.0, 0.0}), vec({2.0, 2.0}));
    check(I.is_intersecting(vec({1.0, 2.0})).all() && !I.is_intersecting(vec({1.0, 2.5})).all(),
          b + ": a point is in the interval or not");
    check(I.is_intersecting(vec({1.0, 2.5}), 0.6).all(), b + ": a point within tol");
    const Interval far(vec({5.0, 5.0}), vec({6.0, 6.0}));
    check(Interval::stack({I, I}).is_intersecting(Interval::stack({I, I})).all() &&
              !Interval::stack({I, I}).is_intersecting(Interval::stack({I, far})).all(),
          b + ": a batch meets only if every member does");
    check(is_intersecting(I, far) == false && is_intersecting(I, I), b + ": the registry pair");
}

/// CORA tests the first max(rows, columns) entries of an interval matrix; every entry counts here.
void is_intersecting_looks_at_every_matrix_entry(const std::string &b) {
    const Interval A = Interval::matrix(Tensor::from_data({0, 0, 0, 0}, {2, 2}),
                                        Tensor::from_data({1, 1, 1, 1}, {2, 2}));
    const Interval B = Interval::matrix(Tensor::from_data({0, 5, 0, 5}, {2, 2}),
                                        Tensor::from_data({1, 6, 1, 6}, {2, 2}));
    check(!A.is_intersecting(B).all() && A.is_intersecting(A).all(),
          b + ": the second column is disjoint");
}

/// A wrong dimension, a negative tol and a point of the wrong shape are refused.
void checks_and_their_switch() {
    const Interval I(vec({0.0, 0.0}), vec({2.0, 2.0}));
    check(test::raises([&] { I.is_intersecting(Interval(vec({0.0}), vec({1.0}))).all(); },
                       Error::dimension_mismatch),
          "is_intersecting: dimensions 2 and 1");
    check(test::raises([&] { I.is_intersecting(I, -1.0).all(); }, Error::wrong_value),
          "is_intersecting: a negative tol");
    check(test::raises([&] { I.is_intersecting(vec({1.0})).all(); }, Error::dimension_mismatch),
          "is_intersecting: a point of one coordinate");
    ChecksScope off(false);
    check(I.is_intersecting(I).all(), "is_intersecting: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        is_intersecting_compares_the_bounds(b);
        is_intersecting_with_points_and_batches(b);
        is_intersecting_looks_at_every_matrix_entry(b);
    });
    checks_and_their_switch();
    return test::finish("interval is_intersecting");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
