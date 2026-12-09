// test_interval_less - interval less: whether an interval lies strictly in another (CORA's lt)

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/lt.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void less_is_strict_containment(const std::string &b) {
    const Interval small(vec({0.0, 1.0}), vec({1.0, 2.0})), big(vec({-1.0, 0.0}), vec({3.0, 3.0}));
    check(small.less(big) && small < big, b + ": an interval strictly inside");
    // NOLINTNEXTLINE(misc-redundant-expression): the test: an interval is not less than itself
    check(!small.less(small) && !(small < small), b + ": not in itself");
    check(!small.less(Interval(vec({0.0, 0.0}), vec({3.0, 3.0}))),
          b + ": a shared lower bound is not strict");
    check(!small.less(Interval(vec({-1.0, 0.0}), vec({1.0, 3.0}))),
          b + ": a shared upper bound is not strict");
    check(Interval::stack({small, small}).less(Interval::stack({big, big})) &&
              !Interval::stack({small, small}).less(Interval::stack({big, small})),
          b + ": a batch needs every member");
}

/// Intervals of different dimension are refused; the checks off give the same.
void checks_and_their_switch() {
    const Interval I(vec({0.0, 1.0}), vec({1.0, 2.0}));
    check(
        test::raises([&] { I.less(Interval(vec({0.0}), vec({1.0}))); }, Error::dimension_mismatch),
        "less: dimensions 2 and 1");
    ChecksScope off(false);
    check(!I.less(I), "less: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(less_is_strict_containment);
    checks_and_their_switch();
    return test::finish("interval less");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
