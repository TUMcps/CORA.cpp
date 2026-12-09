// test_fullspace_isequal - fullspace isequal: whether a set is the whole space

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <limits>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

void isequal_recognizes_the_whole_space(const std::string &b) {
    const Fullspace F(2);
    check(F.isequal(Fullspace(2)) && !F.isequal(Fullspace(3)), b + ": another fullspace");
    check(F.isequal(Interval::unbounded(2)), b + ": the unbounded interval");
    check(!F.isequal(Interval(vec({-kInf, 0.0}), vec({kInf, kInf}))), b + ": one finite bound");
    check(!F.isequal(Interval(vec({-1e300, -1e300}), vec({1e300, 1e300}))), b + ": huge");
    check(!F.isequal(Interval::empty(2)), b + ": the empty interval (CORA says true)");
    check(!F.isequal(Interval::unbounded(3)), b + ": another dimension");
    check(!F.isequal(Zonotope(vec({0.0, 0.0}), Tensor::from_data({1, 0, 0, 1}, {2, 2}))),
          b + ": a zonotope");
    check(!F.isequal(Interval(vec({0.0, 0.0}), vec({0.0, 0.0}))), b + ": a point");
    check(F.isequal(Fullspace(2), 0.0) && F.isequal(Fullspace(2), 1.0), b + ": any tol");
}

/// A negative tol is refused; the checks off give the same answer.
void checks_and_their_switch() {
    const Fullspace F(2);
    check(test::raises([&] { F.isequal(F, -1.0); }, Error::wrong_value), "isequal: negative tol");
    ChecksScope off(false);
    check(F.isequal(F), "isequal: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(isequal_recognizes_the_whole_space);
    checks_and_their_switch();
    return test::finish("fullspace isequal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
