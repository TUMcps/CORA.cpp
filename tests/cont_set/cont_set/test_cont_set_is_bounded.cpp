// test_cont_set_is_bounded - ContSet::is_bounded: whether a set is bounded

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "unregistered_set.h"

#include <limits>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// Intervals and zonotopes through the base class, and a batch.
void bounded_or_not(const std::string &b) {
    const Interval box(vec({-1.0, 0.0}), vec({1.0, 2.0})), ray(vec({-1.0, 0.0}), vec({kInf, 2.0}));
    const Zonotope Z(vec({0.0, 0.0}), Tensor::from_data({1.0, 0.0, 0.0, 1.0}, {2, 2}));
    const ContSet &A = box, &C = ray, &D = Z;
    check(A.is_bounded() && !C.is_bounded() && D.is_bounded(), b + ": bounded or not");
    check(Interval::stack({box, box}).is_bounded().all() &&
              !Interval::stack({box, ray}).is_bounded().all(),
          b + ": a batch is bounded only if every member is");
}

/// A class without the query raises noops, and the checks off change nothing.
void noops_and_the_switch() {
    check(test::raises([] { test::UnregisteredSet().is_bounded(); }, Error::noops), "noops");
    const Interval I(vec({0.0}), vec({1.0}));
    ChecksScope off(false);
    check(static_cast<const ContSet &>(I).is_bounded(), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(bounded_or_not);
    noops_and_the_switch();
    return test::finish("cont_set is_bounded");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
