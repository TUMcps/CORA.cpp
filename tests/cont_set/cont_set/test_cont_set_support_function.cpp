// test_cont_set_support_function - ContSet::support_function: the checked entry of every set class

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/supportFunc.m
// CORA: contSet/@contSet/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A direction of the wrong dimension is refused for every class; the checks off skip it.
void the_direction_is_checked() {
    const Zonotope Z = Zonotope(Tensor({1.0, 0.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}}));
    const Interval I = Interval(test::vec({0, -1}), test::vec({1, 1}));
    for (const ContSet *S : {static_cast<const ContSet *>(&Z), static_cast<const ContSet *>(&I)}) {
        check(test::raises([&] { S->support_function(test::vec({1, 0, 0})); },
                           Error::dimension_mismatch),
              S->class_name() + ": a direction of the wrong dimension");
        const double on = test::support(*S, {0, 1});
        ChecksScope off(false);
        check(test::close(test::support(*S, {0, 1}), on, 0), S->class_name() + ": the checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_direction_is_checked();
    return test::finish("cont_set support_function");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
