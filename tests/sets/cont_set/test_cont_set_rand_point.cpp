// test_cont_set_rand_point - ContSet::rand_point: the number of points is checked

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@contSet/randPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A negative count is refused; the checks off draw the same points.
void the_count_is_checked() {
    const Interval I = Interval(test::vec({0, -1}), test::vec({1, 1}));
    const ContSet &S = I;
    cora::Rng rng(1), again(1);
    check(test::raises([&] { S.rand_point(-2, rng); }, Error::wrong_value), "N = -2");
    const Tensor on = S.rand_point(5, rng);
    ChecksScope off(false);
    check(test::close(S.rand_point(5, again), on, 0), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_count_is_checked();
    return test::finish("cont_set rand_point");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
