// test_cont_set_center - ContSet::center and ContSet::dim: the center and the dimension of any set

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Mark Wetzlinger
// CORA: contSet/@contSet/center.m
// CORA: contSet/@contSet/dim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "unregistered_set.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The center and the dimension through the base class, for an interval, a zonotope and a batch.
void center_and_dim_of_any_set(const std::string &b) {
    const Interval I(vec({-1.0, 0.0, 2.0}), vec({1.0, 2.0, 4.0}));
    const Zonotope Z(vec({1.0, 0.0}), Tensor::from_data({0.5, 0.0, 0.0, 0.5}, {2, 2}));
    const ContSet &A = I, &B = Z;
    check(test::close(A.center(), {0.0, 1.0, 3.0}), b + ": the center of an interval");
    check(A.dim() == 3 && B.dim() == 2, b + ": the dimensions");
    check(test::close(B.center(), {1.0, 0.0}), b + ": the center of a zonotope");
    const Interval batch = Interval::stack({I, I});
    const ContSet &C = batch;
    check(C.center().shape() == std::vector<int64_t>({2, 3}) && C.dim() == 3,
          b + ": a batch has a center per member");
    check(test::UnregisteredSet().dim() == 2, b + ": the dimension of a custom set");
}

/// Neither has an input to refuse; the checks off change nothing.
void checks_and_their_switch() {
    const Interval I(vec({-1.0}), vec({1.0}));
    ChecksScope off(false);
    check(test::close(static_cast<const ContSet &>(I).center(), {0.0}), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(center_and_dim_of_any_set);
    checks_and_their_switch();
    return test::finish("cont_set center");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
