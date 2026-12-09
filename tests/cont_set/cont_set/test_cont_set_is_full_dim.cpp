// test_cont_set_is_full_dim - ContSet::is_full_dim: whether a set has a nonempty interior

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "unregistered_set.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Intervals and zonotopes through the base class; tol relaxes the width test.
void full_dimension_of_any_set(const std::string &b) {
    const Interval box(vec({-1.0, 0.0}), vec({1.0, 2.0})), flat(vec({-1.0, 1.0}), vec({1.0, 1.0})),
        thin(vec({0.0}), vec({1e-4}));
    const Zonotope Z(vec({0.0, 0.0}), Tensor::from_data({1.0, 0.0, 0.0, 1.0}, {2, 2})),
        segment(vec({0.0, 0.0}), Tensor::from_data({1.0, 1.0}, {1, 2}));
    const ContSet &A = box, &B = flat, &D = Z, &E = segment, &T = thin;
    check(A.is_full_dim() && !B.is_full_dim(), b + ": intervals");
    check(D.is_full_dim() && !E.is_full_dim(), b + ": zonotopes");
    // a width of 1e-4 is zero for a loose tolerance only
    check(T.is_full_dim() && !T.is_full_dim(1e-3), b + ": tol relaxes the width test");
}

/// A negative tol is refused, a class without the query raises noops, and the checks off skip tol.
void errors_and_their_switch() {
    const Interval I(vec({0.0}), vec({1.0}));
    const ContSet &S = I;
    check(test::raises([&] { S.is_full_dim(-1.0); }, Error::wrong_value), "tol -1");
    check(test::raises([] { test::UnregisteredSet().is_full_dim(); }, Error::noops), "noops");
    ChecksScope off(false);
    check(S.is_full_dim(-1.0), "the checks off skip tol");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(full_dimension_of_any_set);
    errors_and_their_switch();
    return test::finish("cont_set is_full_dim");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
