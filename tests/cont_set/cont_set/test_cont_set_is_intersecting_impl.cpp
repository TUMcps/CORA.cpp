// test_cont_set_is_intersecting_impl - the unchecked intersection test (CORA's isIntersecting_)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/registry.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "unregistered_set.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The unchecked form gives what the entry gives, for the class pairs of the table.
void is_intersecting_impl_agrees_with_the_entry(const std::string &b) {
    const Interval I(vec({-1.0, 0.0}), vec({1.0, 2.0})), J(vec({0.5, 1.0}), vec({3.0, 3.0})),
        K(vec({-0.25, 0.75}), vec({0.25, 1.25}));
    const Zonotope Z(vec({0.0, 1.0}), Tensor::from_data({0.5, 0.0, 0.0, 0.5}, {2, 2}));
    for (const ContSet *A : {static_cast<const ContSet *>(&I), static_cast<const ContSet *>(&Z)}) {
        for (const ContSet *B : {static_cast<const ContSet *>(&J), static_cast<const ContSet *>(&K),
                                 static_cast<const ContSet *>(&Z)}) {
            check(cora::sets::detail::is_intersecting_impl(*A, *B, std::nullopt) ==
                      is_intersecting(*A, *B),
                  b + ": as the entry");
        }
    }
    check(cora::sets::detail::is_intersecting_impl(I, J, std::nullopt) &&
              cora::sets::detail::is_intersecting_impl(I, K, std::nullopt),
          b + ": the intervals meet");
    const Interval far(vec({5.0, 5.0}), vec({6.0, 6.0}));
    check(!cora::sets::detail::is_intersecting_impl(I, far, std::nullopt),
          b + ": far intervals do not");
}

/// A pair without an entry is noops; the entry checks the dimensions.
void a_pair_without_an_entry() {
    const Interval I(vec({0.0, 0.0}), vec({1.0, 1.0})), I1(vec({0.0}), vec({1.0}));
    check(test::raises(
              [&] {
                  cora::sets::detail::is_intersecting_impl(test::UnregisteredSet(), I,
                                                           std::nullopt);
              },
              Error::noops),
          "isIntersecting_: no pair");
    check(test::raises([&] { is_intersecting(I, I1); }, Error::dimension_mismatch),
          "the entry checks the dimensions");
    ChecksScope off(false);
    check(cora::sets::detail::is_intersecting_impl(I, I, std::nullopt), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(is_intersecting_impl_agrees_with_the_entry);
    a_pair_without_an_entry();
    return test::finish("cont_set is_intersecting_impl");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
