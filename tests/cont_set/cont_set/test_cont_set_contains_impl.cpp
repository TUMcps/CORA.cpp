// test_cont_set_contains_impl - the unchecked containment of two sets (CORA's contains_)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/contains_.m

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

/// The unchecked form gives what the entry gives: a zonotope contains a small interval, not a far
/// one.
void contains_impl_agrees_with_the_entry(const std::string &b) {
    const Interval I(vec({-1.0, 0.0}), vec({1.0, 2.0})), J(vec({0.5, 1.0}), vec({3.0, 3.0})),
        K(vec({-0.25, 0.75}), vec({0.25, 1.25}));
    const Zonotope Z(vec({0.0, 1.0}), Tensor::from_data({0.5, 0.0, 0.0, 0.5}, {2, 2}));
    check(cora::sets::detail::contains_impl(Z, K, std::nullopt) &&
              !cora::sets::detail::contains_impl(Z, J, std::nullopt),
          b + ": a zonotope contains an interval");
    for (const ContSet *B : {static_cast<const ContSet *>(&J), static_cast<const ContSet *>(&K),
                             static_cast<const ContSet *>(&Z)}) {
        check(cora::sets::detail::contains_impl(Z, *B, std::nullopt) == contains(Z, *B),
              b + ": as the entry");
    }
}

/// A pair without an entry is noops; the entry checks the dimensions.
void a_pair_without_an_entry() {
    const Interval I(vec({0.0, 0.0}), vec({1.0, 1.0}));
    const Zonotope Z(vec({0.0, 0.0}), Tensor::from_data({1.0, 0.0, 0.0, 1.0}, {2, 2})),
        Z1(vec({0.0}), Tensor::from_data({1.0}, {1, 1}));
    check(test::raises(
              [&] { cora::sets::detail::contains_impl(test::UnregisteredSet(), I, std::nullopt); },
              Error::noops),
          "contains_: no pair");
    check(test::raises([&] { contains(Z1, I); }, Error::dimension_mismatch),
          "the entry checks the dimensions");
    ChecksScope off(false);
    check(cora::sets::detail::contains_impl(Z, I, std::nullopt), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(contains_impl_agrees_with_the_entry);
    a_pair_without_an_entry();
    return test::finish("cont_set contains_impl");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
