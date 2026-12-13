// test_cont_set_intersect - the intersection of two sets (CORA's and): a pair without an entry
//
// raises noops

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/and.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/registry.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"
#include "unregistered_set.h"

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A pair without an entry is noops, with the checks on and off; the dimensions are checked.
void an_unknown_pair_is_noops() {
    const Zonotope Z = Zonotope(Tensor({1.0, 0.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}})),
                   Z3 = Zonotope(Tensor({1.0, 0.0, 0.0}),
                                 Tensor({{0.5, 0.0, 0.0}, {0.0, 0.5, 0.0}}));
    const test::UnregisteredSet U;
    check(test::refuses([&] { intersect(Z, Z3); }, Error::dimension_mismatch, "ContSet.intersect"),
          "dimensions 2 and 3, named by the generic call");
    check(test::refuses([&] { plus(Z, Z3); }, Error::dimension_mismatch, "ContSet.plus"),
          "plus of dimensions 2 and 3, named by the generic call");
    check(test::raises([&] { intersect(Z, U); }, Error::noops), "zonotope and unregistered set");
    ChecksScope off(false);
    check(test::raises([&] { intersect(U, Z); }, Error::noops), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    an_unknown_pair_is_noops();
    return test::finish("cont_set intersect");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
