// test_zonotope_current_reduction_scope - the reduction of a block, and what a run says of it
//
// See also: cora/sets/zonotope/reduction_scope.h, tests/python/test_reduction_scope.py

// Authors:       Claude Opus 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/reduction_scope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A zonotope of dimension 2 with five generators.
Zonotope aux_zonotope() {
    return {Tensor({1.0, -1.0}),
            Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.5, 0.5}, {0.3, -0.2}, {-0.1, 0.4}})};
}

/// The scope serves the reductions in it, and end_of_run says so once.
void served() {
    const Zonotope Z = aux_zonotope();
    const auto usual = Z.reduce(2).generators().data();
    check(end_of_run().keeps_proof, "without a scope a proof holds");
    {
        const ReductionScope scope("box", [](const Zonotope &S, int) {
            return S.reduce(2).interval().zonotope(); // the scope is off in here
        });
        check(current_reduction_scope() == &scope && scope.own(), "the scope is in force");
        check(Z.reduce(2).nr_generators() == 2, "the own reduction runs");
        const ReductionTrust trust = end_of_run();
        check(!trust.keeps_proof && trust.trusted == "box", "the run rests on it");
        check(end_of_run().keeps_proof, "a run that it did not serve keeps its proof");
    }
    check(current_reduction_scope() == nullptr && Z.reduce(2).generators().data() == usual,
          "after the scope all is as before");
}

/// A method of the library by name: girard is the default with its proofs, another one has none.
void by_name() {
    const Zonotope Z = aux_zonotope();
    const auto usual = Z.reduce(2).generators().data();
    const ReductionScope scope("pca");
    check(!scope.own() && Z.reduce(2).generators().data() != usual, "pca runs in its scope");
    const ReductionTrust trust = end_of_run();
    check(!trust.keeps_proof && trust.trusted.empty(), "a library method needs no trust");
    {
        const ReductionScope usual_again("girard");
        check(current_reduction_scope() == nullptr && Z.reduce(2).generators().data() == usual,
              "girard is the default, also within another scope");
    }
    // what is no reduction to an order is refused, and leaves the scope as it was
    check(test::raises([] { const ReductionScope bad("adaptive"); }, Error::wrong_value) &&
              test::raises([] { const ReductionScope bad("girad"); }, Error::wrong_value) &&
              test::raises([] { const ReductionScope bad("empty", {}); }, Error::wrong_value),
          "no reduction to an order is refused");
    check(current_reduction_scope() == &scope, "a refused scope changes nothing");
    // the same with the checks of the inputs off
    const ChecksScope off(false);
    check(test::raises([] { const ReductionScope bad("girad"); }, Error::wrong_value),
          "an unknown name is refused with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    served();
    by_name();
    return test::finish("zonotope current_reduction_scope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
