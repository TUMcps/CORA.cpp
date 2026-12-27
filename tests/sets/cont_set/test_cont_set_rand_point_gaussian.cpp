// test_cont_set_rand_point_gaussian - normally distributed random points inside a set

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Maximilian Perschl
// CORA: contSet/@contSet/randPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Normal draws lie in the set; a small probability spreads them, a high one draws them together.
void gaussian(const std::string &b) {
    const Zonotope Z(vec({3.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 0.5}, {0.2, 0.2}}));
    for (const Set &S : {Set(Z), Set(Z.interval()), Set(Ellipsoid(vec({3.0, 0.0}), Tensor::eye(2))),
                         Set(Polytope(Z))}) {
        Rng rng(5), again(5);
        const Tensor P = S->rand_point(200, "gaussian", rng);
        check(P.size(0) == 200 && S->contains(P, "exact", 1e-9).all(),
              b + ": gaussian " + S.class_name());
        check(test::close(P.mean(0), {3.0, 0.0}, 0.25), b + ": the mean, " + S.class_name());
        check(S->rand_point_gaussian(200, 0.7, again).data() == P.data(), b + ": the default 0.7");
        const Tensor tight = S->rand_point_gaussian(200, 0.999, again);
        check((tight - tight.mean(0)).square().sum().item() < (P - P.mean(0)).square().sum().item(),
              b + ": a higher probability");
    }
}


/// Wrong probabilities, numbers and sets; the checks off.
void refused() {
    using test::raises;
    const Zonotope Z(vec({0.0, 0.0}), Tensor::eye(2));
    check(raises([&] { Z.rand_point_gaussian(2, 1.0); }, Error::wrong_value), "probability 1");
    check(raises([&] { Z.rand_point_gaussian(-1); }, Error::wrong_value), "a negative number");
    check(raises([&] { PolyZonotope(Z).rand_point_gaussian(1); }, Error::not_supported),
          "gaussian of a polynomial zonotope");
    ChecksScope off(false);
    check(Z.rand_point_gaussian(3).size(0) == 3, "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { gaussian(b); });
    refused();
    return test::finish("cont_set rand_point gaussian");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
