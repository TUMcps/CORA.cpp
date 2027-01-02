// test_zono_bundle_reduce - ZonoBundle::reduce: every member with fewer generators

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/reduce.m
// PROPERTY: contSet/@zonoBundle/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"
#include "zono_bundle_testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The members have at most order * n generators, and the bundle stays an enclosure.
void reduce_property(const std::string &b) {
    Rng rng(65);
    Tensor common;
    const ZonoBundle zono_bundle = test::random_zono_bundle(rng, 2, 3, 7, &common);
    const ZonoBundle R = zono_bundle.reduce(2);
    bool few = R.parallel_sets() == zono_bundle.parallel_sets();
    for (const Zonotope &Z : R.zonotopes()) {
        few = few && Z.nr_generators() <= 4;
    }
    check(few, b + ": at most order * n generators per member");
    check(R.contains(test::bundle_points(zono_bundle, rng, 15, common)).all(),
          b + ": the points are inside");
    check(Set(zono_bundle)->reduce(1).as<ZonoBundle>().zonotopes()[0].nr_generators() <= 2,
          b + ": through the interface");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(reduce_property);
    const ZonoBundle zono_bundle = test::two_zonotopes();
    check(test::raises([&] { zono_bundle.reduce(0); }, Error::wrong_value), "reduce: the order 0");
    check(test::raises([&] { zono_bundle.reduce(1, "adaptive-penven"); }, Error::not_supported),
          "reduce: another method");
    ChecksScope off(false);
    check(zono_bundle.reduce(1).parallel_sets() == 2, "reduce: the same with the checks off");
    return test::finish("zono_bundle reduce");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
