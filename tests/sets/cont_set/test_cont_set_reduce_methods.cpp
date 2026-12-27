// test_cont_set_reduce_methods - the reduction methods by name

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@zonotope/reduce.m
// CORA: contSet/@zonotope/private/priv_reduceAdaptive.m
// CORA: contSet/@conZonotope/reduce.m
// CORA: contSet/@zonoBundle/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Every method that a string calls.
const std::vector<std::string> kMethods = {
    "girard",       "combastel", "pca",   "methA",  "methB",          "methC",
    "methF",        "cluster",   "scott", "valero", "scale",          "scaleHausdorff",
    "redistribute", "minVolume", "VSF",   "TSF",    "shortestGenVol", "shortestGenTSF",
    "scalingDet",   "adaptive"};

/// Whether A holds B in random directions.
bool holds(const ContSet &A, const ContSet &B, Rng &rng) {
    for (int k = 0; k < 20; ++k) {
        const std::vector<double> d = test::random_direction(rng, int(A.dim()));
        if (test::support(B, d) > test::support(A, d) + 1e-6) {
            return false;
        }
    }
    return true;
}

/// A zonotope of the plane with seven generators.
Zonotope example() {
    return {vec({1.0, -1.0}), Tensor({{1.0, 0.0},
                                      {0.5, 0.8},
                                      {-0.3, 0.6},
                                      {0.2, 0.1},
                                      {0.05, -0.1},
                                      {0.0, 0.4},
                                      {0.7, 0.7}})};
}

/// Every method encloses, and leaves at most the generators of the order.
void zonotopes(const std::string &b) {
    Rng rng(1);
    const Zonotope Z = example();
    for (const std::string &method : kMethods) {
        const bool adaptive = method == "adaptive";
        const Zonotope R = Z.reduce(method, adaptive ? 0.2 : 1.0);
        check(holds(R, Z, rng), b + ": " + method + " encloses");
        check(adaptive || method == "redistribute" || method == "cluster" ||
                  R.nr_generators() <= 2 * 2,
              b + ": " + method + " reduces");
    }
    // the names lead to the functions
    check(test::close(Z.reduce("adaptive", 0.2).generators(), Z.reduce_adaptive(0.2).generators(),
                      0.0),
          b + ": adaptive is reduce_adaptive");
    check(test::close(Z.reduce("VSF", 1.5).generators(),
                      Z.reduce_min_sub("VSF", 1.5).first.generators(), 0.0),
          b + ": a fraction as the order");
    check(test::close(Z.reduce("girard", 2).generators(), Z.reduce(2).generators(), 0.0),
          b + ": girard by name");
}

/// The report of the adaptive reduction by hand: the two axis generators are boxed for free.
void adaptive_report(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {3.0, 3.0}, {0.0, 2.0}}));
    const AdaptiveReduction r = Z.reduce_adaptive_report(0.0);
    check(r.reduced == std::vector<int64_t>{0, 2} && r.error == 0.0, b + ": the free ones");
    check(r.zonotope.nr_generators() == 3, b + ": the other generator stays");
    const AdaptiveReduction all = Z.reduce_adaptive_report(10.0);
    check(all.reduced.size() == 3 && test::close(all.error, 6.0),
          b + ": the box of (3, 3), twice its smaller entry");
}

/// The lifted sets: constraints stay valid, every member of a bundle is reduced.
void lifted(const std::string &b) {
    Rng rng(2);
    const Zonotope Z = example();
    const ConZonotope cz(Z.center(), Z.generators(), Tensor({{1.0, 1.0, 0.0, 1.0, 0.0, 0.5, 0.0}}),
                         vec({0.5}));
    const ZonoBundle bundle({Z, Zonotope(vec({1.0, 0.0}), Z.generators() * 0.8)});
    for (const std::string &method : kMethods) {
        const double order = method == "adaptive" ? 0.1 : 2.0;
        check(holds(cz.reduce(order, method), cz, rng), b + ": conZonotope " + method);
        check(holds(bundle.reduce(order, method), bundle, rng), b + ": zonoBundle " + method);
    }
    // CORA reads the share of 'adaptive' as an order of at least 1 and boxes everything it can
    check(cz.reduce(1e-6, "adaptive").nr_generators() >= cz.nr_generators(),
          b + ": a small share reduces nothing");
    // the default is Girard's rule
    check(cz.reduce(2, "girard").generators().data() == cz.reduce(2).generators().data(),
          b + ": the default");
}

/// What a string cannot call, and wrong orders.
void refused() {
    const Zonotope Z = example();
    const ConZonotope cz(Z);
    using test::raises;
    check(raises([&] { Z.reduce("idx", 1); }, Error::wrong_value, "reduce_idx"), "idx");
    check(raises([&] { Z.reduce("methE", 1); }, Error::wrong_value, "reduce_meth_e"), "methE");
    for (const auto *name : {"constOpt", "sadraddini", "adaptive-penven"}) {
        check(raises([&] { Z.reduce(name, 1); }, Error::not_supported, name), name);
    }
    check(raises([&] { Z.reduce("other", 1); }, Error::wrong_value), "an unknown name");
    check(raises([&] { Z.reduce("pca", 1.5); }, Error::wrong_value), "a fraction for pca");
    check(raises([&] { cz.reduce(1.5); }, Error::wrong_value), "a fraction for a conZonotope");
    check(raises([&] { cz.reduce(1, "other"); }, Error::wrong_value), "conZonotope: unknown name");
    check(raises([&] { ZonoBundle::from(Z).reduce(1, "other"); }, Error::wrong_value),
          "zonoBundle: unknown name");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        zonotopes(b);
        adaptive_report(b);
        lifted(b);
    });
    refused();
    return test::finish("cont_set reduce methods");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
