// test_capsule_rand_point - Capsule rand_point: points of the capsule, or of its boundary

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/randPoint_.m
// PROPERTY: contSet/@capsule/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "capsule_testing.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Stated property: standard points lie in the capsule; extreme points lie on its boundary.
void rand_point_property(const std::string &b) {
    Rng rng(61);
    for (int k = 0; k < 4; ++k) {
        const Capsule C = test::random_capsule(rng, 3);
        check(C.contains(C.rand_point(30, rng)).all(), b + ": standard points are inside");
        const Tensor P = C.rand_point(20, "extreme", rng);
        check(P.shape() == Shape({20, 3}) && C.contains(P).all(),
              b + ": extreme points are inside");
        bool boundary = true;
        const std::vector<double> x = P.data();
        for (int j = 0; j < 20; ++j) {
            boundary =
                boundary && close(test::axis_distance(C, {x[3 * j], x[3 * j + 1], x[3 * j + 2]}),
                                  C.r().item(), 1e-5);
        }
        check(boundary, b + ": extreme points are at the radius from the axis");
    }
    const Capsule batch(Tensor::zeros({2, 3}), Tensor::ones({2, 3}),
                        Tensor::from_data({0.5, 1.0}, {2}));
    check(batch.rand_point(5, rng).shape() == Shape({2, 5, 3}), b + ": a batch");
}

/// An unknown type, a negative number and the empty capsule are refused; checks off works.
void checks_and_their_switch() {
    Rng rng(3);
    const Capsule C(vec({1.0, 2.0}), vec({3.0, 4.0}), 0.5);
    check(test::raises([&] { C.rand_point(3, "gaussian", rng); }, Error::no_specific_alg),
          "rand_point: type");
    check(test::raises([&] { C.rand_point(-1, rng); }, Error::wrong_value), "rand_point: N");
    check(test::raises([&] { Capsule::empty(2).rand_point(1, rng); }, Error::empty_set),
          "rand_point: empty");
    // without a generator the points are those of a fresh Rng(kSeed)
    Rng fresh(kSeed);
    check(close(C.rand_point(3, "standard"), C.rand_point(3, "standard", fresh), 0),
          "rand_point: a fresh generator");
    check(test::raises([&] { C.rand_point(-1, "standard", fresh); }, Error::wrong_value),
          "rand_point: a negative number with a type");
    ChecksScope off(false);
    check(C.rand_point(2, rng).shape() == Shape({2, 2}), "rand_point: works with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { rand_point_property(b); });
    checks_and_their_switch();
    return test::finish("capsule rand_point");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
