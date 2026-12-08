// test_capsule_ball_radius - Capsule ball_radius: |g| + r

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/radius.m
// PROPERTY: contSet/@capsule/radius.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "capsule_testing.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: |g| + r, for a batch, and the lengths against a brute-force bound.
void radius_known(const std::string &b) {
    const Capsule C(vec({1.0, 2.0}), vec({3.0, 4.0}), 0.5);
    check(close(C.ball_radius(), {5.5}, 1e-14), b + ": |(3, 4)| + 0.5");
    check(close(Capsule(vec({1.0})).ball_radius(), {0.0}, 0), b + ": a point");
    const Tensor c = Tensor::zeros({2, 2});
    const Capsule batch(c, Tensor::from_data({3, 4, 0, 1}, {2, 2}),
                        Tensor::from_data({0.5, 0.25}, {2}));
    check(close(batch.ball_radius(), {5.5, 1.25}, 1e-14), b + ": a batch");
}

/// Stated property: every point of the capsule is within the radius of the center.
void radius_property(const std::string &b) {
    Rng rng(41);
    for (int k = 0; k < 5; ++k) {
        const Capsule C = test::random_capsule(rng, 3);
        const Tensor P = test::sample_points(C, rng, 40) - C.c();
        const double far = P.square().sum(-1).sqrt().max().item();
        check(far <= C.ball_radius().item() + 1e-12,
              b + ": the points lie in the ball of radius()");
    }
}

/// The checks of the entry have nothing to refuse: the call works with them off too.
void checks_and_their_switch() {
    const Capsule C(vec({1.0, 2.0}), vec({3.0, 4.0}), 0.5);
    const Tensor on = C.ball_radius();
    ChecksScope off(false);
    check(close(C.ball_radius(), on, 0), "radius: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        radius_known(b);
        radius_property(b);
    });
    checks_and_their_switch();
    return test::finish("capsule radius");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
