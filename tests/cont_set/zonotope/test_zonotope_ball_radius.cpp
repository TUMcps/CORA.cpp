// test_zonotope_ball_radius - zonotope ball_radius: a bound on the distance from the center

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/radius.m
// PROPERTY: contSet/@zonotope/radius.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA's unit test: G = [1 3; 2 1] has the interval radius (4, 3), whose norm is 5 (the sum of the
/// generator lengths, 5.4, is larger); a point has radius 0; a batch gives one per member.
void radius_known(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 2.0}, {3.0, 1.0}}));
    check(close(Z.ball_radius(), std::vector<double>{5}, 1e-14),
          b + ": the interval radius (4, 3) has norm 5");
    check(Z.ball_radius().shape() == std::vector<int64_t>({}), b + ": a number ()");
    check(close(Zonotope::origin(3).ball_radius(), std::vector<double>{0}, 0), b + ": a point");
    const Zonotope axis(vec({1.0, 1.0}), Tensor({{3.0, 4.0}}));
    check(close(axis.ball_radius(), std::vector<double>{5}, 1e-14), b + ": one generator (3, 4)");
    const Tensor batch = Zonotope::stack({Z, axis}).ball_radius();
    check(batch.shape() == std::vector<int64_t>({2}) &&
              close(batch, std::vector<double>{5, 5}, 1e-14),
          b + ": a batch");
}

/// Stated property: every point of the set is within radius of the center, and the radius never
/// exceeds the sum of the generator lengths.
void radius_bounds_the_set(const std::string &b) {
    cora::Rng rng(31);
    for (const auto &[n, m] : {std::pair{2, 3}, {4, 6}, {3, 1}}) {
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, m);
        const double r = Z.ball_radius().item();
        check(r <= Z.generator_length().sum().item() + 1e-12,
              b + ": at most the sum of the lengths");
        const Tensor points = Z.rand_point(200, rng, "extreme") - Z.center();
        const Tensor distance = points.vector_norm(Tensor::Norm::two, -1);
        check(distance.max().item() <= r + 1e-12, b + ": a point beyond the radius");
    }
}

/// With the checks off the result is the same.
void checks_switch() {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 2.0}, {3.0, 1.0}}));
    ChecksScope off(false);
    check(close(Z.ball_radius(), std::vector<double>{5}, 1e-14), "radius: checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        radius_known(b);
        radius_bounds_the_set(b);
    });
    checks_switch();
    return test::finish("zonotope radius");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
