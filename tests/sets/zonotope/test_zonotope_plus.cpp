// test_zonotope_plus - zonotope plus: the Minkowski sum

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::random_direction;
using test::support;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void plus_is_the_minkowski_sum(const std::string &b) {
    cora::Rng rng(4);
    const int n = 3;
    const Zonotope A = Zonotope::generate_random(rng, n, std::nullopt, 3),
                   B = Zonotope::generate_random(rng, n, std::nullopt, 2);
    const Zonotope S = A.plus(B);
    check(S.generators().shape() == std::vector<int64_t>({5, n}), b + ": generators are joined");
    check(close(S.center(), A.center() + B.center()), b + ": centres add");
    for (int k = 0; k < 5; ++k) {
        const std::vector<double> d = random_direction(rng, n);
        check(close(support(S, d), support(A, d) + support(B, d), 1e-10), b + ": supports add");
    }
}

/// Sets of different dimensions are refused; with the checks off the sum is the same.
void checks_and_their_switch() {
    const Zonotope S = Zonotope(Tensor({1.0, 0.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}})),
                   S3 = Zonotope(Tensor({1.0, 0.0, 0.0}),
                                 Tensor({{0.5, 0.0, 0.0}, {0.0, 0.5, 0.0}}));
    check(test::raises([&] { S.plus(S3); }, Error::dimension_mismatch), "plus: dimensions 2 and 3");
    const Tensor on = S.plus(S).center();
    ChecksScope off(false);
    check(test::close(S.plus(S).center(), on, 0), "plus: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { plus_is_the_minkowski_sum(b); });
    // an interval plus a zonotope is the zonotope plus the interval, as a zonotope
    {
        const Interval I(Tensor::from_data({-1.0, 0.0}, {2}), Tensor::from_data({1.0, 2.0}, {2}));
        const Zonotope Z(Tensor::from_data({1.0, 1.0}, {2}), Tensor({{1.0, 0.0}, {0.0, 0.5}}));
        const Zonotope a = I + Z, b = Z.plus(I);
        check(a.isequal(b, 0.0), "interval + zonotope is zonotope + interval");
        check(test::close(a.center(), Tensor::from_data({1.0, 2.0}, {2}), 1e-15),
              "the center of the sum is the sum of the centers");
    }
    checks_and_their_switch();
    return test::finish("zonotope plus");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
