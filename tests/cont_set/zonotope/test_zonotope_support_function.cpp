// test_zonotope_support_function - zonotope support_function: the closed form against the best
//
// corner of the generator cube

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   06-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <algorithm>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::random_direction;
using test::support;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// `max_b dᵀ(c + G b)` over the corners `b ∈ {-1, 1}^m`, on the host.
double brute_support(const Zonotope &Z, const std::vector<double> &d) {
    const int n = static_cast<int>(Z.dim());
    const std::vector<double> c = Z.center().data(), G = Z.generators().data();
    const int m = static_cast<int>(G.size()) / n;
    double best = -1e300;
    for (int corner = 0; corner < (1 << m); ++corner) {
        double value = 0.0;
        for (int i = 0; i < n; ++i) {
            double x = c[i];
            for (int j = 0; j < m; ++j) {
                x += G[j * n + i] * ((corner >> j & 1) ? 1.0 : -1.0);
            }
            value += d[i] * x;
        }
        best = std::max(best, value);
    }
    return best;
}

void support_function_matches_brute_force(const std::string &b) {
    cora::Rng rng(1);
    for (const auto &[n, m] : {std::pair{1, 2}, {2, 3}, {3, 5}, {4, 6}}) {
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, m);
        // support function against brute force
        for (int i = 0; i < 5; ++i) {
            const std::vector<double> d = random_direction(rng, n);
            check(close(support(Z, d), brute_support(Z, d), 1e-10),
                  b + ": support_function at " + std::to_string(n) + "x" + std::to_string(m));
        }
    }
}

/// A direction of the wrong dimension is refused; with the checks off the value is the same.
void checks_and_their_switch() {
    const Zonotope Z = Zonotope(Tensor({1.0, 0.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}}));
    check(
        test::raises([&] { Z.support_function(test::vec({1, 0, 0})); }, Error::dimension_mismatch),
        "support_function: a direction of the wrong dimension");
    const double on = support(Z, {1, 0});
    ChecksScope off(false);
    check(test::close(support(Z, {1, 0}), on, 0), "support_function: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { support_function_matches_brute_force(b); });
    checks_and_their_switch();
    return test::finish("zonotope support_function");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
