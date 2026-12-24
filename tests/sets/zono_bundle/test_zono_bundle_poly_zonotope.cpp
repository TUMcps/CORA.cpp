// test_zono_bundle_poly_zonotope - the polynomial zonotope of ZonoBundle

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/poly_zonotope/poly_zonotope_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-checked: two squares that overlap in [0, 1] x [-1, 1], an interval its two ends.
void known_values(const std::string &b) {
    const Zonotope left(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const Zonotope right(Tensor({1.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    // the four corners of the overlap, at the corners of the factors, and nothing outside it
    const PolyZonotope overlap = ZonoBundle({left, right}).poly_zonotope();
    const std::vector<int64_t> &ids = overlap.ids();
    const Interval box(Tensor({0.0, -1.0}), Tensor({1.0, 1.0}));
    int reached = 0;
    for (std::size_t bits = 0; bits < (std::size_t(1) << ids.size()); ++bits) {
        std::map<int64_t, double> alpha;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            alpha[ids[i]] = (bits >> i) % 2 == 0 ? -1.0 : 1.0;
        }
        const std::vector<double> x = test::point(overlap, alpha, {});
        const bool corner = (close(x[0], 0.0) || close(x[0], 1.0)) && close(std::abs(x[1]), 1.0);
        const int which = (x[0] > 0.5 ? 1 : 0) + (x[1] > 0.0 ? 2 : 0);
        reached |= corner ? 1 << which : 0;
    }
    check(reached == 15, b + ": the corners of the overlap of two squares");
    Rng rng(3);
    check(box.contains(test::sample(overlap, rng, 30), Tol(1e-9)).all(),
          b + ": inside the overlap");
    const PolyZonotope line{ZonoBundle({Zonotope(Tensor({2.0}), Tensor({{1.0}}))})};
    check(close(line.center(), {2.0}, 1e-12) && close(line.generators().abs(), {1.0}, 1e-12),
          b + ": the interval [1, 3]");
    // two members that do not meet
    const Zonotope far(Tensor({5.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    check(test::raises([&] { ZonoBundle({left, far}).poly_zonotope(); }, Error::empty_set),
          b + ": the empty set has none");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { known_values(b); });
    ChecksScope off(false);
    check(ZonoBundle({Zonotope(Tensor({2.0}), Tensor({{1.0}}))}).poly_zonotope().dim() == 1,
          "with the checks off");
    return test::finish("zono_bundle poly_zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
