// test_lean_zonotope_minnorm - the distance from the center to the boundary against CORALean
//
// Bit for bit: the value of Zonotope::minnorm is the oracle's zonotope.minnorm, the least offset
// sum |a'G| / |a| over the cross products a of n - 1 generators (minnorm_le, minnorm_ball). The
// zonotopes have dimension 1 to 4, as many generators as dimensions and more, a zero generator and
// a parallel one. The point on the boundary is not the oracle's; it is checked to lie at that
// distance.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/minnorm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The distance of Z against the oracle's, and the distance of the point.
void aux_check(const Zonotope &Z, const std::string &what) {
    const auto [value, x] = Z.minnorm();
    const std::optional<double> theirs = lean::Zonotope(Z).minnorm();
    test::check(theirs.has_value(), what + ": the oracle has a facet");
    if (theirs) {
        oracle::check(what, value, Tensor::like(value, {*theirs}, {}));
    }
    const double distance = (x - Z.center()).square().sum().sqrt().item();
    test::check(std::abs(distance - value.item()) <= 1e-9 * (1 + value.item()),
                what + ": the point lies at the distance");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonotope.minnorm", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 3, 4}) {
            for (const int64_t extra : {0, 1, 3}) {
                const Zonotope Z = rnd.zonotope(n, n + extra);
                const std::string what =
                    "minnorm " + std::to_string(n) + "x" + std::to_string(n + extra);
                aux_check(Z, what);
                // a zero generator, and a generator parallel to the first
                const Tensor &G = Z.generators();
                aux_check(Zonotope(Z.center(), Tensor::concat({G, G.zeros_like({1, n})}, 0)),
                          what + ", zero generator");
                aux_check(Zonotope(Z.center(), Tensor::concat({G, G.slice(0, 0, 1) * 2.0}, 0)),
                          what + ", parallel generators");
            }
        }
    });
    return test::finish("lean zonotope minnorm");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
