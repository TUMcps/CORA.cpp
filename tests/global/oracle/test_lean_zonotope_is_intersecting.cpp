// test_lean_zonotope_is_intersecting - the exact intersection test of zonotopes against CORALean
//
// Zonotope::is_intersecting (method "exact") against zonotope.isIntersectingExact: with the norm
// and the two directions that the linear programs suggest (priv_overlap_certificate), the oracle's
// answer is CORA.cpp's, which says false only if a direction separates the sets
// (Zonotope.separates), in directed rounding. Sets apart by 0, a little and much, and boxes that
// touch.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "sets/zonotope/private/priv.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using cora::Tensor;
using cora::sets::Zonotope;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Compares the public answer with the oracle's at the solver's suggestions; whether it is false.
bool aux_compare(const std::string &what, const Zonotope &Z, const Zonotope &S, double tol) {
    const bool mine = Z.is_intersecting(S, "exact", tol);
    const cora::sets::PrivOverlap c = cora::sets::priv_overlap_certificate(Z, S, tol);
    const auto direction = [&](const std::vector<double> &y) {
        const std::vector<double> v =
            y.empty() ? std::vector<double>(std::size_t(Z.dim()), 0.0) : y;
        return Tensor::from_data(v, {Z.dim(), 1});
    };
    const bool theirs = cora::lean::Zonotope(Z).is_intersecting_exact(
        cora::lean::Zonotope(S), tol, c.norm, direction(c.y1), direction(c.y2));
    test::check(theirs == mine, what + ": the oracle's answer");
    return !mine;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonotope.isIntersectingExact", [](oracle::Random &rnd) {
        // the certificate rounds its sums outward: the oracle's binary64
        const cora::lean::DTypeScope binary64("binary64");
        int apart = 0;
        for (int64_t n = 1; n <= 5; ++n) {
            for (const double shift : {0.0, 4.0, 40.0}) {
                const Zonotope Z = rnd.zonotope(n, n + 1), base = rnd.zonotope(n, 2);
                const Zonotope S(base.center() + shift, base.generators());
                for (const double tol : {0.0, 1e-9}) {
                    apart += aux_compare("random " + std::to_string(n), Z, S, tol);
                }
            }
        }
        // intervals [-1, 1] and [c - 1, c + 1] that touch, and nearly touch from both sides
        for (const double c : {2.0, 2.0 + 0x1p-40, 2.0 - 0x1p-40, 3.0}) {
            const Zonotope Z(test::vec({0.0}), test::column({1.0}));
            const Zonotope S(test::vec({c}), test::column({1.0}));
            apart += aux_compare("touching", Z, S, 0.0);
        }
        test::check(apart > 0, "some sets are apart");
    });
    return test::finish("lean zonotope is_intersecting");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
