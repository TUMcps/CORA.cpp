// test_lean_zono_bundle_contains - ZonoBundle::contains of a set without a tolerance
//
// A bundle is the intersection of its members, so it holds a zonotope or a box where every member
// does: CORA.cpp's exact test against CORALean's exact facet test (containsZonotopeFacets) of
// each member. Containment is what the theorem proves. The numbers are eighths, so the sets on the
// boundary are exact.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonoBundle/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A matrix (rows, cols) of eighths in [-1, 1].
Tensor aux_eighths(oracle::Random &rnd, int64_t rows, int64_t cols) {
    std::vector<double> data(std::size_t(rows * cols));
    for (double &x : data) {
        x = double(int(rnd.uniform(-8.0, 9.0))) / 8.0;
    }
    return Tensor::from_data(data, {rows, cols});
}

/// Whether every member holds S, by the oracle's facet test.
bool aux_members_hold(const ZonoBundle &B, const Zonotope &S) {
    bool all = true;
    for (const Zonotope &Z : B.zonotopes()) {
        all = all && lean::Zonotope(Z).contains_facets(lean::Zonotope(S));
    }
    return all;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return test::finish("lean zono_bundle contains");
    }
    oracle::run("zonotope.containsFacets", [](oracle::Random &rnd) {
        int inside = 0, total = 0;
        for (const auto &[n, m] : {std::pair{1, 2}, {2, 3}, {3, 5}}) {
            // two members around one center
            const Tensor c = aux_eighths(rnd, n, 1).squeeze(-1);
            const Zonotope first(c, Tensor::eye(n) + aux_eighths(rnd, m, n).slice(0, 0, n) * 0.25);
            const Zonotope second(c, aux_eighths(rnd, m, n) + aux_eighths(rnd, m, n));
            const ZonoBundle B(std::vector<Zonotope>{first, second});
            for (const double scale : {0.0, 0.125, 0.5, 1.0, 2.0, 4.0}) {
                const Zonotope S(c, aux_eighths(rnd, 3, n) * (0.25 * scale));
                const bool theirs = aux_members_hold(B, S);
                test::check(B.contains(S, "exact", 0.0) == theirs, "a zonotope in the bundle");
                const Interval I = S.interval();
                const bool box = aux_members_hold(B, Zonotope(I));
                test::check(B.contains(I, "exact", 0.0) == box, "a box in the bundle");
                inside += int(theirs);
                ++total;
            }
        }
        test::check(inside > 0 && inside < total, "some sets are inside and some are not");
    });
    return test::finish("lean zono_bundle contains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
