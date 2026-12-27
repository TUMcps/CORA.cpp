// test_cont_set_random_property - random sets honour the request, their random points lie in them

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Mark Wetzlinger
// CORA: contSet/@contSet/generateRandom.m
// PROPERTY: contSet/@contSet/generateRandom.m
// PROPERTY: contSet/@conZonotope/generateRandom.m
// PROPERTY: contSet/@emptySet/generateRandom.m
// PROPERTY: contSet/@fullspace/generateRandom.m
// PROPERTY: contSet/@interval/generateRandom.m
// PROPERTY: contSet/@levelSet/generateRandom.m
// PROPERTY: contSet/@taylm/generateRandom.m
// PROPERTY: contSet/@zonoBundle/generateRandom.m
// PROPERTY: contSet/@zonotope/generateRandom.m
// PROPERTY: contDynamics/@linearSys/generateRandom.m
// PROPERTY: contSet/@contSet/randPoint.m
// PROPERTY: contSet/@emptySet/randPoint_.m
// PROPERTY: contSet/@fullspace/randPoint_.m
// PROPERTY: contSet/@interval/randPoint_.m
// PROPERTY: contSet/@zonotope/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/mask.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using cora::dynamics::LinearSys;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Every entry of a tensor in [lo, hi].
bool within(const Tensor &t, double lo, double hi) {
    for (const double x : t.data()) {
        if (!(x >= lo && x <= hi)) {
            return false;
        }
    }
    return true;
}

/// The asked dimension and numbers come out, the documented ranges hold, and the same seed gives
/// the same set.
void what_was_asked_for(uint64_t seed, int64_t n, const std::string &b) {
    Rng rng(seed), again(seed);
    const std::string what = b + " seed " + std::to_string(seed) + ": ";
    const Interval I = Interval::generate_random(rng, n);
    check(I.dim() == n && within(I.sup() - I.inf(), 0.0, 10.0) &&
              within((I.sup() + I.inf()) * 0.5, -2.0, 2.0),
          what + "interval: center in [-2, 2], radius in [0, 10]");
    check(I.inf().data() == Interval::generate_random(again, n).inf().data(),
          what + "the same seed, the same interval");
    // the generator-based sets
    const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, n + 3);
    check(Z.dim() == n && Z.nr_generators() == n + 3, what + "zonotope");
    const ConZonotope C = ConZonotope::generate_random(rng, n, std::nullopt, 2 * n, 2);
    check(C.dim() == n && C.nr_generators() == 2 * n && C.b().size(-1) == 2 &&
              !C.representsa("emptySet"),
          what + "conZonotope: the asked numbers, not empty");
    check(EmptySet::generate_random(rng, n).dim() == n &&
              Fullspace::generate_random(rng, n).dim() == n,
          what + "emptySet and fullspace");
    // bundles, Taylor models, level sets and linear systems
    const ZonoBundle B = ZonoBundle::generate_random(rng, n, 3);
    const Tensor inside = B.zonotopes().front().center();
    check(B.dim() == n && B.parallel_sets() == 3, what + "zonoBundle: dimension and members");
    for (const Zonotope &member : B.zonotopes()) {
        check(member.dim() == n, what + "zonoBundle: a member");
    }
    check(!B.representsa("emptySet"), what + "zonoBundle: the members meet");
    const std::vector<Taylm> T = Taylm::generate_random(rng, n);
    check(int64_t(T.size()) == n, what + "taylm: one model per coordinate");
    for (const Taylm &t : T) {
        const std::array<double, 2> range = t.bounds();
        check(range[0] <= range[1] && std::isfinite(range[0]) && std::isfinite(range[1]),
              what + "taylm: a bounded range");
    }
    const LevelSet L = LevelSet::generate_random(rng, n, 2, {CompOp::lt}, 2);
    check(L.dim() == n && L.num_equations() == 2 && L.comp_ops()[0] == CompOp::lt &&
              L.comp_ops()[1] == CompOp::lt,
          what + "levelSet: the asked dimension, equations and comparisons");
    const LinearSys S = LinearSys::generate_random(rng, n);
    check(S.A().size(-1) == n && S.A().size(-2) == n && (!S.B() || S.B()->size(-2) == n) &&
              (!S.C() || S.C()->size(-1) == n),
          what + "linearSys: the shapes of n states");
}

/// Without a dimension every dimension 1..10 and every admissible class occurs.
void the_drawn_dimension(const std::string &b) {
    Rng rng(3);
    std::set<int64_t> interval, empty, whole, zonotope;
    for (int k = 0; k < 300; ++k) {
        interval.insert(Interval::generate_random(rng).dim());
        empty.insert(EmptySet::generate_random(rng).dim());
        whole.insert(Fullspace::generate_random(rng).dim());
        zonotope.insert(Zonotope::generate_random(rng).dim());
    }
    for (const std::set<int64_t> *seen : {&interval, &empty, &whole, &zonotope}) {
        check(*seen->begin() == 1 && *seen->rbegin() == 10 && seen->size() == 10,
              b + ": the drawn dimensions are 1..10");
    }
}

/// Random points of every type lie in the set; the corners of an interval are all reached.
void random_points(Rng &rng, const std::string &b) {
    const int64_t n = 3;
    const Interval I = Interval::generate_random(rng, n);
    const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, 5);
    const int64_t N = 200;
    for (const std::string type : {"standard", "extreme"}) {
        for (const ContSet *S :
             {static_cast<const ContSet *>(&I), static_cast<const ContSet *>(&Z)}) {
            const Tensor p = S->rand_point(N, type, rng);
            check(p.size(-1) == n && p.size(-2) == N, b + ": " + type + ": N points");
            check(S->contains(p, "exact", 1e-9).all(),
                  b + ": " + type + ": the points lie in the set");
        }
    }
    // the extreme points of a box are corners, and all 8 of them occur
    const std::vector<double> x = I.rand_point(N, "extreme", rng).data(), lo = I.inf().data(),
                              hi = I.sup().data();
    std::set<int> corners;
    for (int64_t k = 0; k < N; ++k) {
        int corner = 0, ends = 0;
        for (std::size_t i = 0; i < 3; ++i) {
            const double value = x[std::size_t(k) * 3 + i];
            const bool up = test::close(value, hi[i]);
            ends += up || test::close(value, lo[i]) ? 1 : 0;
            corner |= up ? 1 << i : 0;
        }
        // corners first, then points of the edges
        check(ends >= 2, b + ": an extreme point of a box lies on its edges");
        if (ends == 3) {
            corners.insert(corner);
        }
    }
    check(corners.size() == 8, b + ": every corner occurs");
    check(EmptySet(n).rand_point(1, rng).numel() == 0, b + ": the empty set has no point");
    const Tensor all = Fullspace(n).rand_point(N, rng);
    check(all.size(-1) == n && all.size(-2) == N && within(all, -1e300, 1e300),
          b + ": finite points of the whole space");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        for (uint64_t seed = 1; seed <= 10; ++seed) {
            what_was_asked_for(seed, 1 + int64_t(seed % 4), b);
        }
        the_drawn_dimension(b);
        Rng rng(17);
        for (int k = 0; k < 3; ++k) {
            random_points(rng, b);
        }
    });
    return test::finish("cont_set random property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
