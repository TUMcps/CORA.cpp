// test_location_pot_out - the reachable sets cut to the invariant

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// PROPERTY: hybridDynamics/@location/potOut.m
// CORA: hybridDynamics/@location/potOut.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A location with the invariant x <= 2 and x' = 1.
dynamics::Location location() {
    return {"a",
            dynamics::Region(Polytope(Tensor({{1.0}}), Tensor({2.0}))),
            {},
            dynamics::LinearSys(Tensor({{0.0}}), Tensor({{1.0}}))};
}

/// The sets [0, 1], [1, 3] and [3, 4].
std::vector<Set> sets_of_time() {
    return {Zonotope(vec({0.5}), Tensor({{0.5}})), Zonotope(vec({2.0}), Tensor({{1.0}})),
            Zonotope(vec({3.5}), Tensor({{0.5}}))};
}

/// Random zonotopes cut by random invariants a'x <= b: the points of a set that are in the
/// invariant stay, no point of the cut is outside it, and a last set outside is dropped.
void aux_random() {
    Rng rng(4);
    for (int seed = 1; seed <= 12; ++seed) {
        const std::vector<double> a = rng.uniform(2, -1.0, 1.0);
        const double b = rng.uniform(-0.5, 1.0);
        const dynamics::Location loc("a",
                                     dynamics::Region(Polytope(Tensor({{a[0], a[1]}}), vec({b}))),
                                     {}, dynamics::LinearSys(Tensor({{0.0, 0.0}, {0.0, 0.0}})));
        std::vector<Set> R;
        std::vector<Zonotope> Z;
        for (int k = 0; k < 3; ++k) {
            const std::vector<double> c = rng.uniform(2, -1.0, 1.0), G = rng.uniform(4, -0.8, 0.8);
            Z.emplace_back(vec(c), Tensor({{G[0], G[1]}, {G[2], G[3]}}));
            R.emplace_back(Z.back());
        }
        // the cut of all three, against sampled points of every set
        const std::vector<Set> cut = loc.pot_out(R, {{0, 2}});
        const std::string name = "seed " + std::to_string(seed);
        for (std::size_t k = 0; k < Z.size(); ++k) {
            const Tensor points = Z[k].rand_point(40, rng);
            bool inside = false;
            for (int i = 0; i < 40; ++i) {
                const Tensor x = points.slice(0, i, i + 1).squeeze(0);
                if (a[0] * x.data()[0] + a[1] * x.data()[1] <= b) {
                    inside = true;
                    check(k < cut.size() && cut[k]->contains(x, "exact", 1e-9).all(),
                          name + ": a point of the invariant stays");
                }
            }
            if (inside && k < cut.size()) {
                const double top = test::support(*cut[k], {a[0], a[1]});
                check(top <= b + 1e-9, name + ": nothing outside the invariant");
            }
        }
        // the least value of a'x over the last set
        const double least = -test::support(Z.back(), {-a[0], -a[1]});
        check(cut.size() == (least > b ? 2U : 3U), name + ": the last set");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const std::vector<Set> cut = location().pot_out(sets_of_time(), {{1, 2}});
    check(cut.size() == 2, "the last set has left the invariant");
    check(cut.size() == 2 && test::close(test::support(*cut[1], {1.0}), 2.0), "cut at x = 2");
    check(cut.size() == 2 && test::close(test::support(*cut[0], {1.0}), 1.0), "not in a range");
    check(location().pot_out(sets_of_time(), {}).size() == 2, "the last set outside, in no range");
    std::vector<Set> two = sets_of_time();
    two.pop_back();
    check(location().pot_out(two, {}).size() == 2, "a last set that meets the invariant stays");
    check(test::raises([] { location().pot_out(sets_of_time(), {{0, 3}}); }, Error::wrong_value),
          "a range past the sets");
    ChecksScope off(false);
    check(location().pot_out(sets_of_time(), {{0, 0}}).size() == 2, "with the checks off");
    aux_random();
    return test::finish("location pot out");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
