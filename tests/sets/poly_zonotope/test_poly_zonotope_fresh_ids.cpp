// test_poly_zonotope_fresh_ids - PolyZonotope fresh_ids: independent sets have different factors
//
// The identifiers of the counter are new and consecutive, also across threads. Two zonotopes that
// are converted separately do not share a factor: exact_plus equals plus and stack is the product;
// the sets that come from one set still share its factors. restructure, linear_combination,
// enclose and plus draw new identifiers too.

// Authors:       Claude Sonnet 5.5
// Written:       09-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA numbers the factors of every set from 1 (#436)
// PROPERTY: coracpp/polyZonotope/ids

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "poly_zonotope_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstdint>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The zonotope with center 0 and the one generator g (a segment [-g, g]).
Zonotope aux_segment(double g) { return {vec({0.0}), Tensor::from_data({g}, {1, 1})}; }

/// Whether the two identifier lists have no identifier in common.
bool aux_disjoint(const std::vector<int64_t> &a, const std::vector<int64_t> &b) {
    return std::none_of(a.begin(), a.end(),
                        [&](int64_t i) { return std::find(b.begin(), b.end(), i) != b.end(); });
}

/// Sets with random identifiers: fresh ones are always above them.
void fresh_ids_are_above_the_given_ones(const std::string &b) {
    Rng rng(59);
    bool above = true;
    for (int trial = 0; trial < 20; ++trial) {
        const auto id = static_cast<int64_t>(rng.uniform(1.0, 1e6));
        const PolyZonotope given(vec({0.0}), Tensor::from_data({1.0}, {1, 1}),
                                 Tensor::zeros({0, 1}), {{1}}, {id});
        above = above && PolyZonotope::fresh_ids(1)[0] > given.ids()[0];
    }
    check(above, b + ": fresh identifiers are above the given ones");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        fresh_ids_are_above_the_given_ones(b);
        // the identifiers are new, consecutive, and none comes twice
        const std::vector<int64_t> first = PolyZonotope::fresh_ids(3),
                                   second = PolyZonotope::fresh_ids(2);
        check(first[1] == first[0] + 1 && first[2] == first[0] + 2 && second[0] > first[2],
              b + ": consecutive and increasing");
        check(PolyZonotope::fresh_ids(0).empty(), b + ": none");

        // identifiers given to a constructor stay, and new ones count on above them
        const PolyZonotope given(vec({0.0}), Tensor::from_data({1.0}, {1, 1}),
                                 Tensor::zeros({0, 1}), {{1}}, {5000});
        check(given.ids() == std::vector<int64_t>({5000}) && PolyZonotope::fresh_ids(1)[0] > 5000,
              b + ": given identifiers stay, new ones are above");
        // two conversions have different identifiers
        const PolyZonotope P1(aux_segment(1.0)), P2(aux_segment(-1.0));
        check(aux_disjoint(P1.ids(), P2.ids()), b + ": two conversions, different identifiers");
        // exact_plus of independent sets is plus: the two factors are not taken as one
        const Interval sum = P1.exact_plus(P2).interval();
        check(close(sum.inf(), {-2.0}, 1e-12) && close(sum.sup(), {2.0}, 1e-12),
              b + ": exact_plus of independent sets is the sum, not a - a");
        // stack of independent sets is the product: the corners are in
        const PolyZonotope S = PolyZonotope::stack({P1, P2});
        check(S.ids().size() == 2 && S.num_dependent() == 2, b + ": stack keeps both factors");
        const Interval hull = S.interval();
        check(close(hull.inf(), {-1.0, -1.0}, 1e-12) && close(hull.sup(), {1.0, 1.0}, 1e-12),
              b + ": stack of independent sets is the square");
        // a set and its own image share the factors: the dependency stays
        const PolyZonotope N = P1.linear_map(Tensor::eye(1) * -1.0);
        const Interval zero = P1.exact_plus(N).interval();
        check(P1.ids() == N.ids() && close(zero.inf(), {0.0}, 1e-12) &&
                  close(zero.sup(), {0.0}, 1e-12),
              b + ": dependent sets still merge: x - x = 0");

        // plus gives the second set new identifiers, also if it is the set itself
        const PolyZonotope D = P1.plus(P1);
        std::set<int64_t> distinct(D.ids().begin(), D.ids().end());
        check(D.ids().size() == 2 && distinct.size() == 2, b + ": P + P has two factors");

        // the new factors of the operations are new
        const PolyZonotope R = test::sample_poly();
        const PolyZonotope Q = PolyZonotope(aux_segment(2.0)).linear_map(Tensor::eye(1));
        const PolyZonotope RS = R.restructure();
        check(aux_disjoint(RS.ids(), Q.ids()), b + ": restructure: new factors");
        const PolyZonotope L = P1.linear_combination(P2);
        check(L.ids().size() == 3 && aux_disjoint(L.ids(), P1.ids()) &&
                  aux_disjoint(L.ids(), P2.ids()),
              b + ": linear_combination: new identifiers");
        const PolyZonotope E = P1.enclose(P2);
        check(E.ids().size() == 3 && aux_disjoint({E.ids().back()}, Q.ids()),
              b + ": enclose: a new factor");
    });

    // threads draw different identifiers
    std::vector<std::vector<int64_t>> drawn(4);
    std::vector<std::thread> pool;
    pool.reserve(drawn.size());
    for (std::vector<int64_t> &mine : drawn) {
        pool.emplace_back([&mine] {
            for (int k = 0; k < 50; ++k) {
                const std::vector<int64_t> id = PolyZonotope::fresh_ids(3);
                mine.insert(mine.end(), id.begin(), id.end());
            }
        });
    }
    for (std::thread &th : pool) {
        th.join();
    }
    std::set<int64_t> all;
    for (const std::vector<int64_t> &d : drawn) {
        all.insert(d.begin(), d.end());
    }
    check(all.size() == 4 * 50 * 3, "fresh_ids: no identifier twice across threads");

    check(test::raises([] { PolyZonotope::fresh_ids(-1); }, Error::wrong_value),
          "fresh_ids: negative");
    ChecksScope off(false);
    check(PolyZonotope::fresh_ids(1).size() == 1, "fresh_ids: valid, checks off");
    return test::finish("poly_zonotope fresh_ids");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
