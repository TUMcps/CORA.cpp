// test_taylm_interval - Taylm interval: the bounds of a model by its five methods
//
// For random polynomial models of two variables with a remainder, every method encloses the model
// at random points of the variables and of the remainder. The monomial bounds of a - a^2 do not
// cancel ([-2, 1]); branch and bound on the re-expanded models and the linear-quadratic bounds find
// its maximum 1/4 to their precision, and the linear-quadratic bounds the minimum -5/4 of a b + a^2
// + b^3. An unknown method, a precision of 0 and an infinite model are refused.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   15-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/interval.m
// CORA: contSet/@taylm/optBnb.m
// CORA: contSet/@taylm/optBnbAdv.m
// CORA: contSet/@taylm/optLinQuad.m
// CORA: contSet/@taylm/optBernstein.m
// PROPERTY: contSet/@taylm/optBnb.m
// PROPERTY: contSet/@taylm/optBnbAdv.m
// PROPERTY: contSet/@taylm/optLinQuad.m
// PROPERTY: contSet/@taylm/optBernstein.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "taylm_testing.h"
#include "testing.h"

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The bounds [lo, hi] of T by the method.
std::array<double, 2> aux_bounds(const Taylm &T, const std::string &method) {
    const Interval I = T.interval(method);
    return {I.inf().data()[0], I.sup().data()[0]};
}

/// Whether the bounds hold T at random points of its variables and its remainder.
bool aux_holds(const Taylm &T, const std::array<double, 2> &b, Rng &rng) {
    const Taylm bounds = Taylm::from_range(b[0], b[1], T.num_vars(), T.max_order());
    return test::encloses(bounds, [](double y) { return y; }, T, rng);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. random cubic models with a remainder: every method encloses them
    Rng rng(19);
    const std::vector<Taylm> a =
        Taylm::from_interval(Interval(vec({-1.0, -1.0}), vec({1.0, 1.0})), 3);
    for (int k = 0; k < 8; ++k) {
        const std::vector<double> c = rng.uniform(5, -1.0, 1.0);
        const Taylm T = a[0].times(c[0])
                            .plus(a[1].times(a[1]).times(c[1]))
                            .plus(a[0].times(a[1]).times(c[2]))
                            .plus(a[0].plus(a[1]).power(4).times(c[3]))
                            .plus(c[4]);
        for (const char *method : {"int", "bnb", "bnbAdv", "linQuad", "bernstein"}) {
            check(aux_holds(T, aux_bounds(T, method), rng),
                  std::string("interval: ") + method + " encloses");
        }
    }

    // 2. a - a^2: the monomial bounds and the refinements of the maximum 1/4
    const std::vector<Taylm> x = Taylm::from_interval(Interval(vec({-1.0}), vec({1.0})));
    const Taylm f = x[0].minus(x[0].times(x[0]));
    check(close(f.bounds()[0], -2.0) && close(f.bounds()[1], 1.0),
          "interval: the monomial bounds do not cancel");
    check(f.interval().inf().shape() == std::vector<int64_t>({1}), "interval: of one dimension");
    check(aux_bounds(f, "bnbAdv")[1] < 0.25 + 2e-3 && aux_bounds(f, "linQuad")[1] < 0.25 + 2e-3,
          "interval: the maximum 1/4");
    check(aux_bounds(f, "bnb")[1] <= 1.0 && aux_bounds(f, "bernstein")[0] == -2.0,
          "interval: bnb and bernstein");

    // 3. a b + a^2 + b^3: the minimum -5/4 by linear-quadratic dominance
    const Taylm g = a[0].times(a[1]).plus(a[0].power(2)).plus(a[1].power(3));
    const std::array<double, 2> lq = aux_bounds(g, "linQuad");
    check(lq[0] <= -1.25 && lq[0] > -1.25 - 1e-3 && close(lq[1], 3.0, 1e-3),
          "interval: linQuad of a b + a^2 + b^3");
    check(close(aux_bounds(Taylm::constant(2.0, 0), "bnb")[0], 2.0),
          "interval: a model without variables");

    // 4. invalid inputs
    check(test::raises([&] { f.interval("box"); }, Error::wrong_value),
          "interval: an unknown method");
    check(test::raises([&] { f.interval("bnb", 0.0); }, Error::wrong_value), "interval: eps 0");
    const Taylm inf = f.plus(Taylm::from_range(0.0, std::numeric_limits<double>::infinity(), 1));
    check(test::raises([&] { inf.interval("bnb"); }, Error::wrong_value),
          "interval: an infinite model");

    // 5. the checks off
    ChecksScope off(false);
    check(close(Taylm::constant(2.0, 1).interval().inf(), {2.0}), "interval: checks off");
    return test::finish("taylm interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
