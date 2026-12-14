// test_interval_asin - interval asin: the arcsine of an interval

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   14-December-2026
// Reviewed:      01-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/asin.m
// PROPERTY: contSet/@interval/asin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// An interval of n dimensions with bounds drawn from [low, high].
Interval aux_sample(cora::Rng &rng, int n, double low, double high) {
    std::vector<double> a(n), b(n);
    rng.uniform(a.data(), n, low, high);
    rng.uniform(b.data(), n, low, high);
    for (int i = 0; i < n; ++i) {
        if (a[i] > b[i]) {
            std::swap(a[i], b[i]);
        }
    }
    return {vec(a), vec(b)};
}

/// The bounds map as the function does; a batch is mapped member by member.
void asin_maps_the_bounds(const std::string &b) {
    const Interval I(vec({0.0, -1.0}), vec({0.5, 1.0}));
    const Interval R = I.asin();
    check(close(R.inf(), std::vector<double>{0.0, -1.5707963267948966}) &&
              close(R.sup(), std::vector<double>{0.5235987755982989, 1.5707963267948966}),
          b + ": asin of the bounds");
    const Interval S = Interval::stack({I, I}).asin();
    check(S.inf().shape() == std::vector<int64_t>({2, 2}), b + ": a batch has a batch shape");
    check(close(S.sup().slice(0, 1, 2).reshape({2}), R.sup()), b + ": a batch member");
}

/// The image of every sampled point of the interval lies in the result.
void asin_encloses_the_image(const std::string &b) {
    cora::Rng rng(32);
    for (int trial = 0; trial < 20; ++trial) {
        const Interval I = aux_sample(rng, 3, -1, 1);
        const Interval R = I.asin();
        const Tensor x = I.rand_point(20, rng).matrix_transpose();
        bool inside = true;
        for (int k = 0; k < 20; ++k) {
            inside = inside && R.contains(x.slice(-1, k, k + 1).squeeze(-1).asin());
        }
        check(inside, b + ": asin of a sample is in the result");
    }
}

/// An empty member of a batch has no bounds to check: the others are, and map as alone.
void asin_skips_empty_members(const std::string &b) {
    const Interval I(vec({0.0, -1.0}), vec({0.5, 1.0})), E = Interval::empty(2);
    const Interval S = Interval::stack({I, E, I}).asin();
    check(S.empty_mask().flags(S.batch_shape()) == std::vector<uint8_t>({0, 1, 0}),
          b + ": the empty member stays empty");
    check(close(S.sup().slice(0, 2, 3).reshape({2}), I.asin().sup()),
          b + ": a member beside an empty one maps as alone");
    check(test::raises(
              [&] { Interval::stack({E, Interval(vec({-1.5, 0.0}), vec({0.0, 0.5}))}).asin(); },
              Error::out_of_domain),
          b + ": a bound outside the domain beside an empty member");
    check(E.asin().is_empty(), b + ": the empty interval has nothing to check");
}

/// A bound outside the domain is refused; with the checks off a valid call gives the same.
void checks_and_their_switch() {
    check(test::raises([] { Interval(vec({-1.5, 0.0}), vec({0.0, 0.5})).asin(); },
                       Error::out_of_domain),
          "asin: a bound outside the domain");
    check(test::raises([] { Interval(vec({-0.5, 0.0}), vec({0.0, 1.5})).asin(); },
                       Error::out_of_domain),
          "asin: a bound outside the domain");
    const Interval I(vec({0.0, -1.0}), vec({0.5, 1.0}));
    const Tensor on = I.asin().sup();
    ChecksScope off(false);
    check(close(I.asin().sup(), on, 0), "asin: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        asin_maps_the_bounds(b);
        asin_encloses_the_image(b);
        asin_skips_empty_members(b);
    });
    checks_and_their_switch();
    return test::finish("interval asin");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
