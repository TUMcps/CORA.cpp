// test_interval_asinh - interval asinh: the inverse hyperbolic sine of an interval

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/asinh.m
// PROPERTY: contSet/@interval/asinh.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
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
void asinh_maps_the_bounds(const std::string &b) {
    const Interval I(vec({-1.0, 0.0}), vec({1.0, 2.0}));
    const Interval R = I.asinh();
    check(close(R.inf(), std::vector<double>{-0.881373587019543, 0.0}) &&
              close(R.sup(), std::vector<double>{0.881373587019543, 1.4436354751788103}),
          b + ": asinh of the bounds");
    const Interval S = Interval::stack({I, I}).asinh();
    check(S.inf().shape() == std::vector<int64_t>({2, 2}), b + ": a batch has a batch shape");
    check(close(S.sup().slice(0, 1, 2).reshape({2}), R.sup()), b + ": a batch member");
}

/// The image of every sampled point of the interval lies in the result.
void asinh_encloses_the_image(const std::string &b) {
    cora::Rng rng(35);
    for (int trial = 0; trial < 20; ++trial) {
        const Interval I = aux_sample(rng, 3, -8, 8);
        const Interval R = I.asinh();
        const Tensor x = I.rand_point(20, rng).matrix_transpose();
        bool inside = true;
        for (int k = 0; k < 20; ++k) {
            inside = inside && R.contains(x.slice(-1, k, k + 1).squeeze(-1).asinh());
        }
        check(inside, b + ": asinh of a sample is in the result");
    }
}

/// asinh has no input to refuse; with the checks off the result is the same.
void checks_and_their_switch() {
    const Interval I(vec({-1.0, 0.0}), vec({1.0, 2.0}));
    const Tensor on = I.asinh().sup();
    ChecksScope off(false);
    check(close(I.asinh().sup(), on, 0), "asinh: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        asinh_maps_the_bounds(b);
        asinh_encloses_the_image(b);
    });
    checks_and_their_switch();
    return test::finish("interval asinh");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
