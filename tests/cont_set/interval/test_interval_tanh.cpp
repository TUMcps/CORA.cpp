// test_interval_tanh - interval tanh: the hyperbolic tangent of an interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/tanh.m
// PROPERTY: contSet/@interval/tanh.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <cmath>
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

void tanh_maps_the_bounds(const std::string &b) {
    const Interval I(vec({-1.0, 0.0}), vec({2.0, 0.5}));
    const Interval R = I.tanh();
    check(close(R.inf(), std::vector<double>{std::tanh(-1.0), 0.0}) &&
              close(R.sup(), std::vector<double>{std::tanh(2.0), std::tanh(0.5)}),
          b + ": tanh of the bounds");
    const Interval S = Interval::stack({I, I}).tanh();
    check(S.inf().shape() == std::vector<int64_t>({2, 2}), b + ": a batch has a batch shape");
    check(close(S.sup().slice(0, 1, 2).reshape({2}), R.sup()), b + ": a batch member");
}

/// The image of every sampled point lies in the result, which is tight at the bounds.
void tanh_encloses_the_image(const std::string &b) {
    cora::Rng rng(91);
    for (int trial = 0; trial < 20; ++trial) {
        const Interval I = Interval::generate_random(rng, 3), R = I.tanh();
        const Tensor x = I.rand_point(20, rng).matrix_transpose();
        bool inside = true;
        for (int k = 0; k < 20; ++k) {
            inside = inside && R.contains(x.slice(-1, k, k + 1).squeeze(-1).tanh());
        }
        check(inside, b + ": tanh of a sample is in the result");
        check(close(R.inf(), I.inf().tanh(), 0) && close(R.sup(), I.sup().tanh(), 0),
              b + ": the bounds are the images of the bounds");
    }
}

/// tanh has no input to refuse; with the checks off the result is the same.
void checks_and_their_switch() {
    const Interval I(vec({-1.0, 0.0}), vec({1.0, 1.0}));
    const Tensor on = I.tanh().sup();
    ChecksScope off(false);
    check(close(I.tanh().sup(), on, 0), "tanh: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        tanh_maps_the_bounds(b);
        tanh_encloses_the_image(b);
    });
    checks_and_their_switch();
    return test::finish("interval tanh");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
