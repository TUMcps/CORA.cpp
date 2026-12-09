// test_interval_interval_matrix - interval interval_matrix: the interval of its center and radius

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/intervalMatrix.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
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

void interval_matrix_is_center_plus_minus_radius(const std::string &b) {
    const Tensor lo = Tensor::from_data({1, 2, 3, 4}, {2, 2});
    const Interval M = Interval::matrix(lo, lo + 2.0);
    const Interval R = M.interval_matrix();
    check(R.inf().shape() == std::vector<int64_t>({2, 2}) && close(R.inf(), lo, 0) &&
              close(R.sup(), lo + 2.0, 0),
          b + ": a matrix of exact bounds is itself");
    check(close(R.inf(), M.center() - M.half_width(), 0) &&
              close(R.sup(), M.center() + M.half_width(), 0),
          b + ": c - r and c + r");
    const Interval S = Interval::stack({M, M}).interval_matrix();
    check(S.inf().shape() == std::vector<int64_t>({2, 2, 2}), b + ": a batch has a batch shape");
}

/// Equal to the interval up to the rounding of c - r and c + r.
void interval_matrix_is_the_interval_up_to_rounding(const std::string &b) {
    cora::Rng rng(35);
    for (int trial = 0; trial < 20; ++trial) {
        const Interval I = Interval::generate_random(rng, 4);
        const Interval R = I.interval_matrix();
        check(close(R.inf(), I.inf().expand_dims(-1), 1e-15) &&
                  close(R.sup(), I.sup().expand_dims(-1), 1e-15),
              b + ": equal up to rounding");
    }
}

/// interval_matrix has no input to refuse; with the checks off the result is the same.
void checks_and_their_switch() {
    const Interval I(vec({-1.0, 0.0}), vec({1.0, 1.0}));
    const Tensor on = I.interval_matrix().sup();
    // an infinite bound has no center: it stays as it is (#470)
    const double kInf = std::numeric_limits<double>::infinity();
    const Interval ray(vec({0.0, 1.0}), vec({kInf, 3.0}));
    check(ray.interval_matrix().sup().data() == std::vector<double>({kInf, 3.0}) &&
              ray.interval_matrix().inf().data() == std::vector<double>({0.0, 1.0}),
          "interval_matrix: an interval with an infinite bound");
    ChecksScope off(false);
    check(close(I.interval_matrix().sup(), on, 0), "interval_matrix: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        interval_matrix_is_center_plus_minus_radius(b);
        interval_matrix_is_the_interval_up_to_rounding(b);
    });
    checks_and_their_switch();
    return test::finish("interval interval_matrix");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
