// test_interval_zonotope - interval zonotope: the zonotope of an interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/zonotope.m
// PROPERTY: contSet/@interval/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "testing.h"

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

void zonotope_has_the_radius_as_generators(const std::string &b) {
    const Interval I(vec({0.0, 1.0, -1.0}), vec({2.0, 1.0, 3.0}));
    const Zonotope Z = I.zonotope();
    check(close(Z.center().expand_dims(-1), std::vector<double>{1, 1, 1}), b + ": the center");
    check(Z.generators().matrix_transpose().shape() == std::vector<int64_t>({3, 2}) &&
              close(Z.generators().matrix_transpose(), std::vector<double>{1, 0, 0, 0, 0, 2}),
          b + ": diag(r) without the zero-radius column");
    const Interval P(vec({1.0, 2.0}), vec({1.0, 2.0}));
    check(P.zonotope().generators().matrix_transpose().shape() == std::vector<int64_t>({2, 0}),
          b + ": a point has no generators");
    const Zonotope S = Interval::stack({I, I}).zonotope();
    check(S.generators().matrix_transpose().shape() == std::vector<int64_t>({2, 3, 2}),
          b + ": a batch drops the columns of zero radius in every member");
    const Interval J(vec({0.0, 1.0, -1.0}), vec({2.0, 1.0, -1.0}));
    check((Interval::stack({I, J}).zonotope()).generators().matrix_transpose().shape() ==
              std::vector<int64_t>({2, 3, 2}),
          b + ": a batch keeps a column that has a radius in some member");
}

/// The zonotope has the interval as its interval enclosure, and both contain the same sampled
/// points.
void zonotope_is_the_box(const std::string &b) {
    cora::Rng rng(121);
    for (int trial = 0; trial < 10; ++trial) {
        const Interval I = Interval::generate_random(rng, 4);
        const Zonotope Z = I.zonotope();
        const Interval H = Z.interval();
        check(close(H.inf(), I.inf(), 1e-12) && close(H.sup(), I.sup(), 1e-12),
              b + ": the interval enclosure of the zonotope is the interval");
        const Tensor x = I.rand_point(20, rng).matrix_transpose();
        bool inside = true;
        for (int k = 0; k < 20; ++k) {
            inside = inside && Z.contains(x.slice(-1, k, k + 1).matrix_transpose());
        }
        check(inside, b + ": a sample of the interval is in the zonotope");
    }
}

/// A matrix and the empty interval are refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const Tensor lo = Tensor::from_data({1, 2, 3, 4}, {2, 2});
    check(test::raises([&] { Interval::matrix(lo, lo + 1.0).zonotope(); }, Error::wrong_value),
          "zonotope: a matrix");
    check(test::raises([] { Interval::empty(2).zonotope(); }, Error::not_supported),
          "zonotope: the empty interval");
    const Interval I(vec({0.0, 1.0}), vec({2.0, 3.0}));
    const Tensor on = I.zonotope().generators();
    const double kInf = std::numeric_limits<double>::infinity();
    const Interval ray(vec({0.0, 1.0}), vec({kInf, 3.0}));
    check(test::raises([&] { ray.zonotope(); }, Error::wrong_value),
          "zonotope: an interval with an infinite bound has no center (#470)");
    ChecksScope off(false);
    check(close(I.zonotope().generators(), on, 0), "zonotope: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        zonotope_has_the_radius_as_generators(b);
        zonotope_is_the_box(b);
    });
    checks_and_their_switch();
    return test::finish("interval zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
