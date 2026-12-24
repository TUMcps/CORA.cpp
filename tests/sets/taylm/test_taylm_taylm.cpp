// test_taylm_taylm - Taylm: the models of an interval, a zonotope and a constant

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/taylm.m
// CORA: contSet/@taylm/dim.m
// CORA: contSet/@taylm/getCoef.m
// CORA: contSet/@taylm/getRem.m
// CORA: contSet/@zonotope/taylm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The constructors refuse wrong arguments; each message names the function the user called.
void constructors_refuse() {
    test::refuses_all({
        {"a batch of zonotopes",
         [] { Taylm::from_zonotope(Zonotope(Tensor::zeros({3, 2}), Tensor::ones({3, 1, 2}))); },
         Error::wrong_value, "Taylm.from_zonotope"},
        {"-1 variables", [] { Taylm::constant(1.0, -1, 2); }, Error::wrong_value, "Taylm.constant"},
    });
}

/// The center of [1, 1 + 2^-52] rounds to 1: the radius reaches the farther end.
void the_radius_reaches_both_ends() {
    const double hi = 1.0 + 0x1p-52;
    const Taylm x = Taylm::from_interval(Interval(vec({1.0}), vec({hi})))[0];
    check(x.get_coef().at({1}) == 0x1p-52 && x.interval().sup().data()[0] >= hi,
          "from_interval: the upper end");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // the interval [1, 3] x [-2, 2]: x_0 = 2 + a_0, x_1 = 2 a_1
        const std::vector<Taylm> x =
            Taylm::from_interval(Interval(vec({1.0, -2.0}), vec({3.0, 2.0})));
        check(x.size() == 2 && x[0].num_vars() == 2,
              b + ": one model and one variable per coordinate");
        check(close(x[0].bounds()[0], 1.0) && close(x[0].bounds()[1], 3.0) &&
                  close(x[1].bounds()[0], -2.0) && close(x[1].bounds()[1], 2.0),
              b + ": the bounds of an interval are the interval");
        // the zonotope (1, 0) + a (1, 1) + b (0, 2): x_1 = a + 2 b
        const Zonotope Z(vec({1.0, 0.0}), Tensor::from_data({1, 1, 0, 2}, {2, 2}));
        const std::vector<Taylm> z = Taylm::from_zonotope(Z);
        check(close(z[1].bounds()[0], -3.0) && close(z[1].bounds()[1], 3.0),
              b + ": the bounds of a zonotope coordinate");
        // a constant and a range
        check(Taylm::constant(2.5, 3).bounds()[0] == 2.5, b + ": a constant");
        const Taylm r = Taylm::from_range(-1.0, 3.0, 1);
        check(close(r.bounds()[0], -1.0) && close(r.bounds()[1], 3.0) && r.get_coef().size() == 1,
              b + ": a range keeps the midpoint and a remainder");
        check(close(x[0].interval().inf(), {1.0}) && close(x[0].interval().sup(), {3.0}),
              b + ": interval()");
        // the coefficients by monomial and the remainder
        check(close(x[0].get_coef().at({0, 0}), 2.0) && close(x[0].get_coef().at({1, 0}), 1.0),
              b + ": get_coef: the center and the radius of the coordinate");
        check(r.remainder()[0] == -2.0 && r.remainder()[1] == 2.0, b + ": remainder");
    });
    check(test::raises([] { Taylm::from_interval(Interval(vec({0.0}), vec({1e308 * 10}))); },
                       Error::wrong_value),
          "from_interval: unbounded");
    check(test::raises([] { Taylm::constant(1.0, 1, 0); }, Error::wrong_value), "constant: order");
    check(test::raises([] { Taylm::from_range(2.0, 1.0, 1); }, Error::wrong_value),
          "from_range: order");
    constructors_refuse();
    the_radius_reaches_both_ends();
    ChecksScope off(false);
    check(Taylm::constant(1.0, 2).num_vars() == 2, "constant: valid with checks off");
    return test::finish("taylm taylm");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
