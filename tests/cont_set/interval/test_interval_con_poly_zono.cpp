// test_interval_con_poly_zono - Interval::con_poly_zono: the interval as a ConPolyZono

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "testing.h"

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

/// The center and one generator per side, none dropped, each on a factor of its own.
void one_generator_per_side(const std::string &b) {
    const Interval I(vec({0.0, 1.0}), vec({2.0, 1.0}));
    const ConPolyZono S = I.con_poly_zono();
    check(close(S.c(), {1, 1}, 0) && close(S.generators(), {1, 0, 0, 0}, 0),
          b + ": the center and the diagonal of the radii, also a radius of 0");
    check(S.exponents() == Exponents({{1, 0}, {0, 1}}) && S.ids().size() == 2 &&
              S.ids()[1] == S.ids()[0] + 1,
          b + ": the identity exponents on new factors");
    check(S.independent_generators().shape() == std::vector<int64_t>({0, 2}) &&
              S.A().shape()[0] == 0,
          b + ": no independent generator, no constraint row");
    check(ConPolyZono(I).isequal(S), b + ": the constructor gives the same set");
}

/// An empty interval and an interval matrix are refused; with the checks off a valid call is the
/// same.
void checks_and_their_switch() {
    check(test::raises([] { Interval::empty(2).con_poly_zono(); }, Error::not_supported),
          "con_poly_zono: empty");
    const Tensor lo = Tensor::from_data({1, 2, 3, 4}, {2, 2});
    check(test::raises([&] { Interval::matrix(lo, lo + 1.0).con_poly_zono(); }, Error::wrong_value),
          "con_poly_zono: a matrix");
    const Interval I(vec({0.0, 1.0}), vec({2.0, 3.0}));
    const ConPolyZono on = I.con_poly_zono();
    ChecksScope off(false);
    check(I.con_poly_zono().isequal(on), "con_poly_zono: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { one_generator_per_side(b); });
    checks_and_their_switch();
    return test::finish("interval con_poly_zono");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
