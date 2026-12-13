// test_interval_operators - the operators of an interval, as CORA writes them

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/mtimes.m
// CORA: contSet/@interval/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

Interval box() { return Interval(test::vec({-1.0, 0.0}), test::vec({1.0, 2.0})); }

void sums_and_translations(const std::string &b) {
    const Interval S = box() + box();
    check(close(S.inf(), test::vec({-2.0, 0.0})) && close(S.sup(), test::vec({2.0, 4.0})),
          b + ": I + I2");
    const Tensor v = test::vec({1.0, 1.0});
    check(close((box() + v).inf(), test::vec({0.0, 1.0})) &&
              close((v + box()).sup(), test::vec({2.0, 3.0})),
          b + ": I + v translates");
    check(close((box() - v).sup(), test::vec({0.0, 1.0})), b + ": I - v");
}

// a number scales both bounds; -1 swaps them
void numbers_scale_and_a_negative_one_swaps_the_bounds(const std::string &b) {
    const Interval J = 2.0 * box();
    check(close(J.inf(), test::vec({-2.0, 0.0})) && close(J.sup(), test::vec({2.0, 4.0})),
          b + ": s * I");
    const Interval N = -box();
    check(close(N.inf(), test::vec({-1.0, -2.0})) && close(N.sup(), test::vec({1.0, 0.0})),
          b + ": -I");
}

void a_matrix_maps_the_box(const std::string &b) {
    const Tensor M({{0.0, 1.0}, {1.0, 0.0}});
    // M * I is the hull of the image
    const Interval J = M * box();
    check(close(J.inf(), test::vec({0.0, -1.0})) && close(J.sup(), test::vec({2.0, 1.0})),
          b + ": M * I is the hull of the image");
}

/// The constructor and the operations refuse wrong arguments; each message names the function the
/// user called.
void operations_refuse() {
    // an interval and a batch of two 1-D intervals, of widths 1 and 3
    const Interval I(Tensor({0.0, 0.0}), Tensor({1.0, 1.0}));
    const Interval B(Tensor({{0.0}, {0.0}}), Tensor({{1.0}, {3.0}}));
    const Error::Id size = Error::dimension_mismatch, value = Error::wrong_value;
    test::refuses_all({
        {"undefined bounds", [] { Interval(Tensor(), Tensor()); },
         Error::wrong_input_in_constructor, "Interval"},
        {"inf above sup", [] { Interval(Tensor({1.0}), Tensor({0.0})); },
         Error::wrong_input_in_constructor, "Interval"},
        {"a negative factor", [&] { I.enlarge(Tensor({-1.0, 1.0})); }, value, "Interval.enlarge"},
        {"a batch, empty in one member only",
         [&] { B.mink_diff(Interval(Tensor({-1.0}), Tensor({1.0}))); }, Error::not_supported,
         "Interval.mink_diff"},
        {"a base of another shape", [&] { Interval::power(Tensor({1.0, 2.0, 3.0}), I); }, size,
         "Interval.power"},
        {"quad_map with Q of another size", [&] { I.quad_map({Tensor::ones({3, 3})}); }, size,
         "Interval.quad_map"},
        {"stack of none", [] { Interval::stack({}); }, value, "Interval.stack"},
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        sums_and_translations(b);
        numbers_scale_and_a_negative_one_swaps_the_bounds(b);
        a_matrix_maps_the_box(b);
    });
    operations_refuse();
    return test::finish("interval operators");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
