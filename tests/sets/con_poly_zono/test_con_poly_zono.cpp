// test_con_poly_zono - ConPolyZono: the constructors, the conversions and the predicates
//
// The known set (con_poly_zono_testing.h) has its fields, its center and a factor point that meets
// its row; the conversions of an interval, the origin and the empty set are what they say, isequal
// and representsa decide on the stored data, and a wrong operand is refused. The bit-exact rows are
// tests/global/oracle/test_lean_con_poly_zono*.cpp; one file per operation tests the others.

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/conPolyZono.m
// CORA: contSet/@conPolyZono/origin.m
// CORA: contSet/@conPolyZono/empty.m
// CORA: contSet/@conPolyZono/dim.m
// CORA: contSet/@conPolyZono/center.m
// CORA: contSet/@conPolyZono/isequal.m
// CORA: contSet/@conPolyZono/representsa_.m
// CORA: contSet/@conPolyZono/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace test::cpz;
using test::check;
using test::close;


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The operations refuse wrong arguments; each message names the operation the user called.
void operations_refuse() {
    // a set with constraints, and sets of one and three dimensions from zonotopes
    const ConPolyZono S = known();
    const ConPolyZono one(Zonotope(Tensor({0.0}), Tensor({{1.0}})));
    const ConPolyZono three(Zonotope(Tensor({0.0, 0.0, 0.0}), Tensor({{1.0, 0.0, 0.0}})));
    test::refuses_all({
        {"exact_plus of other dimensions", [&] { one.exact_plus(three); },
         Error::dimension_mismatch, "ConPolyZono.exact_plus"},
        {"get_subset at the empty interval",
         [&] { one.get_subset(one.ids()[0], Interval::empty(1)); }, Error::wrong_value,
         "ConPolyZono.get_subset"},
        {"plus of other dimensions", [&] { one.plus(three); }, Error::dimension_mismatch,
         "ConPolyZono.plus"},
        {"an unknown contractor unchecked",
         [&] {
             const ChecksScope off(false);
             S.zonotope("bogus");
         },
         Error::wrong_value, "ConPolyZono.zonotope"},
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &bk) {
        const ConPolyZono S = known();
        check(S.dim() == 2 && close(S.center(), {1.0, 0.0}, 0), bk + ": the dimension, the center");
        check(S.constraints().contains(Tensor::from_data(kA0, {1, 2}), 1e-12),
              bk + ": a0 meets the row");
        check(S.ids() == std::vector<int64_t>{1, 2} && S.constraints().num_rows() == 1,
              bk + ": the identifiers and the rows");
        // the conversions
        check(in_box(ConPolyZono(Interval(test::vec({-1.0, 0.0}), test::vec({1.0, 2.0}))),
                     {1.0, 2.0}),
              bk + ": the interval as a set");
        const Zonotope Z(test::vec({1.0, 2.0}), Tensor::from_data({1, 0, 0, 1}, {2, 2}));
        check(ConPolyZono(Z).generators().shape()[0] == 2 && ConPolyZono(Z).ids().size() == 2,
              bk + ": a zonotope's generators dependent");
        check(ConPolyZono(S.poly_zonotope()).constraints().num_rows() == 0,
              bk + ": a polynomial zonotope has no rows");
        // the predicates
        check(S.isequal(S) && !S.isequal(S + test::vec({1.0, 0.0})), bk + ": isequal");
        check(!S.representsa("point") && ConPolyZono::origin(2).representsa("point") &&
                  ConPolyZono::empty(2).representsa("emptySet"),
              bk + ": representsa");
        check(!S.display().empty(), bk + ": display");
    });
    check(
        test::raises([] { (void)known().plus(ConPolyZono::origin(3)); }, Error::dimension_mismatch),
        "plus: another dimension");
    check(test::raises([] { (void)known().representsa("zonotope"); }, Error::not_supported),
          "representsa: an unsupported type");
    operations_refuse();
    return test::finish("con_poly_zono");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
