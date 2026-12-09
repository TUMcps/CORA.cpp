// test_zonotope_con_poly_zono - Zonotope::con_poly_zono: the zonotope as a ConPolyZono

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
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

/// Every generator is dependent with a factor of its own, numbered from 1; none is independent and
/// no row constrains the factors.
void identity_exponents(const std::string &b) {
    const Zonotope Z(vec({1.0, -1.0}), Tensor({{1.0, 0.0}, {0.5, 2.0}, {0.0, 3.0}}));
    const ConPolyZono S = Z.con_poly_zono();
    check(close(S.c(), {1, -1}, 0) && close(S.generators(), {1, 0, 0.5, 2, 0, 3}, 0),
          b + ": the center and the generators of the zonotope");
    check(S.independent_generators().shape() == std::vector<int64_t>({0, 2}),
          b + ": no independent generators");
    check(S.exponents() == Exponents({{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}) && S.ids().size() == 3 &&
              S.ids()[1] == S.ids()[0] + 1 && S.ids()[2] == S.ids()[0] + 2,
          b + ": the identity exponents on new factors");
    check(S.A().shape()[0] == 0, b + ": no constraint row");
    check(S.isequal(ConPolyZono(Z)), b + ": the constructor gives the same set");
}

/// A batch is refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const Zonotope batch(Tensor::zeros({2, 2}), Tensor::zeros({2, 1, 2}));
    check(test::raises([&] { batch.con_poly_zono(); }, Error::dimension_mismatch),
          "con_poly_zono: a batch");
    const Zonotope Z(vec({0.0, 1.0}), Tensor({{1.0, 0.5}, {0.0, 2.0}}));
    const ConPolyZono on = Z.con_poly_zono();
    ChecksScope off(false);
    check(Z.con_poly_zono().isequal(on), "con_poly_zono: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { identity_exponents(b); });
    checks_and_their_switch();
    return test::finish("zonotope con_poly_zono");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
