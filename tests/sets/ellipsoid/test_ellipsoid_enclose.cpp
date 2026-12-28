// test_ellipsoid_enclose - Ellipsoid::enclose: the checks of the outer union, which needs a solver

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/set.h"
#include "testing.h"

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The enclosure holds both sets and is the outer union; the image has the form M Eplus.
void enclose_known(const std::string &b) {
    const Ellipsoid E(Tensor({{4.0, 0.0}, {0.0, 1.0}})),
        E2(vec({1.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const Ellipsoid R = E.enclose(E2);
    check(R.contains(E, "exact", 1e-9) && R.contains(E2, "exact", 1e-9) && R.isequal(E.unite(E2)),
          b + ": two ellipsoids");
    const Tensor M({{2.0, 1.0}, {1.0, 1.0}});
    check(E.enclose(M, E2).contains(E2.linear_map(M), "exact", 1e-9), b + ": E and M Eplus");
    const Tensor wide({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}});
    check(E.enclose(wide, Ellipsoid(Tensor::eye(3))).contains(E, "exact", 1e-9),
          b + ": Eplus of another dimension, M (n, m)");
    // through the interface of every set: the class is checked
    const Set S = E;
    check(S->enclose(Set(E2)).is<Ellipsoid>(), b + ": ContSet::enclose");
    check(test::raises([&] { S->enclose(Set(Interval(vec({0.0, 0.0}), vec({1.0, 1.0})))); },
                       Error::noops),
          b + ": an ellipsoid and an interval have no enclose");
}

/// The dimensions, the empty ellipsoid, a batch and the shape of M are refused; with the checks
/// off the same call works.
void checks_and_their_switch() {
    const Ellipsoid E(Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    check(test::raises([&] { E.enclose(Ellipsoid(Tensor({{1.0}}))); }, Error::dimension_mismatch),
          "enclose: the dimensions agree");
    check(test::raises([&] { E.enclose(Ellipsoid::empty(2)); }, Error::empty_set),
          "enclose: the empty ellipsoid");
    check(test::raises([&] { E.enclose(Tensor({{1.0, 0.0}}), E); }, Error::wrong_value),
          "enclose: M is (n, m)");
    check(test::raises([&] { E.enclose(Tensor::eye(2), Ellipsoid::empty(2)); }, Error::empty_set),
          "enclose: Eplus is empty");
    check(
        test::raises([&] { Ellipsoid(Tensor::zeros({2, 2, 2})).enclose(E); }, Error::not_supported),
        "enclose: a batch is not supported");
    ChecksScope off(false);
    check(test::close(E.enclose(E).Q(), E.Q(), 1e-6), "enclose: an ellipsoid and itself");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { enclose_known(b); });
    checks_and_their_switch();
    return test::finish("ellipsoid enclose");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
