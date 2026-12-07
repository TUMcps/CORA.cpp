// test_capsule_enclose - Capsule enclose: a capsule that encloses two capsules

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The one-capsule form is the convex hull, also through the set interface.
void enclose_known(const std::string &b) {
    const Capsule C1(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.5);
    const Capsule C2(vec({4.0, 0.0}), vec({0.0, 1.0}), 0.25);
    check(C1.enclose(C2).isequal(C1.convex_hull(C2), 0.0), b + ": the hull of the two");
    const Set S = C1;
    check(S->enclose(C2).as<Capsule>().isequal(C1.convex_hull(C2), 0.0), b + ": ContSet::enclose");
    check(test::raises([&] { S->enclose(Zonotope(vec({0.0, 0.0}), Tensor({{1.0, 0.0}}))); },
                       Error::noops),
          b + ": another class has no pair");
}

/// The form with a matrix is CORA's wrong one, refused with a reason; its input is checked.
void enclose_matrix_form(const std::string &b) {
    const Capsule C1(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.5);
    const Tensor M({{1.0, 0.0}, {0.0, 1.0}});
    check(test::raises([&] { C1.enclose(M, C1); }, Error::not_supported),
          b + ": enclose(M, Cplus) is not supported");
    check(
        test::raises([&] { C1.enclose(Tensor({{1.0, 0.0, 0.0}}), C1); }, Error::dimension_mismatch),
        b + ": M has the dimensions of C and Cplus");
}

/// Capsules of different dimensions are refused; with the checks off the same call works.
void checks_and_their_switch() {
    const Capsule C1(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.5);
    check(test::raises([&] { C1.enclose(Capsule(vec({1.0}))); }, Error::dimension_mismatch),
          "enclose: the dimensions agree");
    const Capsule on = C1.enclose(C1);
    ChecksScope off(false);
    check(close(C1.enclose(C1).r(), on.r(), 0), "enclose: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        enclose_known(b);
        enclose_matrix_form(b);
    });
    checks_and_their_switch();
    return test::finish("capsule enclose");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
