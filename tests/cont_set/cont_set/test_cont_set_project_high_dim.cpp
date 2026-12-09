// test_cont_set_project_high_dim - ContSet::project_high_dim: a set embedded in more dimensions

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/projectHighDim.m
// CORA: contSet/@contSet/projectHighDim_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "unregistered_set.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The coordinates move to proj and the others are zero: by the interval's own rule and by the
/// selection matrix of the generic one.
void the_embedding(const std::string &b) {
    const Interval I(vec({1.0, 3.0}), vec({2.0, 4.0}));
    const Zonotope Z(vec({1.0, 2.0}), Tensor::from_data({0.5, 0.0, 0.0, 0.25}, {2, 2}));
    const Set RI = static_cast<const ContSet &>(I).project_high_dim(4, {2, 0});
    check(test::close(RI.as<Interval>().inf(), {3.0, 0.0, 1.0, 0.0}) &&
              test::close(RI.as<Interval>().sup(), {4.0, 0.0, 2.0, 0.0}),
          b + ": an interval");
    const Set RZ = static_cast<const ContSet &>(Z).project_high_dim(4, {2, 0});
    check(RZ.is<Zonotope>() &&
              test::close(RZ.as<Zonotope>().center().expand_dims(-1), {2.0, 0.0, 1.0, 0.0}) &&
              test::close(RZ.as<Zonotope>().generators().matrix_transpose(),
                          {0.0, 0.25, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0}),
          b + ": a zonotope");
    check(static_cast<const ContSet &>(Z).project_high_dim(2, {0, 1}).get().dim() == 2,
          b + ": the same dimension");
}

/// A smaller space, a wrong number of coordinates and a coordinate outside are refused; a class
/// without the map raises noops; the checks off skip the checks.
void errors_and_their_switch() {
    const Zonotope Z(vec({1.0, 2.0}), Tensor::from_data({0.5, 0.0, 0.0, 0.25}, {2, 2}));
    const ContSet &S = Z;
    check(test::raises([&] { S.project_high_dim(1, {0, 0}); }, Error::wrong_value), "N below n");
    check(test::raises([&] { S.project_high_dim(3, {0}); }, Error::wrong_value), "one coordinate");
    check(test::raises([&] { S.project_high_dim(3, {0, 3}); }, Error::wrong_value), "past N");
    check(test::raises([] { test::UnregisteredSet().project_high_dim(3, {0, 1}); }, Error::noops),
          "noops");
    ChecksScope off(false);
    check(S.project_high_dim(3, {0, 2}).get().dim() == 3, "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(the_embedding);
    errors_and_their_switch();
    return test::finish("cont_set project_high_dim");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
