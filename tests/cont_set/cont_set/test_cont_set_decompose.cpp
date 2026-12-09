// test_cont_set_decompose - ContSet::decompose: the projections onto blocks of coordinates

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/decompose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A three-dimensional set splits into a block of two coordinates and one of one; a single block
/// is a projection too.
void decompose_projects_each_block(const std::string &b) {
    const Interval I(vec({-1.0, 0.0, 2.0}), vec({1.0, 2.0, 5.0}));
    const Zonotope Z(vec({1.0, 2.0, 3.0}), Tensor::from_data({1, 0, 0, 0, 1, 1}, {2, 3}));
    const std::vector<Set> parts = static_cast<const ContSet &>(I).decompose({{0, 1}, {2, 2}});
    check(parts.size() == 2 && parts[0].as<Interval>().dim() == 2 &&
              test::close(parts[0].as<Interval>().sup(), {1.0, 2.0}) &&
              test::close(parts[1].as<Interval>().inf(), {2.0}),
          b + ": the blocks of an interval");
    const std::vector<Set> zs = static_cast<const ContSet &>(Z).decompose({{1, 2}, {0, 0}});
    check(zs.size() == 2 &&
              test::close(zs[0].as<Zonotope>().center().expand_dims(-1), {2.0, 3.0}) &&
              test::close(zs[1].as<Zonotope>().center().expand_dims(-1), {1.0}) &&
              zs[0].as<Zonotope>().generators().matrix_transpose().shape()[0] == 2,
          b + ": the blocks of a zonotope");
    const std::vector<Set> one = static_cast<const ContSet &>(I).decompose({{0, 2}});
    check(one.size() == 1 && one[0].as<Interval>().dim() == 3, b + ": one block");
}

/// Blocks outside the set or none are refused; the checks off skip the check.
void errors_and_their_switch() {
    const Interval I(vec({0.0, 0.0, 0.0}), vec({1.0, 1.0, 1.0}));
    const ContSet &S = I;
    check(test::raises([&] { S.decompose({{1, 3}}); }, Error::wrong_value), "block past the end");
    check(test::raises([&] { S.decompose({{2, 1}}); }, Error::wrong_value), "first after last");
    check(test::raises([&] { S.decompose({}); }, Error::wrong_value), "no block");
    ChecksScope off(false);
    check(S.decompose({{0, 1}}).size() == 1, "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(decompose_projects_each_block);
    errors_and_their_switch();
    return test::finish("cont_set decompose");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
