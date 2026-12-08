// test_fullspace_enclose_points - fullspace enclose_points: the whole space of the points'
//
// dimension

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void enclose_points_takes_the_number_of_rows(const std::string &b) {
    const Tensor points = Tensor::from_data({1, 3, 5, 2, 4, 6}, {2, 3});
    const Fullspace F = Fullspace::enclose_points(points);
    check(F.dim() == 3, b + ": three coordinates");
    check(F.contains(Interval(points, points)), b + ": the points are in it");
    check(Fullspace::enclose_points(Tensor::zeros({2, 4, 3})).dim() == 3,
          b + ": a batch of points");
}

/// Points that are no matrix are refused; the checks off give the same answer elsewhere.
void checks_and_their_switch() {
    check(test::raises([] { Fullspace::enclose_points(Tensor::zeros({3})); }, Error::wrong_value),
          "enclose_points: a flat array");
    ChecksScope off(false);
    check(Fullspace::enclose_points(Tensor::zeros({2, 2})).dim() == 2,
          "enclose_points: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(enclose_points_takes_the_number_of_rows);
    checks_and_their_switch();
    return test::finish("fullspace enclose_points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
