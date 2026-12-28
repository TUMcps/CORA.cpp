// test_interval_spectra_shadow - the spectrahedral shadow of the class Interval
//
//   HAND       a box by its factors; a quarter plane by the coordinates, where CORA fails; no
//   points ERROR      an interval matrix

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@interval/spectraShadow.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/spectra_testing.h"
#include "testing.h"

#include <cstddef>
#include <limits>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    const SpectraShadow box = Interval(vec({0.0, 2.0}), vec({2.0, 2.0})).spectra_shadow();
    check(test::holds(box, std::vector<double>(std::size_t(box.num_generators()), 1.0)) &&
              close(test::point(box, std::vector<double>(std::size_t(box.num_generators()), 1.0)),
                    {2.0, 2.0}),
          "a corner of a box");
    // without bounds the variables are the coordinates
    const double inf = std::numeric_limits<double>::infinity();
    const SpectraShadow quarter = Interval(vec({1.0, -inf}), vec({inf, 2.0})).spectra_shadow();
    check(test::holds(quarter, {9.0, -9.0}) && !test::holds(quarter, {0.9, 0.0}) &&
              !test::holds(quarter, {1.0, 2.1}),
          "a quarter plane");
    check(!test::holds(Interval::empty(1).spectra_shadow(), {0.0}), "the empty interval");
    check(test::raises([] { Interval(Tensor({{0.0}}), Tensor({{1.0}})).spectra_shadow(); },
                       Error::not_supported),
          "refused: an interval matrix");
    ChecksScope off(false);
    check(test::holds(Interval(vec({0.0}), vec({1.0})).spectra_shadow(), {1.0}),
          "valid with checks off");
    return test::finish("interval spectra_shadow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
