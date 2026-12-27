// test_lean_partition - the cells of Partition against the CORALean oracle
//
// Random dividers in one to four dimensions, evenly cut boxes and one with a single segment: the
// number of cells, the segments of every cell and back, the boxes, polytopes, zonotopes and centers
// of all cells and of chosen ones, bit for bit. Numbers that are no cell are left out (no center at
// all) and segments out of range have no cell. CORALean counts cells and segments from 1.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: discrDynamics/@partition/cellCenter.m
// ORACLE: discrDynamics/@partition/cellIndices.m
// ORACLE: discrDynamics/@partition/cellIntervals.m
// ORACLE: discrDynamics/@partition/cellPolytopes.m
// ORACLE: discrDynamics/@partition/cellSegments.m
// ORACLE: discrDynamics/@partition/cellZonotopes.m
// ORACLE: discrDynamics/@partition/nrOfCells.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using cora::dynamics::Partition;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Cells = std::optional<std::vector<int64_t>>;

/// The indices plus one, as CORA counts.
std::vector<int64_t> aux_from_one(std::vector<int64_t> indices) {
    for (int64_t &i : indices) {
        ++i;
    }
    return indices;
}

/// The request's dividers, and its cells if any are given.
std::vector<lean::Operand> aux_operands(const Partition &C, const Cells &cells = std::nullopt) {
    std::vector<lean::Tensor> dividers;
    for (const std::vector<double> &d : C.dividers()) {
        dividers.emplace_back(Tensor::from_data(d, {int64_t(d.size()), 1}));
    }
    std::vector<lean::Operand> operands{{"dividers", dividers}};
    if (cells) {
        operands.push_back({"cells", aux_from_one(*cells)});
    }
    return operands;
}

/// Our sets against the oracle's list.
template <class A, class B>
void aux_check_sets(const std::vector<A> &mine, const std::vector<B> &theirs) {
    test::check(mine.size() == theirs.size(), "as many cells");
    for (std::size_t i = 0; i < mine.size() && i < theirs.size(); ++i) {
        oracle::check(mine[i], theirs[i]);
    }
}

/// The boxes, polytopes, zonotopes and centers of the cells, all without a list.
void aux_check_cells(const Partition &C, const Cells &cells) {
    const std::vector<lean::Operand> operands = aux_operands(C, cells);
    // the boxes
    const std::vector<Interval> boxes = C.cell_intervals(cells);
    const std::vector<lean::Reply> theirs =
        lean::ask("partition.cellIntervals", operands).list("Is");
    test::check(boxes.size() == theirs.size(), "as many boxes");
    for (std::size_t i = 0; i < boxes.size() && i < theirs.size(); ++i) {
        oracle::check(boxes[i].inf(), theirs[i].get<lean::Tensor>("inf"));
        oracle::check(boxes[i].sup(), theirs[i].get<lean::Tensor>("sup"));
    }
    // the same boxes in the other two forms
    aux_check_sets(
        C.cell_polytopes(cells),
        lean::ask("partition.cellPolytopes", operands).get<std::vector<lean::Polytope>>("Ps"));
    aux_check_sets(
        C.cell_zonotopes(cells),
        lean::ask("partition.cellZonotopes", operands).get<std::vector<lean::Zonotope>>("Zs"));
}

/// The centers of the cells; the oracle encloses them, at nearest in a box of one point.
void aux_check_centers(const Partition &C, const std::vector<int64_t> &cells) {
    const std::vector<Tensor> centers = C.cell_center(cells);
    const std::vector<lean::Reply> theirs =
        lean::ask("partition.cellCenter", aux_operands(C, cells)).list("Is");
    test::check(centers.size() == theirs.size(), "as many centers");
    for (std::size_t i = 0; i < centers.size() && i < theirs.size(); ++i) {
        oracle::check(centers[i], theirs[i].get<lean::Tensor>("inf"));
        oracle::check(centers[i], theirs[i].get<lean::Tensor>("sup"));
    }
}

/// The numbers and the segments of the cells, there and back, and segments that are none.
void aux_check_numbers(const Partition &C, const std::vector<int64_t> &all) {
    oracle::check(C.nr_of_cells(),
                  lean::ask("partition.nrOfCells", aux_operands(C)).get<int64_t>("value"));
    std::vector<std::vector<int64_t>> rows = C.cell_segments(all), wire;
    const auto theirs = lean::ask("partition.cellSegments", aux_operands(C, all))
                            .get<std::vector<std::vector<int64_t>>>("segments");
    test::check(rows.size() == theirs.size(), "as many rows of segments");
    for (std::size_t i = 0; i < rows.size() && i < theirs.size(); ++i) {
        test::check(aux_from_one(rows[i]) == theirs[i], "the segments of a cell");
    }
    // one segment below the first and one past the last of each dimension
    const std::vector<int64_t> count = C.nr_of_segments();
    for (std::size_t j = 0; j < count.size(); ++j) {
        for (const int64_t s : {int64_t(-1), count[j]}) {
            rows.emplace_back(count.size(), 0);
            rows.back()[j] = s;
        }
    }
    for (const std::vector<int64_t> &row : rows) {
        wire.push_back(aux_from_one(row));
    }
    std::vector<lean::Operand> operands = aux_operands(C);
    operands.push_back({"segments", wire});
    // no cell is -1 here and 0 there
    test::check(aux_from_one(C.cell_indices(rows)) ==
                    lean::ask("partition.cellIndices", operands).get<std::vector<int64_t>>("cells"),
                "the cells of the segments");
}

/// Every operation on one partition.
void aux_check(const Partition &C) {
    std::vector<int64_t> all(static_cast<std::size_t>(C.nr_of_cells()));
    for (std::size_t c = 0; c < all.size(); ++c) {
        all[c] = int64_t(c);
    }
    const int64_t last = all.back();
    aux_check_numbers(C, all);
    aux_check_cells(C, std::nullopt);
    aux_check_centers(C, all);
    // chosen cells in any order, with repetitions, then with a number that is no cell
    const std::vector<int64_t> some{last, 0, last / 2, 0};
    aux_check_cells(C, some);
    aux_check_centers(C, some);
    aux_check_cells(C, std::vector<int64_t>{0, last + 1, last});
    aux_check_centers(C, {0, last + 1});
    aux_check_cells(C, std::vector<int64_t>{});
}

/// Random increasing dividers: `counts[j]` segments in dimension j.
Partition aux_random(oracle::Random &rnd, const std::vector<int> &counts) {
    std::vector<std::vector<double>> dividers;
    for (const int count : counts) {
        std::vector<double> d{rnd.scalar()};
        for (int k = 0; k < count; ++k) {
            d.push_back(d.back() + 0.01 + std::abs(rnd.scalar()));
        }
        dividers.push_back(d);
    }
    return Partition(dividers);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("partition.cellIntervals", [](oracle::Random &rnd) {
        for (const std::vector<int> &counts : std::vector<std::vector<int>>{
                 {1}, {5}, {1, 1}, {3, 2}, {1, 4}, {2, 3, 2}, {2, 1, 2, 3}}) {
            aux_check(aux_random(rnd, counts));
        }
        // the even cut of a box
        aux_check(Partition(rnd.box(2), {3, 7}));
    });
    return test::finish("lean partition");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
