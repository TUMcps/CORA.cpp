// test_lean_markov_chain - the Markov chain and the cells of a box against CORALean
//
// CORALean runs CORA.cpp's sums and comparisons once, generic in the scalar, and proves at the
// reals that they are its exact definitions: the cells that meet a box, the stored columns of a
// chain, the column that build writes, the longer step and the matrices on the pairs. A
// certificate of the kind `reals`.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: discrDynamics/@partition/intersectingCells.m [reals]
// ORACLE: discrDynamics/@markovchain/markovchain.m [reals]
// ORACLE: discrDynamics/@markovchain/build.m [reals]
// ORACLE: discrDynamics/@markovchain/build4road.m [reals]
// ORACLE: discrDynamics/@markovchain/stretch.m [reals]
// ORACLE: discrDynamics/@markovchain/convertTransitionMatrix.m [reals]


// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
namespace oracle = test::oracle;
using oracle::wire;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kTolerance = 1e-12; ///< CORA.cpp's tolerance of a cell

/// The dividers of a grid of two dimensions.
Tensor aux_bounds() { return Tensor({{-1.0, 2.0}, {0.0, 1.0}}); }

/// The dividers of the partition as operands.
std::vector<lean::Tensor> aux_dividers(const Partition &C) {
    std::vector<lean::Tensor> out;
    for (const std::vector<double> &d : C.dividers()) {
        out.emplace_back(Tensor::from_data(d, {int64_t(d.size()), 1}));
    }
    return out;
}

/// Columns of states - 1 cells and the outside, shares that round, and a column without any.
SparseMatrix aux_matrix(oracle::Random &rnd, int64_t states) {
    std::vector<double> data(std::size_t(states * states), 0.0);
    for (int64_t j = 0; j < states; ++j) {
        double sum = 0;
        std::vector<double> column(static_cast<std::size_t>(states), 0.0);
        for (int64_t i = 0; i < states; ++i) {
            column[std::size_t(i)] = rnd.uniform(0.0, 1.0) < 0.5 ? rnd.uniform(0.0, 1.0) : 0.0;
            sum += column[std::size_t(i)];
        }
        // every column has an entry, so that a longer step can pass every state
        if (sum == 0) {
            column[std::size_t(j)] = sum = 1;
        }
        for (int64_t i = 0; i < states; ++i) {
            data[std::size_t(i * states + j)] = column[std::size_t(i)] / sum;
        }
    }
    return SparseMatrix::from_dense(Tensor::from_data(data, {states, states}));
}

/// The dense matrix of the columns of a reply.
std::vector<double> aux_dense(const std::vector<lean::Reply> &columns, std::size_t states) {
    std::vector<double> out(states * states, 0.0);
    for (std::size_t j = 0; j < columns.size() && j < states; ++j) {
        const auto rows = columns[j].get<std::vector<int64_t>>("states");
        const auto values = columns[j].get<std::vector<std::string>>("values");
        for (std::size_t k = 0; k < rows.size() && k < values.size(); ++k) {
            out[std::size_t(rows[k]) * states + j] = lean::Tensor::decode(values[k]);
        }
    }
    return out;
}

/// The matrices of the chain, of every input, against those of the reply.
void aux_same_chain(const std::string &what, const MarkovChain &chain, const lean::Reply &reply) {
    // both matrices of every input, dense
    const auto T = reply.list("T"), OT = reply.list("OT");
    test::check(int64_t(T.size()) == chain.nr_of_inputs() && T.size() == OT.size(),
                what + ": as many inputs");
    const auto states = std::size_t(chain.nr_of_states());
    // input by input
    for (int64_t u = 0; u < chain.nr_of_inputs() && std::size_t(u) < T.size(); ++u) {
        test::check(chain.T(u).dense().data() ==
                        aux_dense(T[std::size_t(u)].list("columns"), states),
                    what + ": T");
        test::check(chain.OT(u).dense().data() ==
                        aux_dense(OT[std::size_t(u)].list("columns"), states),
                    what + ": OT");
    }
}

void aux_intersecting_cells(oracle::Random &rnd) {
    const Partition C(
        Interval(aux_bounds().slice(1, 0, 1).squeeze(1), aux_bounds().slice(1, 1, 2).squeeze(1)),
        {3, 2});
    std::vector<Interval> boxes{Interval(Tensor({0.0, 0.5}), Tensor({1.0, 0.5})),
                                Interval(Tensor({-3.0, 0.2}), Tensor({-2.0, 0.3})),
                                Interval(Tensor({1.5, 0.9}), Tensor({2.5, 1.5}))};
    for (int i = 0; i < 6; ++i) {
        const Tensor c = rnd.point(2), r = rnd.point(2).abs();
        boxes.emplace_back(c - r, c + r);
    }
    // every box against the oracle
    for (const Interval &I : boxes) {
        const IntersectingCells mine = C.intersecting_cells(I);
        const lean::Reply reply =
            lean::ask("partition.intersectingCells", {{"dividers", aux_dividers(C)},
                                                      {"I", lean::Interval(I)},
                                                      oracle::number("tol", kTolerance)});
        // CORALean counts the cells from 1, the outside is 0
        std::vector<int64_t> cells = reply.get<std::vector<int64_t>>("cells");
        for (int64_t &c : cells) {
            c -= 1;
        }
        test::check(mine.cells == cells, "intersectingCells: cells");
        std::vector<std::vector<int64_t>> segments =
            reply.get<std::vector<std::vector<int64_t>>>("segments");
        for (auto &row : segments) {
            for (int64_t &k : row) {
                k -= 1;
            }
        }
        if (!cells.empty() && cells.back() == -1) {
            segments.emplace_back(2, -1);
        }
        test::check(mine.segments == segments, "intersectingCells: segments");
    }
}

void aux_chain(oracle::Random &rnd) {
    const Partition C(Interval(Tensor({0.0}), Tensor({3.0})), {3});
    const int64_t states = C.nr_of_cells() + 1;
    // enough inputs that the order of the sum of their weights shows
    std::vector<SparseMatrix> T, OT;
    for (int u = 0; u < 9; ++u) {
        T.push_back(aux_matrix(rnd, states));
        OT.push_back(aux_matrix(rnd, states));
    }
    const MarkovChain chain(C, T, OT);
    Json ends = Json::array(), over = Json::array();
    for (std::size_t u = 0; u < T.size(); ++u) {
        ends.push(wire(T[u].dense()));
        over.push(wire(OT[u].dense()));
    }
    const auto matrices = [&](const char *key, const Json &list) {
        return lean::Operand{key, lean::Wire(list, oracle::dtype())};
    };
    // 1. the stored columns
    aux_same_chain("markovchain", chain,
                   lean::ask("markovChain.markovchain", {{"dividers", aux_dividers(C)},
                                                         {"states", states},
                                                         matrices("T", ends),
                                                         matrices("OT", over)}));
    // 2. a longer step
    for (const int64_t factor : {1, 3, 6}) {
        aux_same_chain("stretch", chain.stretch(factor),
                       lean::ask("markovChain.stretch", {{"states", states},
                                                         matrices("T", ends),
                                                         matrices("OT", over),
                                                         {"factor", factor}}));
    }
    // 3. the matrices on the pairs
    for (const double gamma : {0.3, 2.0, 0.1}) {
        // the four matrices of the joint chain
        const JointChain joint = chain.joint(gamma);
        const lean::Reply reply =
            lean::ask("markovChain.convertTransitionMatrix", {{"states", states},
                                                              matrices("T", ends),
                                                              matrices("OT", over),
                                                              oracle::number("gamma", gamma)});
        // each of them entry by entry
        oracle::check("joint T", joint.T.dense(), reply.get<lean::Tensor>("T"));
        oracle::check("joint OT", joint.OT.dense(), reply.get<lean::Tensor>("OT"));
        oracle::check("joint gamma", joint.gamma.dense(), reply.get<lean::Tensor>("Gamma"));
        oracle::check("joint proj", joint.projection.dense(), reply.get<lean::Tensor>("projMat"));
    }
}

void aux_build(oracle::Random &rnd) {
    const Partition C(Interval(Tensor({0.0, 0.0}), Tensor({3.0, 2.0})), {3, 2});
    MarkovChain chain(C);
    const Tensor ends = rnd.matrix(7, 2) + 1.0, during = rnd.matrix(11, 2) + 1.5;
    chain.build(ends, during, 0, 2);
    const lean::Reply reply = lean::ask("markovChain.build", {{"dividers", aux_dividers(C)},
                                                              {"ends", lean::Tensor(ends)},
                                                              {"during", lean::Tensor(during)},
                                                              oracle::number("tol", kTolerance)});
    const auto states = std::size_t(chain.nr_of_states());
    // the column of state 3 of both matrices
    for (const auto &[key, matrix] :
         {std::pair{"T", chain.T(0).dense()}, std::pair{"OT", chain.OT(0).dense()}}) {
        std::vector<double> mine = matrix.slice(1, 3, 4).data(), theirs(states, 0.0);
        const lean::Reply column = reply.member(key);
        const auto rows = column.get<std::vector<int64_t>>("states");
        const auto values = column.get<std::vector<std::string>>("values");
        for (std::size_t k = 0; k < rows.size() && k < values.size(); ++k) {
            theirs[std::size_t(rows[k])] = lean::Tensor::decode(values[k]);
        }
        test::check(mine == theirs, std::string("build: ") + key);
    }
}

/// The columns of a cell copied along the positions (`MarkovChain.shiftColumn_keeps`).
void aux_build4road(oracle::Random &rnd) {
    const Partition C(Interval(Tensor({0.0, 0.0}), Tensor({4.0, 2.0})), {4, 2});
    MarkovChain chain(C);
    // points that reach over the positions and past the end of the road
    const Tensor ends = rnd.matrix(9, 2) + 2.0, during = rnd.matrix(13, 2) + 1.0;
    const int64_t cell = 4;
    chain.build4road(ends, during, 0, cell);
    const lean::Reply reply =
        lean::ask("markovChain.build4road", {{"dividers", aux_dividers(C)},
                                             {"ends", lean::Tensor(ends)},
                                             {"during", lean::Tensor(during)},
                                             oracle::number("tol", kTolerance),
                                             {"cell", cell}});
    for (const auto &[key, matrix] :
         {std::pair{"T", chain.T(0).dense()}, std::pair{"OT", chain.OT(0).dense()}}) {
        oracle::check(std::string("build4road: ") + key, matrix.slice(1, cell + 1, cell + 5),
                      reply.get<lean::Tensor>(key));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("markovChain.stretch")) {
        return test::finish("lean markov chain");
    }
    oracle::run("partition.intersectingCells", aux_intersecting_cells);
    oracle::run("markovChain.stretch", aux_chain);
    oracle::run("markovChain.build", aux_build);
    oracle::run("markovChain.build4road", aux_build4road);
    return test::finish("lean markov chain");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
