// test_markov_chain_build_reach - the transitions from a cell by reachable sets
//
//   HAND       a box that moves by 0.5: the shares at the end and over the step; two branches with
//              the volumes 1 : 3, and with weights
//   STATED PROPERTY  every column built is a probability
//   ERROR      a set without volume, weights that do not add up, no sets

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/build_reach.m
// CORA: discrDynamics/@markovchain/private/priv_transitionFraction.m
// CORA: discrDynamics/@markovchain/private/priv_transitionProbability_reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using namespace cora::sets;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The cells [0, 1] and [1, 2] in both dimensions.
Partition aux_field() { return Partition(Tensor({{0.0, 2.0}, {0.0, 2.0}}), {2, 2}); }

/// The box of the radius r around (0.5, 0.5) moved by 0.5 along x in two steps.
ReachSet<> aux_reach(double r) {
    const LinearSys sys(Tensor({{0.0, 0.0}, {0.0, 0.0}}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    return sys.reach({.initial_set = Zonotope(vec({0.5, 0.5}), Tensor({{r, 0.0}, {0.0, r}})),
                      .input_set = Zonotope(vec({0.5, 0.0}), Tensor::zeros({0, 2})),
                      .t_final = 1},
                     alg::Standard{.time_step = 0.5});
}

/// The transitions from cell 0 with input 0.
Tensor aux_first(const SparseMatrix &M) { return M.dense().slice(1, 1, 2).squeeze(1); }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    MarkovChain chain(aux_field());
    // half of the box crosses; over the second step 0.45 of 0.65 are in the first cell
    chain.build_reach({aux_reach(0.2)}, 0, 0);
    check(close(aux_first(chain.T(0)), {0.0, 0.5, 0.5, 0.0, 0.0}), "at the end");
    const double first = (1 + 0.45 / 0.65) / 2;
    check(close(aux_first(chain.OT(0)), {0.0, first, 1 - first, 0.0, 0.0}), "over the step");
    // two branches: one stays in cell 0, one of three times its volume in cell 3
    ReachSet<> A, B;
    A.time_point = {Zonotope(vec({0.5, 0.5}), Tensor({{0.1, 0.0}, {0.0, 0.1}}))};
    B.time_point = {Zonotope(vec({1.5, 1.5}), Tensor({{0.3, 0.0}, {0.0, 0.1}}))};
    A.time_interval = A.time_point;
    B.time_interval = B.time_point;
    chain.build_reach({A, B}, 1, 0);
    check(close(aux_first(chain.T(1)), {0.0, 0.25, 0.0, 0.0, 0.75}), "by the volumes");
    chain.build_reach({A, B}, 1, 0, {{0.5, 0.5}});
    check(close(aux_first(chain.OT(1)), {0.0, 0.5, 0.0, 0.0, 0.5}), "by the weights");
    // a box that leaves the state space
    chain.build_reach({aux_reach(0.6)}, 0, 1);
    check(close(chain.T(0).dense().sum(0).slice(0, 0, 3), {1.0, 1.0, 1.0}) &&
              close(chain.T(0).dense().data()[2], 1.0 / 12),
          "the columns are probabilities, a part is outside");
    // errors
    check(test::raises([&] { chain.build_reach({aux_reach(0)}, 0, 0); }, Error::not_supported) &&
              test::raises([&] { chain.build_reach({A, B}, 0, 0, {{0.5, 0.6}}); },
                           Error::wrong_value) &&
              test::raises([&] { chain.build_reach({}, 0, 0); }, Error::dimension_mismatch) &&
              test::raises([&] { chain.build_reach({A}, 0, 9); }, Error::out_of_domain),
          "refused: no volume, the sum 1.1, no sets, cell 9");
    ChecksScope off(false);
    chain.build_reach({A}, 0, 0);
    check(close(aux_first(chain.T(0)), {0.0, 1.0, 0.0, 0.0, 0.0}), "valid with checks off");
    return test::finish("markov_chain build_reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
