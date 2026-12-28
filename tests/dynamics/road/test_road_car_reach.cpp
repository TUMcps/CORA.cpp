// test_road_car_reach - the Markov chain of a car from its runs, and the start script
//
//   PROPERTY   the columns of a small model against the same grid moved in closed form
//   HAND       the chain couples into the joint chain; the interaction of start_car_reach
//   ERROR      a grid of one point

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/carReach.m
// CORA: discrDynamics/ProbOccupancyPrediction/start_carReach.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/carReach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "car_fixtures.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/road/car_model.h"
#include "cora/dynamics/road/occupancy.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Four cells of position, velocities up to 20 m/s in four cells, two inputs, with random
/// lengths and accelerations.
CarParameters aux_small() {
    Rng rng(5);
    CarParameters p;
    p.segment_length = rng.uniform(4.5, 6.0);
    p.acceleration = rng.uniform(5.0, 8.0);
    p.deceleration = rng.uniform(5.0, 8.0);
    p.position_segments = 4;
    p.velocity_segments = 4;
    p.input_segments = 2;
    return p;
}

/// The chain of car_reach, built from the closed form instead of the runs.
MarkovChain aux_closed(const CarModel &model) {
    const CarParameters &p = model.parameters;
    MarkovChain chain(model.states);
    // every input and velocity, the runs from the grid of the cell
    for (int64_t input = 0; input < 2; ++input) {
        for (int64_t cell = 0; cell < 4; ++cell) {
            std::vector<double> ends, during;
            for (int i = 0; i < 5; ++i) {
                for (int j = 0; j < 5; ++j) {
                    for (int l = 0; l < 5; ++l) {
                        const double s0 = p.segment_length * i / 4,
                                     v0 = 5.0 * double(cell) + 5.0 * j / 4;
                        const double u = -1.0 + double(input) + 1.0 * l / 4;
                        for (int k = 1; k <= 5; ++k) {
                            const double t = p.t_final * k / 5;
                            const double s = test::car_position(p, s0, v0, u, t);
                            const double v = test::car_velocity(p, v0, u, t);
                            during.insert(during.end(), {s, v});
                            if (k == 5) {
                                ends.insert(ends.end(), {s, v});
                            }
                        }
                    }
                }
            }
            chain.build4road(Tensor::from_data(ends, {125, 2}), Tensor::from_data(during, {625, 2}),
                             input, cell * 4);
        }
    }
    return chain;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const CarModel model = init_car(aux_small());
    const MarkovChain chain = car_reach(model), closed = aux_closed(model);
    for (int64_t u = 0; u < 2; ++u) {
        // the grid has points on the borders of the cells, which may fall either way: 5 of 125
        const Tensor T = chain.T(u).dense() - closed.T(u).dense();
        const Tensor OT = chain.OT(u).dense() - closed.OT(u).dense();
        check(T.abs().max().item() < 0.041, "T as in closed form");
        check(OT.abs().max().item() < 0.041, "OT as in closed form");
        check(close(chain.T(u).dense().sum(0), Tensor::ones({17}), 1e-12), "columns of the sum 1");
    }
    // the joint chain, the script and the refusals
    check(chain.joint(0.2).T.dense().size(0) == 34, "pairs of state and input");
    const CarAbstraction A = start_car_reach(aux_small());
    check(close(A.chain.T(1).dense(), chain.T(1).dense(), 0.0), "the chain of the script");
    check(close(A.interaction, interaction(model.states, model.inputs, 0.5), 0.0),
          "its interaction");
    check(raises([&] { car_reach(model, 1); }, Error::wrong_value), "one point");
    check(raises([&] { car_reach(model, 5, 0); }, Error::wrong_value), "no time step");
    CarParameters wrong = aux_small();
    wrong.position_segments = 0;
    check(raises([&] { start_car_reach(wrong); }, Error::wrong_value), "no cells");
    ChecksScope off(false);
    check(car_reach(model, 2, 1).nr_of_inputs() == 2, "valid with checks off");
    return test::finish("road car_reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
