// priv_join_pieces - runs with a piecewise-constant input: the pieces simulated one after another
//
// The horizon t_final is cut into as many pieces of equal length as there are inputs; piece b
// runs from the ends of piece b - 1 with the constant inputs inputs[b]. The points of the pieces
// are joined, the first point of a later piece (the end of the one before) once.
//
// Syntax:
//           Trajectory T = priv_join_pieces(x0, inputs, t_final, simulate);
//
// Inputs:
//           x0 - the start points as rows (N, n)
//           inputs - per piece the inputs as rows (N, m), or none without input
//           t_final - the horizon, positive
//           simulate - the runs of one piece (SimulatePiece)
//
// Outputs:
//           T - the N runs over [0, t_final]
//
// See also: priv_random_standard, priv_random_gaussian

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the loop over the constant inputs of the samplings, shared

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/dynamics/private/priv_simulate_random.h"

#include <cstddef>
#include <optional>
#include <vector>

namespace cora::dynamics::priv {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Appends the points and times of a piece that starts at `start`; a later piece skips its first
/// point, the end of the piece before.
void aux_append(const Trajectory &T, double start, bool first, std::vector<Tensor> &points,
                std::vector<double> &times) {
    const std::vector<Tensor> p = T.points();
    for (std::size_t k = first ? 0 : 1; k < p.size(); ++k) {
        points.push_back(p[k]);
        times.push_back(start + T.t()[k]);
    }
}

/// The pieces of length `piece` under the inputs, each from the end of the last, appended.
void aux_pieces(const Tensor &x0, const std::vector<std::optional<Tensor>> &inputs, double piece,
                const SimulatePiece &simulate, std::vector<Tensor> &points,
                std::vector<double> &times) {
    Tensor x = x0;
    for (std::size_t b = 0; b < inputs.size(); ++b) {
        const Trajectory T = simulate(x, inputs[b], piece);
        aux_append(T, double(b) * piece, b == 0, points, times);
        x = points.back();
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory priv_join_pieces(const Tensor &x0, const std::vector<std::optional<Tensor>> &inputs,
                            double t_final, const SimulatePiece &simulate) {
    // 1. the length of a piece
    const double piece = t_final / double(inputs.size());
    // 2. the pieces, each from the end of the last, their points joined
    std::vector<Tensor> points;
    std::vector<double> times;
    aux_pieces(x0, inputs, piece, simulate, points, times);
    // 3. the runs
    return Trajectory::from_points(points, times);
}

} // namespace cora::dynamics::priv

// ---------------------------------------  END OF CODE  ---------------------------------------- //
