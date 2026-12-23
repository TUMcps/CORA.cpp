// split_pieces - the pieces of a box of verify and the dimension it is cut at
//
// split_dimension picks the dimension of the largest radius times the mean absolute sensitivity of
// the network's outputs at the center of the box; split_pieces cuts a box in two, level by level,
// at that dimension. The choice only decides where verify cuts: the two halves cover the box for
// any dimension, so a verdict of verify holds for every choice and a poor one costs time.
//
// Raises Error::dimension_mismatch if the box is no single box of the system's dimension.
//
// Syntax:
//           int64_t d = sys.split_dimension(box);
//           std::vector<Interval> P = sys.split_pieces(box, levels);
//
// Inputs:
//           sys - a plant with n states controlled by a neural network
//           box - a box of dimension n
//           levels - the number of levels of cuts
//
// Outputs:
//           d - the dimension to cut
//           P - the 2^levels pieces, the lower halves first
//
// See also: verify, simulate_random

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA splits inside verify.m; the choice of the dimension is a function here.
// CORA.cpp: coracpp/neurNetContrSys/split_rule

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "dynamics/neur_net_contr_sys/private/priv_halves.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of NeurNetContrSys::split_dimension are wrong.
void aux_check_inputs(const NeurNetContrSys &self, const Interval &box) {
    // the box must be a single box of the system's dimension
    if (!(box.elem_rank() == 1 && box.inf().shape() == std::vector<int64_t>({self.dim()}))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("the box must be a single box of the system's dimension"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int64_t NeurNetContrSys::split_dimension(const Interval &box) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, box);
    }

    // 1. the center of the box
    const Tensor center = (box.inf() + box.sup()) * 0.5;
    // 2. the sensitivity of the outputs there
    const Tensor S = nn_.sensitivity(center);
    // 3. the mean absolute sensitivity
    const Tensor weight = S.abs().mean(0, true).squeeze(0);
    // 4. the radius of each dimension times its weight
    const std::vector<double> score = box.half_width().multiply(weight).data();
    // 5. the dimension of the largest score
    return std::max_element(score.begin(), score.end()) - score.begin();
}

std::vector<Interval> NeurNetContrSys::split_pieces(const Interval &box, int levels) const {
    // check inputs
    InputChecks checks;

    // 1. the box as the first piece
    std::vector<Interval> pieces{box};
    // 2. every level cuts each piece in two
    for (int level = 0; level < levels; ++level) {
        std::vector<Interval> next;
        for (const Interval &piece : pieces) {
            const auto [lo, hi] = priv_halves(piece, split_dimension(piece));
            next.push_back(lo);
            next.push_back(hi);
        }
        pieces = std::move(next);
    }
    // 3. the pieces
    return pieces;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
