// train_options - the options of the training loop
//
// The loop of train() and fit(): the optimizer, its learning-rate schedule, the clipping of the
// gradient norm, the noise's ramp (0 for warm_up epochs, then linear to full at ramp_up) and the
// validation. Data are rows, (N, in) and (N, out).
//
// Syntax:
//           TrainOptions train;
//           train.optim = OptimizerOptions::adam(1e-3);
//           train.validate();
//
// Options:
//           optim - the optimizer; default: adam
//           max_epoch - the number of epochs; default: 10
//           mini_batch_size - the size of a mini-batch; default: 64
//           shuffle - a seeded random order every epoch; default: true
//           lr_decay - the factor of the decay of the learning rate; default: 1
//           lr_decay_epoch - the epochs of the decay; default: empty
//           grad_threshold - clip the L2 norm of all gradients together; 0: off; default: 0
//           warm_up, ramp_up - the epochs of warm-up and ramp-up; default: 0
//           val_freq, print_freq - validate and print every ...-th iteration; default: 50
//           early_stop - non-decreasing validations before the stop; default: inf
//           seed - the shuffling; default: 1
//           device - "cpu", "cuda", "cuda:1"; empty: where the network is
//
// See also: optimizer_options.h, method_options.h, train.h
//
// References: none (the options of a call, not a method)

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA keeps these in the options of train

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/train/options/optimizer_options.h"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cora::nn {
/// The training loop of train() and fit(): the optimizer, its schedule, the clipping of the
/// gradient norm, the noise's ramp (0 for warm_up epochs, then linear to full at ramp_up) and the
/// validation. Data are rows, (N, in) and (N, out).
struct TrainOptions {
    /// The options of the optimizer.
    OptimizerOptions optim = OptimizerOptions::adam();
    /// The number of epochs.
    int64_t max_epoch = 10;
    /// The size of a mini-batch.
    int64_t mini_batch_size = 64;
    bool shuffle = true; ///< a seeded random order every epoch
    /// The factor by which the learning rate decays.
    double lr_decay = 1.0;

    /// The epochs at which it decays.
    std::vector<int64_t> lr_decay_epoch = {};
    double grad_threshold = 0.0; ///< clip the L2 norm of all gradients together (0: off)
    /// The number of epochs of warm-up.
    int64_t warm_up = 0;
    /// The number of epochs of ramp-up.
    int64_t ramp_up = 0;
    int64_t val_freq = 50;   ///< validate every val_freq-th iteration (and first, last)
    int64_t print_freq = 50; ///< print every print_freq-th iteration (with a log)
    double early_stop = std::numeric_limits<double>::infinity(); ///< non-decreasing validations
    uint64_t seed = 1;       ///< the shuffling (torch's global seed during the run)
    std::string device = ""; ///< "cpu", "cuda", "cuda:1"; empty: where the network is

    /// Refuses invalid values of the options.
    void validate() const;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
