// trainer - fit: the epoch loop over torch's data loaders for a loss and a torch optimizer
//
// fit runs the epochs on any torch data loader of (x, t) batches. For each batch the noise's scale
// (0 for warm_up epochs, then linear to 1 at ramp_up) is set on the loss, the loss at the current
// weights is computed, its gradient in all W and b by autograd, clipped to the L2 norm
// grad_threshold (if positive), and torch's optimizer steps. The learning rate is multiplied by
// lr_decay at the iteration epoch * per_epoch of each lr_decay_epoch, before that update. The
// validation loss (the loss at points, the mean over the loader) is taken at the first, every
// val_freq-th and the last iteration; training stops early after more than early_stop validations
// that did not decrease. The loader's shuffling is torch's sampler (seed it with
// torch::manual_seed). train() is the convenience that builds all of this from tensors.
//
// Syntax:
//           history = fit(model, loss, optimizer, loader, val_loader, options, per_epoch);
//           history = fit(model, loss, optimizer, loader, val_loader, options, per_epoch, verbose);
//
// Inputs:
//           model - the NeuralNetworkModule whose parameters are trained
//           loss - the loss of the method
//           optimizer - the torch optimizer over the parameters of model
//           loader - the data loader of the training batches, x (B, in) and t (B, out)
//           val_loader - the data loader of the validation batches, or nullptr
//           options - the trainer's options; they are validated
//           per_epoch - the number of batches per epoch (for the schedules)
//           verbose - whether the CORA table of the losses is printed (default: false)
//
// Outputs:
//           history - the loss of the center, the volume and the total of every iteration, the
//             noise scale, the validation losses with their iterations, the time and whether it
//             stopped early
//
// See also: cora/nn/train/loss.h, cora/nn/train/module.h, cora/nn/train/optimizer.h
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/progress.h"
#include "cora/global/table.h"
#include "cora/nn/train/loss.h"
#include "cora/nn/train/module.h"
#include "cora/nn/train/options/train_options.h"
#include "cora/nn/train/train.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <set>
#include <type_traits>
#include <vector>

namespace cora::nn {

/// The bookkeeping of fit that does not depend on the loader: the schedule, the step, the records.
class FitRun {
  public:
    /// The state of a training run of a model, a loss and an optimizer.
    FitRun(NeuralNetworkModule &model, Loss &loss, torch::optim::Optimizer &optimizer,
           const TrainOptions &options, int64_t iterations_per_epoch, bool validating,
           bool verbose);
    /// Starts the next epoch; false after the last one or an early stop.
    bool next_epoch();
    /// One iteration on the batch: the loss, its gradients, the clipping and the optimizer's step.
    void step(const torch::Tensor &x, const torch::Tensor &t);
    /// Whether the validation loss of this iteration is wanted, and records it.
    bool validation_due() const;

    /// Records the loss of a validation.
    void record_validation(double loss);
    /// Ends the epoch (the learning rate's decay); true if training stopped early.
    bool end_epoch();

    /// Whether the training stopped early.
    bool stopped() const { return history_.stopped_early; }
    /// The records, cut to the iterations done.
    TrainHistory finish();
    /// The loss at points (the validation loss) of the model on a batch, summed over its samples.
    double validation_sum(const torch::Tensor &x, const torch::Tensor &t) const;

  private:
    NeuralNetworkModule &model_;
    Loss &loss_;
    torch::optim::Optimizer &optimizer_;
    TrainOptions options_;
    int64_t per_epoch_, iter_ = 0, epoch_ = 0;
    std::set<int64_t> validate_at_, print_at_;
    TrainHistory history_;
    double min_val_;
    int64_t non_decreasing_ = 0;
    std::unique_ptr<Table> table_;       ///< the table of the losses, if it is printed
    std::unique_ptr<Progress> progress_; ///< the progress line of the iterations, if no table is
    std::chrono::steady_clock::time_point started_;
    /// The (center, vol, total) of the iterations not yet in history_, on the device: they are
    /// copied to the host at once where a value is printed and at the end (no sync per iteration).
    std::vector<torch::Tensor> pending_;
    void flush();
};

/// Trains `model` with `loss` and `optimizer` on the batches of `loader` (and validates on
/// `*val_loader`, a pointer to a loader or nullptr), iterations_per_epoch batches per epoch (for
/// the schedules).
template <class Loader, class ValLoader>
TrainHistory fit(NeuralNetworkModule &model, Loss &loss, torch::optim::Optimizer &optimizer,
                 Loader &loader, ValLoader val_loader, const TrainOptions &options,
                 int64_t iterations_per_epoch, bool verbose = false) {
    options.validate();
    constexpr bool validating = !std::is_null_pointer_v<ValLoader>;
    FitRun run(model, loss, optimizer, options, iterations_per_epoch, validating, verbose);
    const torch::Device device = model->parameters().front().device();
    while (run.next_epoch()) {
        for (auto &batch : loader) {
            run.step(batch.data.to(device), batch.target.to(device));
            if constexpr (validating) {
                if (run.validation_due()) {
                    // the mean validation loss over all samples
                    double sum = 0.0;
                    int64_t n = 0;
                    for (auto &v : *val_loader) {
                        sum += run.validation_sum(v.data.to(device), v.target.to(device));
                        n += v.data.size(0);
                    }
                    run.record_validation(sum / double(n));
                }
            }
            if (run.stopped()) {
                break;
            }
        }
        if (run.end_epoch()) {
            break;
        }
    }
    return run.finish();
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
