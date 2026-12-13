// priv_trainer - the bookkeeping of fit: the schedules, the step, the validation, the records
//
// The loop over the data is torch's loader (trainer.h), the parameters are the module's, the
// gradients autograd's, the update torch's optimizer. What stays here is the schedule of the noise
// (0 for warm_up epochs, then linear to 1 at ramp_up; a ramp of length 0 is a step), the iterations
// of validation and printing (the first, every freq-th, the last), the early stop (more than
// early_stop validations that did not decrease the best), and the loss struct. The learning rate
// decays at the iteration epoch * per_epoch of each lr_decay_epoch, before that iteration's update
// (a custom step in the loop; torch's MultiStepLR would decay after the epoch).
//
// Syntax:
//           FitRun run(model, loss, optimizer, options, per_epoch, true, nullptr);
//
// See also: cora/nn/train/trainer.h
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/table.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/loss.h"
#include "cora/nn/train/module.h"
#include "cora/nn/train/optimizer.h"
#include "cora/nn/train/options/train_options.h"
#include "cora/nn/train/train.h"
#include "cora/nn/train/trainer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The schedules -----------------------------------------------------------------------------------

/// The iterations (1-based) at which to validate or print: the first, every `freq`-th, the last.
std::set<int64_t> aux_iterations(int64_t freq, int64_t total) {
    std::set<int64_t> at = {1, total};
    for (int64_t i = freq; i <= total; i += freq) {
        at.insert(i);
    }
    return at;
}

/// The noise scale in [0, 1] of the iteration (1-based).
double aux_iter_scale(const TrainOptions &o, int64_t iter, int64_t per_epoch) {
    const double ramp = double(o.ramp_up - o.warm_up) * double(per_epoch);
    const double since = double(iter) - double(o.warm_up) * double(per_epoch);
    if (ramp == 0.0) {
        return since > 0.0 ? 1.0 : 0.0;
    }
    return std::min(std::max(since / ramp, 0.0), 1.0);
}

/// The loss of the batch at the model's network, with the gradient of its total in the parameters.
LossValue aux_backward(Loss &loss, torch::optim::Optimizer &optimizer, const NeuralNetwork &net,
                       const torch::Tensor &x, const torch::Tensor &t) {
    optimizer.zero_grad();
    const LossValue v = loss(net, from_torch(x), from_torch(t));
    to_torch(v.total).backward();
    return v;
}

/// The learning rate scaled by lr_decay at the iterations epoch * per_epoch, before the update.
void aux_decay_lr(torch::optim::Optimizer &optimizer, const TrainOptions &o, int64_t iter,
                  int64_t per_epoch) {
    for (const int64_t e : o.lr_decay_epoch) {
        if (iter == e * per_epoch) {
            scale_lr(optimizer, o.lr_decay);
        }
    }
}

/// The values of an iteration (center, volume, total) on the device, as one vector of three.
torch::Tensor aux_values(const LossValue &v) {
    const auto value = [](const Tensor &a) {
        return to_torch(a).detach().reshape({}).to(torch::kDouble);
    };
    return torch::stack({value(v.center), value(v.vol), value(v.total)});
}

/// The row of an iteration: epoch, iteration, the time since the start, the losses (none: "–").
std::vector<TableCell> aux_row(int64_t epoch, int64_t iter,
                               std::chrono::steady_clock::time_point started, double train,
                               TableCell val) {
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return {epoch, iter, seconds, train, std::move(val)};
}

/// ", best val loss 4.9902e-02" for the best validation loss.
std::string aux_best(double v) {
    char line[64];
    std::snprintf(line, sizeof line, ", best val loss %.4e", v);
    return line;
}

/// The validation loss v of the iteration, in every column of the validation record.
void aux_record_validation(TrainHistory &history, int64_t iter, double v) {
    history.val_iter.push_back(iter);
    history.val_center.push_back(v);
    history.val_vol.push_back(0.0);
    history.val_total.push_back(v);
}

} // namespace


// ===========================================  MAIN  =========================================== //

FitRun::FitRun(NeuralNetworkModule &model, Loss &loss, torch::optim::Optimizer &optimizer,
               const TrainOptions &options, int64_t iterations_per_epoch, bool validating,
               bool verbose)
    : model_(model), loss_(loss), optimizer_(optimizer), options_(options),
      per_epoch_(iterations_per_epoch), min_val_(std::numeric_limits<double>::infinity()),
      started_(std::chrono::steady_clock::now()) {
    // 1. the number of iterations, and those that print
    const int64_t total = options.max_epoch * per_epoch_;
    print_at_ = aux_iterations(options.print_freq, total);
    // 2. the iterations that validate, if there are validation data
    if (validating) {
        validate_at_ = aux_iterations(options.val_freq, total);
    }
    // 3. the table of the losses if it is printed, else the progress line of the iterations
    if (verbose) {
        table_ = std::make_unique<Table>(
            "training",
            std::vector<std::string>{"epoch", "iteration", "time", "train loss", "val loss"},
            std::vector<std::string>{"i", "i", "time", ".4e", ".4e"},
            TableOptions{.verbose = true});
        table_->print_header();
    } else {
        progress_ = std::make_unique<Progress>(total, "iterations");
    }
}


// The run -----------------------------------------------------------------------------------------

bool FitRun::next_epoch() {
    // 1. no epoch after the last one or an early stop
    if (epoch_ >= options_.max_epoch || history_.stopped_early) {
        return false;
    }
    // 2. the next epoch, with the module in training mode
    ++epoch_;
    model_->train();
    // 3. there is one
    return true;
}

// NOLINT(length): one iteration of torch's loop, one statement per step
void FitRun::step(const torch::Tensor &x, const torch::Tensor &t) {
    // 1. the next iteration, and the noise's scale of it
    ++iter_;
    const double scale = aux_iter_scale(options_, iter_, per_epoch_);
    loss_.set_progress(scale);
    // 2. the loss of the batch and the gradient of its total
    const LossValue v = aux_backward(loss_, optimizer_, model_->network(), x, t);
    // 3. the gradient clipped, if a threshold is given
    if (options_.grad_threshold > 0.0) {
        clip_grad_norm(model_->parameters(), options_.grad_threshold);
    }
    // 4. the learning rate decays at the iterations epoch * per_epoch, before the update
    aux_decay_lr(optimizer_, options_, iter_, per_epoch_);
    // 5. the update of the parameters
    optimizer_.step();
    // 6. the values of the iteration stay on the device: one host transfer where they are printed
    pending_.push_back(aux_values(v));
    // 7. a bound on the values held on the device
    if (pending_.size() >= 1024) {
        flush();
    }
    // 8. the scale of the noise in the history
    history_.iter_scale.push_back(scale);
    // 9. the iteration counted, if the progress line shows it
    if (progress_) {
        progress_->step();
    }
    // 10. a printed iteration that is not validated: its line, the only output of the loop
    if (table_ && print_at_.count(iter_) && !validate_at_.count(iter_)) {
        flush();
        table_->print_row(aux_row(epoch_, iter_, started_, history_.train.back(), TableCell{}));
    }
}

bool FitRun::validation_due() const { return validate_at_.count(iter_) != 0; }

double FitRun::validation_sum(const torch::Tensor &x, const torch::Tensor &t) const {
    // 1. no gradient is recorded
    torch::NoGradGuard no_grad;
    // 2. the objective at the points
    const torch::Tensor loss =
        to_torch(loss_.at_points(model_->network(), from_torch(x), from_torch(t)));
    // 3. the sum over the rows
    return loss.item<double>() * double(x.size(0));
}

void FitRun::record_validation(double v) {
    // 1. the validation in the history
    aux_record_validation(history_, iter_, v);
    // 2. early stopping: count the validations that did not decrease
    non_decreasing_ = min_val_ > v ? 0 : non_decreasing_ + 1;
    min_val_ = std::min(min_val_, v);
    // 3. the line of the validation
    if (table_) {
        flush();
        table_->print_row(aux_row(epoch_, iter_, started_, history_.train.back(), v));
    }
    // 4. stop early after more validations than early_stop that did not decrease
    if (double(non_decreasing_) > options_.early_stop) {
        history_.stopped_early = true;
    }
}

bool FitRun::end_epoch() {
    // 1. the epoch ends the run if an early stop is due
    return history_.stopped_early;
}

void FitRun::flush() {
    // 1. nothing to do without pending values
    if (pending_.empty()) {
        return;
    }
    // 2. one copy to the host of all the iterations' values
    const torch::Tensor values = torch::stack(pending_).to(torch::kCPU).contiguous();
    const auto a = values.accessor<double, 2>();
    // 3. the values in the history
    for (int64_t k = 0; k < a.size(0); ++k) {
        history_.center.push_back(a[k][0]);
        history_.vol.push_back(a[k][1]);
        history_.train.push_back(a[k][2]);
    }
    // 4. the pending values are done
    pending_.clear();
}


// The end -----------------------------------------------------------------------------------------

TrainHistory FitRun::finish() {
    // 1. the values still held on the device
    flush();
    // 2. the time since the start
    history_.train_time =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
    // 3. the closing line of the table: the iterations, the time, the best validation loss
    if (table_) {
        const std::string best = std::isfinite(min_val_) ? aux_best(min_val_) : "";
        table_->print_footer("done: " + std::to_string(iter_) + " iterations in " +
                             format_duration(history_.train_time) + best);
        table_.reset();
    }
    // 4. the progress line of the iterations ends
    progress_.reset();
    // 5. the history of the run
    return history_;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
