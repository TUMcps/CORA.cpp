// priv_trainer - the bookkeeping of fit: the schedules, the step, the validation, the records
//
// CORA's train.m without its MATLAB plumbing: the loop over the data is torch's loader (trainer.h),
// the parameters are the module's, the gradients autograd's, the update torch's optimizer. What
// stays is CORA's schedule of the noise (iterScale: 0 for warm_up epochs, then linear to 1 at
// ramp_up; a ramp of length 0 is a step), the iterations of validation and printing (the first,
// every freq-th, the last), the early stop (more than early_stop validations that did not decrease
// the best), and the loss struct. The learning rate decays at the iteration epoch * per_epoch
// of each lr_decay_epoch, before that iteration's update, as CORA's nnOptimizer.step does (a
// custom step in the loop; torch's MultiStepLR would decay after the epoch).
//
// Syntax:
//           FitRun run(model, loss, optimizer, options, per_epoch, true, nullptr);
//
// See also: cora/nn/train/trainer.h
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/train/loss.h"
#include "cora/nn/train/module.h"
#include "cora/nn/train/optimizer.h"
#include "cora/nn/train/options.h"
#include "cora/nn/train/trainer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <ostream>
#include <set>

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

/// The noise scale in [0, 1] of the iteration (1-based), CORA's iterScale.
double aux_iter_scale(const TrainOptions &o, int64_t iter, int64_t per_epoch) {
    const double ramp = double(o.ramp_up - o.warm_up) * double(per_epoch);
    const double since = double(iter) - double(o.warm_up) * double(per_epoch);
    if (ramp == 0.0) {
        return since > 0.0 ? 1.0 : 0.0;
    }
    return std::min(std::max(since / ramp, 0.0), 1.0);
}

} // namespace


// ===========================================  MAIN  =========================================== //

FitRun::FitRun(NeuralNetworkModule &model, Loss &loss, torch::optim::Optimizer &optimizer,
               const TrainOptions &options, int64_t iterations_per_epoch, bool validating,
               std::ostream *log)
    : model_(model), loss_(loss), optimizer_(optimizer), options_(options),
      per_epoch_(iterations_per_epoch), min_val_(std::numeric_limits<double>::infinity()),
      log_(log), started_(std::chrono::steady_clock::now()) {
    const int64_t total = options.max_epoch * per_epoch_;
    print_at_ = aux_iterations(options.print_freq, total);
    if (validating) {
        validate_at_ = aux_iterations(options.val_freq, total);
    }
    if (log_) {
        *log_ << "Epoch  Iteration      Time   Loss (train)     Loss (val)\n";
    }
}


// The run -----------------------------------------------------------------------------------------

bool FitRun::next_epoch() {
    if (epoch_ >= options_.max_epoch || history_.stopped_early) {
        return false;
    }
    ++epoch_;
    model_->train();
    return true;
}

void FitRun::step(const torch::Tensor &x, const torch::Tensor &t) {
    ++iter_;
    // the noise's scale of this iteration
    const double scale = aux_iter_scale(options_, iter_, per_epoch_);
    loss_.set_progress(scale);
    optimizer_.zero_grad();
    const LossValue v = loss_(model_->network(), from_torch(x), from_torch(t));
    to_torch(v.total).backward();
    if (options_.grad_threshold > 0.0) {
        clip_grad_norm(model_->parameters(), options_.grad_threshold);
    }
    // CORA decays the rate at the iterations epoch * per_epoch, before the update
    for (const int64_t e : options_.lr_decay_epoch) {
        if (iter_ == e * per_epoch_) {
            scale_lr(optimizer_, options_.lr_decay);
        }
    }
    optimizer_.step();
    // the values of the iteration stay on the device: one host transfer where they are printed
    const auto value = [](const Tensor &a) {
        return to_torch(a).detach().reshape({}).to(torch::kDouble);
    };
    pending_.push_back(torch::stack({value(v.center), value(v.vol), value(v.total)}));
    // a bound on the values held on the device
    if (pending_.size() >= 1024) {
        flush();
    }
    history_.iter_scale.push_back(scale);
    if (log_ && print_at_.count(iter_) && !validate_at_.count(iter_)) {
        flush();
        char line[160];
        std::snprintf(
            line, sizeof line, "%6lld %10lld %9.1fs %14.4e\n", (long long)epoch_, (long long)iter_,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count(),
            history_.train.back());
        // printing is the only output of the loop
        *log_ << line;
    }
}

bool FitRun::validation_due() const { return validate_at_.count(iter_) != 0; }

double FitRun::validation_sum(const torch::Tensor &x, const torch::Tensor &t) const {
    torch::NoGradGuard no_grad;
    const torch::Tensor loss =
        to_torch(loss_.at_points(model_->network(), from_torch(x), from_torch(t)));
    return loss.item<double>() * double(x.size(0));
}

void FitRun::record_validation(double v) {
    history_.val_iter.push_back(iter_);
    history_.val_center.push_back(v);
    history_.val_vol.push_back(0.0);
    history_.val_total.push_back(v);
    // early stopping: count the validations that did not decrease
    non_decreasing_ = min_val_ > v ? 0 : non_decreasing_ + 1;
    min_val_ = std::min(min_val_, v);
    if (log_) {
        flush();
        char line[160];
        std::snprintf(
            line, sizeof line, "%6lld %10lld %9.1fs %14.4e %14.4e\n", (long long)epoch_,
            (long long)iter_,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count(),
            history_.train.back(), v);
        *log_ << line;
    }
    if (double(non_decreasing_) > options_.early_stop) {
        history_.stopped_early = true;
    }
}

bool FitRun::end_epoch() { return history_.stopped_early; }

void FitRun::flush() {
    if (pending_.empty()) {
        return;
    }
    // one copy to the host of all the iterations' values
    const torch::Tensor values = torch::stack(pending_).to(torch::kCPU).contiguous();
    const auto a = values.accessor<double, 2>();
    for (int64_t k = 0; k < a.size(0); ++k) {
        history_.center.push_back(a[k][0]);
        history_.vol.push_back(a[k][1]);
        history_.train.push_back(a[k][2]);
    }
    pending_.clear();
}

TrainHistory FitRun::finish() {
    flush();
    history_.train_time =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
    return history_;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
