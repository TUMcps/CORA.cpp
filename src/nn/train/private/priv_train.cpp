// priv_train - train a network on libtorch: the module, the data loader, the loss and the optimizer
//
// The convenience on top of fit: the network becomes a NeuralNetworkModule, the data a torch
// dataset of batches with a DataLoader (torch's random sampler, seeded by options.seed; the
// default generator has its state back afterwards), the method's loss and torch's optimizer drive
// fit. The trained network is returned on the device and in the dtype of the one given, which is
// not changed.
//
// Syntax:
//           TrainResult r = priv_train(nn, x, t, val_x, val_t, method, options, verbose);
//
// Inputs:
//           nn - the network to train
//           x - the training inputs (N, n)
//           t - the training targets (N, m)
//           val_x - the validation inputs (V, n), or undefined
//           val_t - the validation targets (V, m), or undefined
//           method - the method of the loss
//           options - the trainer's options
//           verbose - whether the CORA table of the losses is printed
//
// Outputs:
//           r - the trained network and the history of the training
//
// See also: cora/nn/train/train.h, cora/nn/train/trainer.h
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/train/private/priv_train.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/options/method_options.h"
#include "cora/nn/train/options/train_options.h"
#include "cora/nn/train/train.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/nn/train/loss.h"
#include "cora/nn/train/module.h"
#include "cora/nn/train/optimizer.h"
#include "cora/nn/train/trainer.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Seeds torch's default CPU generator and restores its state on destruction.
class GeneratorState {
  public:
    explicit GeneratorState(uint64_t seed) {
        at::Generator g = at::detail::getDefaultCPUGenerator();
        std::lock_guard<std::mutex> lock(g.mutex());
        saved_ = g.get_state();
        g.set_current_seed(seed);
    }
    ~GeneratorState() {
        at::Generator g = at::detail::getDefaultCPUGenerator();
        std::lock_guard<std::mutex> lock(g.mutex());
        g.set_state(saved_);
    }
    GeneratorState(const GeneratorState &) = delete;
    GeneratorState &operator=(const GeneratorState &) = delete;

  private:
    torch::Tensor saved_;
};


// The data ----------------------------------------------------------------------------------------

/// The rows of (x, t) as a torch dataset of whole batches: one index_select per batch, on the
/// device the rows are on.
class RowsDataset : public torch::data::datasets::BatchDataset<RowsDataset, torch::data::Example<>,
                                                               c10::ArrayRef<size_t>> {
  public:
    RowsDataset(torch::Tensor x, torch::Tensor t) : x_(std::move(x)), t_(std::move(t)) {}
    torch::data::Example<> get_batch(c10::ArrayRef<size_t> indices) override {
        std::vector<int64_t> rows(indices.begin(), indices.end());
        torch::Tensor at = torch::tensor(rows, torch::kLong);
        // to a GPU from pinned memory, without waiting for the copy
        if (x_.is_cuda()) {
            at = at.pin_memory().to(x_.device(), true);
        }
        return {x_.index_select(0, at), t_.index_select(0, at)};
    }
    std::optional<size_t> size() const override { return size_t(x_.size(0)); }

  private:
    torch::Tensor x_, t_;
};

/// Refuses data that is not on the torch backend (autograd needs it).
void aux_check_torch_data(const Tensor &x, const Tensor &t, const Tensor &val_x,
                          const Tensor &val_t) {
    // NOLINTBEGIN(backend): training needs autograd, which only the torch backend has
    const bool torch_data = is_torch(x) && is_torch(t) && (!val_x.defined() || is_torch(val_x)) &&
                            (!val_t.defined() || is_torch(val_t));
    // NOLINTEND(backend)
    if (!torch_data) {
        CORA_FAIL(Error::not_supported, "the data must be tensors of the torch backend (autograd); "
                                        "use BackendScope(\"torch\")");
    }
}

/// Refuses data that are not rows of the network's input and output dimensions.
void aux_check_rows(const NeuralNetwork &nn, const Tensor &x, const Tensor &t) {
    if (!(x.ndim() == 2 && t.ndim() == 2 && x.shape()[0] == t.shape()[0] &&
          x.shape()[1] == nn.input_dim() && t.shape()[1] == nn.output_dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the data are rows, x (N, " +
                                                 std::to_string(nn.input_dim()) + ") and t (N, " +
                                                 std::to_string(nn.output_dim()) + ")");
    }
}

/// The rows of a tensor in the dtype and on the device of the model's parameters.
torch::Tensor aux_rows_on(const NeuralNetworkModule &model, const Tensor &a) {
    return to_torch(a).to(model->parameters().front().options());
}

/// The fit over the loader, with the validation data if there are any.
template <class Loader>
TrainHistory aux_fit(NeuralNetworkModule &model, Loss &loss, torch::optim::Optimizer &optimizer,
                     Loader &loader, const Tensor &val_x, const Tensor &val_t,
                     const TrainOptions &options, int64_t per_epoch, bool verbose) {
    if (!(val_x.defined() && val_t.defined() && val_x.numel() > 0)) {
        return fit(model, loss, optimizer, loader, nullptr, options, per_epoch, verbose);
    }
    const RowsDataset val_set(aux_rows_on(model, val_x), aux_rows_on(model, val_t));
    auto val_loader = torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
        val_set, torch::data::DataLoaderOptions().batch_size(size_t(options.mini_batch_size)));
    // the training runs with or without validation data
    return fit(model, loss, optimizer, loader, val_loader.get(), options, per_epoch, verbose);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The training ------------------------------------------------------------------------------------

// NOLINT(length): the setup of torch's data pipeline, one statement per object
TrainResult priv_train(const NeuralNetwork &nn, const Tensor &x, const Tensor &t,
                       const Tensor &val_x, const Tensor &val_t, const MethodOptions &method,
                       const TrainOptions &options, bool verbose) {
    // 1. the data must be tensors of the torch backend
    aux_check_torch_data(x, t, val_x, val_t);
    // 2. the module of the network, and the device its parameters start on
    NeuralNetworkModule model(nn);
    const torch::Device home = model->parameters().front().device();
    // 3. the module moved to the device of the options, if one is given
    const torch::Device device = options.device.empty() ? home : torch_device(options.device);
    model->to(device);
    // 4. the data must be rows of the network's dimensions
    aux_check_rows(nn, x, t);
    // 5. the rows on the device of the module
    const torch::Tensor xs = aux_rows_on(model, x), ts = aux_rows_on(model, t);
    // 6. the batch size (at most the number of rows) and the batches per epoch
    const int64_t N = xs.size(0), batch = std::min<int64_t>(options.mini_batch_size, N);
    const int64_t per_epoch = (N + batch - 1) / batch;
    // 7. torch's data pipeline: a dataset of the rows, a loader that stacks batches
    const RowsDataset dataset(xs, ts);
    // 8. the options of the loader, the loss of the method and the optimizer
    const auto loader_options = torch::data::DataLoaderOptions().batch_size(size_t(batch));
    auto loss = make_loss(method);
    const auto optimizer = make_optimizer(model->parameters(), options.optim);
    // 9. the sampler draws from the default generator: seeded here, restored afterwards
    const GeneratorState generator_state(options.seed);
    TrainHistory history;
    // 10. the training, with a random sampler or a sequential one
    if (options.shuffle) {
        // 10.a the loader of random batches
        auto loader = torch::data::make_data_loader<torch::data::samplers::RandomSampler>(
            dataset, loader_options);
        // 10.b the fit over it
        history =
            aux_fit(model, *loss, *optimizer, *loader, val_x, val_t, options, per_epoch, verbose);
    } else {
        // 10.a the loader of the batches in order
        auto loader = torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
            dataset, loader_options);
        // 10.b the fit over it
        history =
            aux_fit(model, *loss, *optimizer, *loader, val_x, val_t, options, per_epoch, verbose);
    }
    // 11. the trained network on the device it came from, with the history
    return {model->trained(home.is_cpu() ? "cpu" : home.str()), history};
}

bool priv_can_train() { return true; }

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
