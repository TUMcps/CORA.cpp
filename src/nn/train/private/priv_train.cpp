// priv_train - train a network on libtorch: the module, the data loader, the loss and the optimizer
//
// The convenience on top of fit: the network becomes a NeuralNetworkModule, the data a torch
// dataset of batches with a DataLoader (torch's random sampler, seeded by options.seed; the
// default generator has its state back afterwards), the method's loss and torch's optimizer drive
// fit. The trained network is returned on the device and in the dtype of the one given, which is
// not changed.
//
// Syntax:
//           TrainResult r = priv_train(nn, x, t, val_x, val_t, method, options, log);
//
// See also: cora/nn/train/train.h, cora/nn/train/trainer.h
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/train/private/priv_train.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/options.h"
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
#include <ostream>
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

} // namespace


// ===========================================  MAIN  =========================================== //

// The training ------------------------------------------------------------------------------------

TrainResult priv_train(const NeuralNetwork &nn, const Tensor &x, const Tensor &t,
                       const Tensor &val_x, const Tensor &val_t, const MethodOptions &method,
                       const TrainOptions &options, std::ostream *log) {
    // NOLINTBEGIN(backend): training needs autograd, which only the torch backend has
    const bool torch_data = is_torch(x) && is_torch(t) && (!val_x.defined() || is_torch(val_x)) &&
                            (!val_t.defined() || is_torch(val_t));
    // NOLINTEND(backend)
    if (!torch_data) {
        CORA_FAIL(Error::not_supported,
                  "train: the data must be tensors of the torch backend (autograd); "
                  "use BackendScope(\"torch\")");
    }
    NeuralNetworkModule model(nn);
    const torch::Device home = model->parameters().front().device();
    const torch::Device device = options.device.empty() ? home : torch_device(options.device);
    model->to(device);
    const auto data_on = [&](const Tensor &a) {
        return to_torch(a).to(model->parameters().front().options());
    };
    if (!(x.ndim() == 2 && t.ndim() == 2 && x.shape()[0] == t.shape()[0] &&
          x.shape()[1] == nn.input_dim() && t.shape()[1] == nn.output_dim())) {
        CORA_FAIL(Error::dimension_mismatch, "train: the data are rows, x (N, " +
                                                 std::to_string(nn.input_dim()) + ") and t (N, " +
                                                 std::to_string(nn.output_dim()) + ")");
    }
    // torch's data pipeline: a dataset of the rows, a loader that stacks batches
    const torch::Tensor xs = data_on(x), ts = data_on(t);
    const int64_t N = xs.size(0), batch = std::min<int64_t>(options.mini_batch_size, N);
    const int64_t per_epoch = (N + batch - 1) / batch;
    const RowsDataset dataset(xs, ts);
    const auto loader_options = torch::data::DataLoaderOptions().batch_size(size_t(batch));
    auto loss = make_loss(method);
    const auto optimizer = make_optimizer(model->parameters(), options.optim);
    // the sampler draws from the default generator: seeded here, restored afterwards
    const GeneratorState generator_state(options.seed);
    TrainHistory history;
    const auto run = [&](auto &loader) {
        if (val_x.defined() && val_t.defined() && val_x.numel() > 0) {
            const RowsDataset val_set(data_on(val_x), data_on(val_t));
            auto val_loader =
                torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
                    val_set,
                    torch::data::DataLoaderOptions().batch_size(size_t(options.mini_batch_size)));
            // the training runs with or without validation data
            history =
                fit(model, *loss, *optimizer, loader, val_loader.get(), options, per_epoch, log);
        } else {
            history = fit(model, *loss, *optimizer, loader, nullptr, options, per_epoch, log);
        }
    };
    if (options.shuffle) {
        auto loader = torch::data::make_data_loader<torch::data::samplers::RandomSampler>(
            dataset, loader_options);
        run(*loader);
    } else {
        auto loader = torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
            dataset, loader_options);
        run(*loader);
    }
    return {model->trained(home.is_cpu() ? "cpu" : home.str()), history};
}

bool priv_can_train() { return true; }

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
