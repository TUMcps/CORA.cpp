// train - train a network: CORA's neuralNetwork/train on libtorch
//
// The convenience on top of fit: the network becomes a NeuralNetworkModule, the data a torch dataset
// of batches with a DataLoader (torch's random sampler, seeded by options.seed through torch::manual_seed for the
// run), the method's loss and torch's optimizer drive fit. A build without libtorch, or a tensor of
// another backend, is the error CORA:notSupported.
//
// Syntax:   TrainResult r = train(nn, x, t, val_x, val_t, SetOptions{}, TrainOptions{});
// See also: cora/nn/train/train.h, cora/nn/train/trainer.h
//
// CORA: nn/@neuralNetwork/train.m
// CORA authors: Lukas Koller
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#include "cora/nn/train/train.h"

#include "cora/global/error.h"
#ifdef CORACPP_TORCH
#include "cora/global/backend/torch.h"
#include "cora/nn/train/loss.h"
#include "cora/nn/train/module.h"
#include "cora/nn/train/optimizer.h"
#include "cora/nn/train/trainer.h"
#endif

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

#ifdef CORACPP_TORCH
namespace {

/// The rows of (x, t) as a torch dataset of whole batches: one index_select per batch, on the device
/// the rows are on.
class RowsDataset
    : public torch::data::datasets::BatchDataset<RowsDataset, torch::data::Example<>,
                                                 c10::ArrayRef<size_t>> {
  public:
    RowsDataset(torch::Tensor x, torch::Tensor t) : x_(std::move(x)), t_(std::move(t)) {}
    torch::data::Example<> get_batch(c10::ArrayRef<size_t> indices) override {
        std::vector<int64_t> rows(indices.begin(), indices.end());
        const torch::Tensor at = torch::tensor(rows, torch::kLong).to(x_.device());
        return {x_.index_select(0, at), t_.index_select(0, at)};
    }
    std::optional<size_t> size() const override { return size_t(x_.size(0)); }

  private:
    torch::Tensor x_, t_;
};

} // namespace
#endif


// ===========================================  MAIN  =========================================== //

TrainResult train(const NeuralNetwork &nn, const Tensor &x, const Tensor &t, const Tensor &val_x,
                  const Tensor &val_t, const MethodOptions &method, const TrainOptions &options,
                  std::ostream *log) {
    detail::Entry entry;
    options.validate();
    validate(method);
#ifdef CORACPP_TORCH
    const bool torch_data = is_torch(x) && is_torch(t) && (!val_x.defined() || is_torch(val_x)) &&
                            (!val_t.defined() || is_torch(val_t));
    CORA_CHECK(torch_data, Error::not_supported, [] {
        return std::string("train: the data must be tensors of the torch backend (autograd); "
                           "use BackendScope(\"torch\")");
    });
    NeuralNetworkModule model(nn);
    const torch::Device home = model->parameters().front().device();
    const torch::Device device = options.device.empty() ? home : torch_device(options.device);
    model->to(device);
    const auto data_on = [&](const Tensor &a) { return to_torch(a).to(model->parameters().front().options()); };
    CORA_CHECK(x.ndim() == 2 && t.ndim() == 2 && x.shape()[0] == t.shape()[0] &&
                   x.shape()[1] == nn.input_dim() && t.shape()[1] == nn.output_dim(),
               Error::dimension_mismatch, [&] {
                   return "train: the data are rows, x (N, " + std::to_string(nn.input_dim()) +
                          ") and t (N, " + std::to_string(nn.output_dim()) + ")";
               });
    // torch's data pipeline: a dataset of the rows, a loader that stacks batches
    const torch::Tensor xs = data_on(x), ts = data_on(t);
    const int64_t N = xs.size(0), batch = std::min<int64_t>(options.mini_batch_size, N);
    const int64_t per_epoch = (N + batch - 1) / batch;
    const RowsDataset dataset(xs, ts);
    const auto loader_options = torch::data::DataLoaderOptions().batch_size(size_t(batch));
    auto loss = make_loss(method);
    const auto optimizer = make_optimizer(model->parameters(), options.optim);
    // torch's global generator seeds the sampler for this run
    torch::manual_seed(options.seed);
    TrainHistory history;
    const auto run = [&](auto &loader) {
        if (val_x.defined() && val_t.defined() && val_x.numel() > 0) {
            const RowsDataset val_set(data_on(val_x), data_on(val_t));
            auto val_loader = torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
                val_set, torch::data::DataLoaderOptions().batch_size(size_t(options.mini_batch_size)));
            history = fit(model, *loss, *optimizer, loader, val_loader.get(), options, per_epoch, log);
        } else {
            history = fit(model, *loss, *optimizer, loader, nullptr, options, per_epoch, log);
        }
    };
    if (options.shuffle) {
        auto loader = torch::data::make_data_loader<torch::data::samplers::RandomSampler>(dataset, loader_options);
        run(*loader);
    } else {
        auto loader = torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(dataset, loader_options);
        run(*loader);
    }
    return {model->trained(home.is_cpu() ? "cpu" : home.str()), history};
#else
    CORA_FAIL(Error::not_supported,
              "train: training needs libtorch (autograd); this build has none");
#endif
}

bool can_train() {
#ifdef CORACPP_TORCH
    return true;
#else
    return false;
#endif
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
