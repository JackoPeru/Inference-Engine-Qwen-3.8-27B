// CPU-only routing check for every ContinuousScheduler target-token path.
#include "pp2_batch.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace pp2batch;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::vector<float> logits() {
  std::vector<float> result(8, -100.0f);
  result[0] = 3.0f;
  result[1] = 2.0f;
  result[2] = 1.0f;
  return result;
}

class Backend final : public StepBackend {
 public:
  bool open(int, void*& state, std::string&) override {
    state = new int(0);
    return true;
  }
  bool step(void*, int, long, std::vector<float>& output,
            std::string&) override {
    output = logits();
    return true;
  }
  bool supports_parallel_steps() const noexcept override { return true; }
  PrefillResult prefill(void*, const std::vector<int>&,
                        std::vector<float>& output,
                        std::string&) override {
    output = logits();
    return PrefillResult::seeded;
  }
  void close(void* state) noexcept override { delete static_cast<int*>(state); }
};

void run_path(bool prefill, bool parallel, bool ready, std::size_t prompt_size) {
  Backend backend;
  std::vector<int> emitted;
  SchedulerConfig config;
  config.max_active = 1;
  config.max_queued = 2;
  config.steps_per_tick = 1;
  config.max_context = 8;
  config.vocab_size = 8;
  config.eos_token_id = 7;
  config.enable_batched_prefill = prefill;
  config.enable_parallel_steps = parallel;
  config.enable_ready_completion_dispatch = ready;
  config.on_event = [&](const SchedulerEvent& event) {
    if (event.kind == EventKind::token) emitted.push_back(event.token_id);
  };
  ContinuousScheduler scheduler(config, backend);
  ScheduledRequest request;
  request.id = "sampling";
  request.prompt.assign(prompt_size, 0);
  request.max_new_tokens = 1;
  request.sampling.temperature = 1.0;
  request.sampling.top_k = 2;
  request.sampling.seed = 42;
  require(scheduler.enqueue(std::move(request)).code == SubmitCode::accepted,
          "valid sampling request admitted");
  const std::size_t ticks = prefill ? 1 : prompt_size;
  for (std::size_t i = 0; i < ticks; ++i) scheduler.tick();
  JobSnapshot snapshot;
  require(scheduler.inspect("sampling", snapshot), "request snapshot retained");
  require(snapshot.status == JobStatus::completed &&
              snapshot.generated == std::vector<int>{1} &&
              emitted == std::vector<int>{1},
          "seeded sampler token reaches scheduler result and event");
  scheduler.shutdown();
}
}

int main() {
  try {
    run_path(false, false, false, 1);  // serial decode
    run_path(true, false, false, 3);   // target prefill logits
    run_path(false, true, false, 3);   // joined parallel wave, prompt logits ignored
    run_path(false, true, true, 3);    // ready completion, prompt logits ignored
    std::cout << "continuous scheduler sampling checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
