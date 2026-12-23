// CPU-only PP2 fake for target sampling CLI behavior; no GGUF/CUDA/model load.
#include "pp2_fwd.hpp"

#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace pp2 {
namespace {
constexpr std::size_t kVocab = 248320;

std::vector<float> fake_logits() {
  std::vector<float> logits(kVocab, -100.0f);
  const bool tied = std::getenv("HERMES_TEST_TIED_LOGITS") != nullptr;
  logits[100] = 3.0f;
  logits[101] = tied ? 3.0f : 2.0f;
  logits[102] = 1.0f;
  if (std::getenv("HERMES_TEST_NONFINITE"))
    logits[102] = std::numeric_limits<float>::quiet_NaN();
  return logits;
}
}

bool upload(Stats&, std::string&, const std::string&) { return true; }
int eos_token_id() { return 2; }
void free_all() {}

std::vector<float> prefill(const std::vector<int>& ids, Stats&,
                           std::string&, std::vector<float>*) {
  return std::vector<float>(ids.size() * kVocab, 0.0f);
}

bool decode_init(DecodeState& state, std::string&, int capacity) {
  state.capacity = capacity;
  state.inited = capacity > 0;
  state.ever_advanced = false;
  return state.inited;
}

std::vector<float> prefill_into_decode_state(
    const std::vector<int>& ids, DecodeState& state, Stats&,
    std::string&, std::vector<float>*) {
  if (!state.inited || ids.empty() ||
      ids.size() > static_cast<std::size_t>(state.capacity)) return {};
  std::vector<float> result;
  const auto row = fake_logits();
  result.reserve(ids.size() * kVocab);
  for (std::size_t i = 0; i < ids.size(); ++i)
    result.insert(result.end(), row.begin(), row.end());
  state.ever_advanced = true;
  return result;
}

std::vector<float> decode_step(int, DecodeState& state, long position,
                               std::string& error) {
  if (!state.inited || position < 0 || position >= state.capacity) {
    error = "fake decode position outside initialized state";
    return {};
  }
  state.ever_advanced = true;
  return fake_logits();
}

void decode_free(DecodeState& state) { state.inited = false; }
}  // namespace pp2
