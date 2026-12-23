// Real-checkpoint comparison. Compile offline; run only in an exclusive GPU window.
#include "../pp2_mtp_batch_scratch.hpp"
#include "mtp_hidden_verify.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {
constexpr int prompt[] = {6205,161421,303,220,17,1374,9911,1147,27053,6059,13};
constexpr int prefix_len = sizeof(prompt) / sizeof(*prompt);
constexpr int capacity = prefix_len + pp2::MTP_SCRATCH_MAX_PROPOSALS + 2;

struct State {
  pp2::DecodeState value{};
  ~State() { pp2::decode_free(value); }
};

void check(bool ok, const std::string& error) {
  if (!ok) throw std::runtime_error(error.empty() ? "missing diagnostic" : error);
}

int top(const std::vector<float>& logits) {
  int id = -1;
  std::string error;
  check(logits.size() == pp2::MTP_SCRATCH_VOCAB, "wrong vocabulary size");
  check(pp2::mtp_scratch_argmax(logits.data(), id, error), error);
  return id;
}

std::vector<float> step(State& state, int token, int pos) {
  std::string error;
  auto logits = pp2::decode_step(token, state.value, pos, error);
  check(logits.size() == pp2::MTP_SCRATCH_VOCAB, error);
  return logits;
}

std::vector<float> hidden(State& state) {
  std::string error;
  std::vector<float> result;
  check(mtp_verify::capture_hidden(state.value, result, error), error);
  return result;
}

std::vector<float> seed(State& state) {
  std::string error;
  check(pp2::decode_init(state.value, error, capacity), error);
  std::vector<float> logits;
  for (int i = 0; i < prefix_len; ++i) logits = step(state, prompt[i], i);
  return logits;
}

double max_diff(const std::vector<float>& a, const std::vector<float>& b) {
  check(!a.empty() && a.size() == b.size(), "vector size mismatch");
  double peak = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    check(std::isfinite(a[i]) && std::isfinite(b[i]), "nonfinite vector");
    peak = std::max(peak, std::abs(static_cast<double>(a[i]) - b[i]));
  }
  return peak;
}

void check_resume(const std::vector<float>& test, const std::vector<float>& serial,
                  bool exact) {
  const int batch_top = top(test);
  const int serial_top = top(serial);
  const double max_abs = max_diff(test, serial);
  double squared = 0;
  for (size_t i = 0; i < test.size(); ++i) {
    const double diff = static_cast<double>(test[i]) - serial[i];
    squared += diff * diff;
  }
  const double rmse = std::sqrt(squared / test.size());
  std::printf(" resume top=%d/%d rmse=%.8g max_abs=%.8g\n",
              batch_top, serial_top, rmse, max_abs);
  check(batch_top == serial_top && (exact ? max_abs <= 1e-4 : rmse <= 0.02),
        "resume differs from serial decode");
}

struct Fixture {
  const char* name;
  int k;
  int accepted;
  bool mismatch;
  bool eos;
};

int run(const std::string& model) {
  pp2::Stats stats{};
  std::string error;
  check(pp2::upload(stats, error, model), error);
  const std::array<Fixture, 6> fixtures{{
      {"accept-K2", 2, 2, false, false},
      {"accept-K3", 3, 3, false, false},
      {"accept-K4", 4, 4, false, false},
      {"partial-K4", 4, 2, true, false},
      {"reject-K2", 2, 0, true, false},
      {"EOS-K2", 2, 1, false, true},
  }};
  for (const auto& item : fixtures) {
    State candidate;
    const auto prefix = seed(candidate);
    State teacher;
    auto serial = seed(teacher);
    check(top(prefix) == top(serial) && max_diff(prefix, serial) <= 1e-4,
          "seed differs");
    std::vector<int> proposals;
    for (int i = 0; i < item.accepted; ++i) {
      proposals.push_back(top(serial));
      serial = step(teacher, proposals.back(), prefix_len + i);
    }
    const auto expected_hidden = item.accepted ? hidden(teacher) : std::vector<float>{};
    const int pending = top(serial);
    const int eos = item.eos ? pending : -1;
    check(!item.eos || std::find(proposals.begin(), proposals.end(), eos) == proposals.end(),
          "fixture EOS repeats in prefix");
    if (item.mismatch) {
      proposals.resize(item.k, (pending + 1) % pp2::MTP_SCRATCH_VOCAB);
    }
    if (item.eos) proposals.push_back(eos);
    check(proposals.size() == static_cast<size_t>(item.k), "wrong fixture proposal count");
    auto expected_emitted = proposals;
    expected_emitted.resize(item.accepted);
    expected_emitted.push_back(pending);

    const auto result = pp2::mtp_scratch_verify_greedy_batch(
        candidate.value, prefix_len, prefix, proposals, eos, item.k + 1);
    std::printf("%s accepted=%zu pending=%d\n", item.name, result.accepted, pending);
    check(result.status == (item.accepted ? pp2::MtpScratchStatus::committed
                                          : pp2::MtpScratchStatus::no_commit),
          "unexpected status: " + result.error);
    check(result.accepted == static_cast<size_t>(item.accepted) &&
              result.emitted == expected_emitted && candidate.value.inited,
          "wrong commit or emitted tokens");
    for (int i = 0; i < 64; ++i) {
      if (candidate.value.Kc[i]) {
        check(candidate.value.klen[i] == prefix_len + item.accepted,
              "wrong committed KV length");
      }
    }
    if (item.accepted) {
      const double max_abs = max_diff(result.last_output_norm_hidden, expected_hidden);
      std::printf(" output_norm max_abs=%.8g\n", max_abs);
      check(max_abs <= 5e-3, "committed output_norm differs from serial");
    } else {
      check(result.last_output_norm_hidden.empty(), "returned hidden without commit");
    }

    // For the forced EOS fixture, probe continuation with a different token.
    // The logical length above must still exclude EOS before this probe.
    int probe = item.eos ? (pending + 1) % pp2::MTP_SCRATCH_VOCAB : pending;
    int pos = prefix_len + item.accepted;
    for (int i = 0; i < 2; ++i) {
      const auto candidate_next = step(candidate, probe, pos + i);
      const auto serial_next = step(teacher, probe, pos + i);
      check_resume(candidate_next, serial_next, item.accepted == 0);
      probe = top(serial_next);
    }
  }
  pp2::free_all();
  std::puts("PASS six warm-state batch/rollback comparisons");
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) { std::fputs("usage: batch-gpu-check MODEL.gguf\n", stderr); return 2; }
  try { return run(argv[1]); }
  catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL %s\n", error.what());
    pp2::free_all();
    return 1;
  }
}
