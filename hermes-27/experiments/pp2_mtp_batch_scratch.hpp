#pragma once

#include "pp2_fwd.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace pp2 {

inline constexpr int MTP_SCRATCH_VOCAB = 248320;
inline constexpr int MTP_SCRATCH_MAX_PROPOSALS = 4;

enum class MtpScratchStatus {
  rejected,
  no_commit,
  committed,
  recovered_error,
  invalidated,
};

struct MtpScratchResult {
  MtpScratchStatus status = MtpScratchStatus::rejected;
  std::size_t accepted = 0;  // Prefix consumed into DecodeState; EOS excluded.
  std::vector<int> emitted;  // Final token is pending; caller consumes it later.
  std::vector<float> last_output_norm_hidden;  // Set only when accepted > 0.
  std::string error;
};

struct MtpScratchDecision {
  std::size_t accepted = 0;
  int pending = -1;
};

// Host-only request gate shared by the CUDA entrypoint and CPU fixture.
inline bool mtp_scratch_validate_request(
    const std::vector<int>& proposals, int eos_token, int start_pos,
    int capacity, std::size_t output_budget,
    const std::vector<float>& prefix_logits, std::string& error) {
  error.clear();
  if (proposals.empty() || proposals.size() > MTP_SCRATCH_MAX_PROPOSALS) {
    error = "scratch verifier requires 1..4 proposals";
    return false;
  }
  if (eos_token < -1 || eos_token >= MTP_SCRATCH_VOCAB) {
    error = "scratch verifier EOS id out of vocabulary";
    return false;
  }
  if (output_budget < proposals.size() + 1) {
    error = "scratch verifier output budget must hold K+1 tokens";
    return false;
  }
  if (capacity <= 0 || start_pos < 0 || start_pos > capacity ||
      proposals.size() > static_cast<std::size_t>(capacity - start_pos)) {
    error = "scratch verifier proposal range exceeds KV capacity";
    return false;
  }
  if (prefix_logits.size() != static_cast<std::size_t>(MTP_SCRATCH_VOCAB)) {
    error = "scratch verifier prefix logits shape mismatch";
    return false;
  }
  for (float value : prefix_logits) {
    if (!std::isfinite(value)) {
      error = "scratch verifier prefix logits contain nonfinite values";
      return false;
    }
  }
  for (std::size_t i = 0; i < proposals.size(); ++i) {
    const int token = proposals[i];
    if (token < 0 || token >= MTP_SCRATCH_VOCAB) {
      error = "scratch verifier proposal id out of vocabulary";
      return false;
    }
    if (eos_token >= 0 && token == eos_token && i + 1 != proposals.size()) {
      error = "scratch verifier proposals continue after EOS";
      return false;
    }
  }
  return true;
}

inline bool mtp_scratch_argmax(const float* row, int& token,
                               std::string& error) {
  if (!row) {
    error = "scratch verifier missing logits row";
    return false;
  }
  float best = row[0];
  if (!std::isfinite(best)) {
    error = "scratch verifier logits contain nonfinite values";
    return false;
  }
  token = 0;
  for (int i = 1; i < MTP_SCRATCH_VOCAB; ++i) {
    const float value = row[i];
    if (!std::isfinite(value)) {
      error = "scratch verifier logits contain nonfinite values";
      return false;
    }
    if (value > best) {  // Strict comparison makes ties choose first token id.
      best = value;
      token = i;
    }
  }
  return true;
}

inline bool mtp_scratch_greedy_decide(
    const std::vector<float>& prefix_logits,
    const std::vector<int>& proposals,
    const std::vector<float>& proposal_logits, int eos_token,
    MtpScratchDecision& decision, std::string& error) {
  error.clear();
  decision = {};
  if (proposals.empty() || proposals.size() > MTP_SCRATCH_MAX_PROPOSALS ||
      prefix_logits.size() != static_cast<std::size_t>(MTP_SCRATCH_VOCAB) ||
      proposal_logits.size() !=
          proposals.size() * static_cast<std::size_t>(MTP_SCRATCH_VOCAB) ||
      eos_token < -1 || eos_token >= MTP_SCRATCH_VOCAB) {
    error = "scratch verifier greedy decision shape or EOS mismatch";
    return false;
  }

  int expected = -1;
  if (!mtp_scratch_argmax(prefix_logits.data(), expected, error)) return false;
  int row_winners[MTP_SCRATCH_MAX_PROPOSALS] = {-1, -1, -1, -1};
  for (std::size_t row = 0; row < proposals.size(); ++row) {
    const float* logits = proposal_logits.data() +
        row * static_cast<std::size_t>(MTP_SCRATCH_VOCAB);
    if (!mtp_scratch_argmax(logits, row_winners[row], error)) return false;
  }

  for (std::size_t i = 0; i < proposals.size(); ++i) {
    if (proposals[i] != expected) {
      decision.pending = expected;
      return true;
    }
    if (proposals[i] == eos_token) {
      decision.pending = eos_token;
      return true;
    }
    ++decision.accepted;
    expected = row_winners[i];
  }
  decision.pending = expected;  // Bonus remains unconsumed.
  return true;
}

// Scratch-only API. Caller supplies logits authoritative for this exact prefix
// and holds DecodeState exclusively for this synchronous call. State is never
// copied. Correction, bonus and EOS stay pending; failed rollback invalidates
// and frees DecodeState. No default MTP route is enabled by this declaration.
// Read the committed normalized hidden from the result. The per-step output
// buffers in DecodeState still hold the last ordinary decode_step's outputs.
MtpScratchResult mtp_scratch_verify_greedy_batch(
    DecodeState& state, int start_pos,
    const std::vector<float>& prefix_logits,
    const std::vector<int>& proposals, int eos_token,
    std::size_t output_budget);

}  // namespace pp2
