// Host-only policy fixture for the opt-in PP2 scratch verifier.
#include "../pp2_mtp_batch_scratch.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {
int assertions = 0;

void require(bool ok, const char* message) {
  ++assertions;
  if (!ok) {
    std::cerr << "FAIL " << message << '\n';
    std::abort();
  }
}

std::vector<float> logits(int winner) {
  std::vector<float> row(pp2::MTP_SCRATCH_VOCAB, -1.0f);
  row[static_cast<std::size_t>(winner)] = 1.0f;
  return row;
}

void append(std::vector<float>& into, const std::vector<float>& row) {
  into.insert(into.end(), row.begin(), row.end());
}
}  // namespace

int main() {
  using pp2::MtpScratchDecision;
  using pp2::mtp_scratch_greedy_decide;
  using pp2::mtp_scratch_validate_request;

  const int eos = 2;
  auto initial = logits(7);
  auto row0 = logits(5);
  auto row1 = logits(11);
  std::vector<float> batch;
  append(batch, row0);
  append(batch, row1);
  MtpScratchDecision decision;
  std::string error;

  require(mtp_scratch_validate_request({7, 5}, eos, 12, 64, 3,
                                       initial, error),
          "valid K=2 request and K+1 output capacity");
  require(mtp_scratch_greedy_decide(initial, {7, 5}, batch, eos,
                                    decision, error),
          "all target logits rows are finite");
  require(decision.accepted == 2 && decision.pending == 11,
          "accept both proposals and leave bonus pending");

  auto tied = logits(9);
  tied[3] = 4.0f;
  tied[6] = 4.0f;
  std::vector<float> one_row = logits(14);
  require(mtp_scratch_greedy_decide(tied, {3}, one_row, eos,
                                    decision, error),
          "tie input accepted for greedy decision");
  require(decision.accepted == 1 && decision.pending == 14,
          "equal maxima choose first token id");

  initial = logits(eos);
  require(mtp_scratch_greedy_decide(initial, {4}, one_row, eos,
                                    decision, error),
          "EOS correction remains a valid decision");
  require(decision.accepted == 0 && decision.pending == eos,
          "EOS correction remains pending and unconsumed");

  initial = logits(4);
  batch.clear();
  append(batch, logits(eos));
  append(batch, logits(8));
  require(mtp_scratch_greedy_decide(initial, {4, eos}, batch, eos,
                                    decision, error),
          "verified proposed EOS remains an output");
  require(decision.accepted == 1 && decision.pending == eos,
          "commit prefix before EOS, leave EOS pending");

  batch.back() = std::numeric_limits<float>::quiet_NaN();
  require(!mtp_scratch_greedy_decide(initial, {4, eos}, batch, eos,
                                     decision, error),
          "nonfinite unused row rejects whole batched result");

  error.clear();
  require(!mtp_scratch_validate_request({4}, eos, 63, 64, 1,
                                        logits(4), error),
          "request must reserve K+1 output slots");
  error.clear();
  require(!mtp_scratch_validate_request({4}, eos, 64, 64, 2,
                                        logits(4), error),
          "request must fit start position and proposal in capacity");
  error.clear();
  require(!mtp_scratch_validate_request({eos, 4}, eos, 0, 64, 3,
                                        logits(4), error),
          "proposal tokens after EOS are rejected");
  error.clear();
  require(!mtp_scratch_validate_request({pp2::MTP_SCRATCH_VOCAB}, eos, 0,
                                        64, 2, logits(4), error),
          "out of vocabulary proposal is rejected");

  std::cout << "PASS PP2_MTP_BATCH_SCRATCH_CPU assertions=" << assertions
            << " GPU=NOT_RUN\n";
}
