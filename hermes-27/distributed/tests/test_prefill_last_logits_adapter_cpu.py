#!/usr/bin/env python3
"""CPU/OFFLINE strict adapter witness for the real PP2 last-logits entrypoint.

Two independent executable CPU witnesses:
  1. Extract the *exact production* PP2StepBackend::prefill/close definitions
     into a hermetic fake-pp2 translation unit. This proves T1/T3/T64 final
     rows, move-only handoff, shape, error and state-ownership boundaries.
  2. Compile the actual HERMES_ADMISSION_CPU_ONLY ContinuousScheduler with a
     separate StepBackend mock. This proves the default route is untouched,
     seeded T<=64 uses the same state, and failed/poisoned/cancelled seeded
     requests never replay the prompt or allocate a second decode state.

Neither witness runs CUDA or establishes real GGUF numerical equivalence.
Source-negative mutants are checked in memory only; source files are read-only.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
BATCH_PATH = ROOT / "distributed/pp2_batch.cu"
BATCH_HEADER_PATH = ROOT / "distributed/pp2_batch.hpp"
FWD_PATH = ROOT / "distributed/pp2_fwd.cu"
FWD_HEADER_PATH = ROOT / "distributed/pp2_fwd.hpp"
FWD_SOURCE_HPP_SHAS = {
    "31fac23561ee1d3f05a46253692c6ce99e4b9b6409c285d2863366bf756e250d":
        "e9d534baca01031a8469db453b13db8f922356a6ad341c46b5d46f7dea4bf0cd",
    "405c15c5c125b0784b3bb7b59b23e3838c4207863d15b4283c791996b84020f0":
        "e9d534baca01031a8469db453b13db8f922356a6ad341c46b5d46f7dea4bf0cd",
    "da1d95bf84ebffd7e3370b036c748342661ae20f59638aa0a44664f516810638":
        "edff1a1d9ba80c76846b589ee8c9b36f613a7f6df862b307e1acc2a82c07bdaf",
}
VOC = 248320


def check_source_pair(fwd_sha: str, hpp_sha: str) -> None:
    if FWD_SOURCE_HPP_SHAS.get(fwd_sha) != hpp_sha:
        raise AssertionError("PP2 forward/header source pair mismatch")


def extract_function(source: str, marker: str) -> str:
    """Balanced extraction of a single real production function definition."""
    if source.count(marker) != 1:
        raise AssertionError(f"missing/nonunique production marker: {marker}")
    start = source.index(marker)
    opening = source.find("{", start)
    if opening == -1:
        raise AssertionError("missing function body")
    depth = 0
    for i in range(opening, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[start:i + 1]
    raise AssertionError("unbalanced source function")


def adapter_function(source: str) -> str:
    return extract_function(source, "PrefillResult PP2StepBackend::prefill(")


def check_contract(batch: str, header: str, fwd: str, fwd_header: str) -> None:
    body = adapter_function(batch)
    def need(needle: str, message: str) -> None:
        if needle not in body:
            raise AssertionError(message)

    need("last_logits.clear();", "existing output-clear on entry missing")
    need("if (prompt.empty() || prompt.size() > 64)", "T1..64 guard missing")
    need("return PrefillResult::unsupported;", "untouched unsupported route missing")
    need("if (!state)", "null-state guard missing")
    need("!ds.inited || ds.ever_advanced || prompt.size() > static_cast<size_t>(ds.capacity)",
         "unchanged-state/capacity guard missing")
    need("pp2::prefill_into_decode_state_last_logits(prompt, ds, stats, error)",
         "exact lower PP2 last-logits API not wired")
    need("constexpr size_t VOC = 248320u;", "vocabulary contract drift")
    need("if (final.size() != VOC)", "exact single-row output shape not enforced")
    need("if (error.empty()) error = \"seeded prefill returned incomplete logits\";",
         "incomplete-row failure classification missing")
    need("last_logits = std::move(final);", "move-only last-row handoff missing")
    need("return PrefillResult::seeded;", "successful seeded classification missing")
    if "pp2::prefill_into_decode_state(" in body or "last_logits.assign(" in body:
        raise AssertionError("full-T prefill or last-row copy reintroduced")
    if "prompt.size() * VOC" in body or "full.end()" in body:
        raise AssertionError("T*VOC materialization/slice in adapter")
    if body.count("pp2::prefill_into_decode_state_last_logits(") != 1:
        raise AssertionError("duplicate PP2 last-only invocation")

    # The existing CPU-only mock must never need the production CUDA adapter.
    guard = batch.rfind("#ifndef HERMES_ADMISSION_CPU_ONLY", 0,
                        batch.index("PrefillResult PP2StepBackend::prefill("))
    end = batch.find("#endif // HERMES_ADMISSION_CPU_ONLY", guard)
    if not guard >= 0 or end < batch.index("PrefillResult PP2StepBackend::prefill("):
        raise AssertionError("adapter leaked into HERMES_ADMISSION_CPU_ONLY")
    if "bool enable_batched_prefill = false;" not in header:
        raise AssertionError("default seeded prefill accidentally enabled")
    if "if (config_.enable_batched_prefill && job->request.prompt.size() <= 64)" not in batch:
        raise AssertionError("explicit opt-in scheduling gate missing")
    if "finish(job, JobStatus::failed," not in batch:
        raise AssertionError("seeded failure terminal classification missing")
    if "if (result == PrefillResult::seeded)" not in batch:
        raise AssertionError("seeded success classification missing")
    if "'unsupported' guarantees no state mutation" not in batch:
        raise AssertionError("untouched fallback guarantee missing")
    if "ready completion requires parallel async backend and forbids seeded prefill" not in batch:
        raise AssertionError("ready-versus-seed mutual exclusion removed")

    last_sig = "std::vector<float> prefill_into_decode_state_last_logits("
    full_sig = "std::vector<float> prefill_into_decode_state("
    if fwd.count(last_sig) != 1 or fwd_header.count(last_sig) != 1:
        raise AssertionError("real new PP2 API signature missing or duplicated")
    if fwd.count(full_sig) != 1 or fwd_header.count(full_sig) != 1:
        raise AssertionError("legacy full-logit API modified or removed")
    if "return prefill_into_decode_state_impl(ids,ds,st,err,h_last_out,true);" not in fwd:
        raise AssertionError("real last-only implementation no longer forwards true")
    if "return prefill_into_decode_state_impl(ids,ds,st,err,h_last_out,false);" not in fwd:
        raise AssertionError("real legacy API no longer forwards false")
    if "if(last_only && bf16){" not in fwd or (
        'err="seeded last-logits prefill rejects BF16 full-logit quality mode";' not in fwd
    ):
        raise AssertionError("BF16 full-quality gate no longer rejects last-only")
    if "return fail();" not in fwd.split("if(last_only && bf16){", 1)[1].split("}", 1)[0]:
        raise AssertionError("BF16 last-only error no longer poisons/frees owned state")
    if "const size_t output_rows=last_only?1:T;" not in fwd:
        raise AssertionError("shared seeded stateful output-row contract drift")
    if "std::vector<float> logits((size_t)output_T*VOC);" not in fwd:
        raise AssertionError("GPU host logits shape no longer last-row bounded")
    if "ds.ever_advanced=true;" not in fwd:
        raise AssertionError("seeded state must advance once on successful prefill")


ADAPTER_FIXTURE = r'''
#include "pp2_fwd.hpp"
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <cstdio>

namespace pp2batch {
enum class PrefillResult { unsupported, success, failed, seeded = success };
class PP2StepBackend {
 public:
  PrefillResult prefill(void*, const std::vector<int>&, std::vector<float>&,
                        std::string&);
  void close(void*) noexcept;
};
}

namespace {
constexpr size_t kFakeVoc = 248320u;
enum class Mode { normal, short_row, extra_row, fail, bf16 };
Mode mode = Mode::normal;
int last_calls = 0, full_calls = 0, decoder_steps = 0, frees = 0;
size_t last_returned_size = 0, largest_returned_size = 0;
float* last_returned_ptr = nullptr;

void verify(bool pass, const char* msg) {
  if (!pass) throw std::runtime_error(msg);
}
void reset() {
  mode = Mode::normal;
  last_calls = full_calls = decoder_steps = frees = 0;
  last_returned_size = largest_returned_size = 0;
  last_returned_ptr = nullptr;
}
pp2::DecodeState* state(int capacity, bool inited = true,
                        bool advanced = false) {
  auto* ds = new pp2::DecodeState{};
  ds->capacity = capacity;
  ds->inited = inited;
  ds->ever_advanced = advanced;
  return ds;
}
}

namespace pp2 {
void decode_free(DecodeState& ds) {
  if (ds.inited) ++frees;
  ds.inited = false;
}
std::vector<float> prefill_into_decode_state(
    const std::vector<int>&, DecodeState&, Stats&, std::string&,
    std::vector<float>*) {
  ++full_calls;
  throw std::runtime_error("forbidden full-T legacy call");
}
std::vector<float> prefill_into_decode_state_last_logits(
    const std::vector<int>& ids, DecodeState& ds, Stats&, std::string& err,
    std::vector<float>*) {
  ++last_calls;
  verify(ds.inited && !ds.ever_advanced, "invalid lower state owner");
  if (mode == Mode::fail || mode == Mode::bf16) {
    err = mode == Mode::bf16 ? "BF16 full-logit quality required"
                             : "seeded lower state poisoned";
    decode_free(ds); // lower PP2 frees partial state; adapter must not replay.
    return {};
  }
  const size_t n = mode == Mode::short_row ? kFakeVoc - 1 :
                   mode == Mode::extra_row ? kFakeVoc + 1 : kFakeVoc;
  std::vector<float> output(n, -1.f);
  if (n >= kFakeVoc) {
    output[2] = 1.f;
    output[kFakeVoc - 1] = static_cast<float>(ids.size() * 100 + ids.back());
  }
  if (mode == Mode::short_row || mode == Mode::extra_row) {
    err = "seeded lower incomplete logits";
    decode_free(ds);
  } else {
    ds.ever_advanced = true;
    ds.klen[3] = static_cast<int>(ids.size());
  }
  last_returned_size = output.size();
  largest_returned_size = std::max(largest_returned_size, output.size());
  last_returned_ptr = output.data();
  return output;
}
}

namespace pp2batch {
/*EXACT_PRODUCTION_PREFILL*/
/*EXACT_PRODUCTION_CLOSE*/
}

int main() {
  pp2batch::PP2StepBackend backend;
  for (int T : {1, 3, 64}) {
    reset();
    auto* ds = state(T);
    std::vector<int> prompt(static_cast<size_t>(T), 7);
    prompt.back() = 13;
    std::vector<float> last(3, 42.f);
    std::string err;
    const auto status = backend.prefill(ds, prompt, last, err);
    verify(status == pp2batch::PrefillResult::seeded && err.empty(),
           "valid T1/T3/T64 prefill should seed");
    verify(last.size() == kFakeVoc && last[kFakeVoc - 1] == T * 100 + 13,
           "must return only T-th row, not first or entire T*VOC");
    verify(last.data() == last_returned_ptr && last_returned_size == kFakeVoc &&
           largest_returned_size == kFakeVoc,
           "adapter must MOVE exact VOC vector without second row copy");
    verify(ds->ever_advanced && ds->klen[3] == T &&
           last_calls == 1 && full_calls == 0 && decoder_steps == 0,
           "single owner seeded without legacy call or next decode step");
    backend.close(ds);
    verify(frees == 1, "exactly one lower state release after success");
    std::printf("ADAPTER_ROW_T%d_PASS\n", T);
  }
  for (int invalid_T : {0, 65}) {
    reset();
    auto* ds = state(128);
    std::vector<float> last(3, 42.f);
    std::string err;
    std::vector<int> prompt(static_cast<size_t>(invalid_T), 7);
    const auto status = backend.prefill(ds, prompt, last, err);
    verify(status == pp2batch::PrefillResult::unsupported &&
           last.empty() && ds->inited && !ds->ever_advanced &&
           last_calls == 0 && full_calls == 0,
           "unsupported T0/T65 must leave owner untouched");
    backend.close(ds);
    verify(frees == 1, "unsupported owner released once by caller");
  }
  {
    reset();
    std::vector<float> last(2, 9.f);
    std::string err;
    verify(backend.prefill(nullptr, {7}, last, err) ==
           pp2batch::PrefillResult::failed &&
           last.empty() && !err.empty() && last_calls == 0,
           "null adapter state fails closed without lower call");
  }
  for (int state_case : {0, 1, 2}) {
    reset();
    auto* ds = state(state_case == 2 ? 1 : 3,
                     state_case != 0, state_case == 1);
    std::vector<float> last(2, 9.f);
    std::string err;
    verify(backend.prefill(ds, {7, 8, 9}, last, err) ==
           pp2batch::PrefillResult::failed &&
           last.empty() && !err.empty() && last_calls == 0,
           "uninitialized/advanced/under-capacity state must fail before seed");
    backend.close(ds);
    verify(frees == (state_case == 0 ? 0 : 1),
           "invalid state owner closed once if initialized");
  }
  for (Mode failure : {Mode::short_row, Mode::extra_row,
                       Mode::fail, Mode::bf16}) {
    reset();
    mode = failure;
    auto* ds = state(3);
    std::vector<float> last(2, 9.f);
    std::string err;
    const auto result = backend.prefill(ds, {7, 8, 9}, last, err);
    verify(result == pp2batch::PrefillResult::failed &&
           last.empty() && !err.empty() &&
           last_calls == 1 && full_calls == 0 && decoder_steps == 0,
           "short/extra/poison/BF16 must fail without replay or partial success");
    verify(!ds->inited, "mock lower failure poisons owned state");
    backend.close(ds);
    verify(frees == 1, "already-poisoned state close is idempotent");
  }
  std::puts("ADAPTER_EXTRACTED_CPP_MOCK_PASS T1_T3_T64_SINGLE_OWNER");
  return 0;
}
'''


SCHEDULER_FIXTURE = r'''
#include "pp2_batch.hpp"
#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace pp2batch;
enum class Mode { success, unsupported, failed, poisoned };
struct Backend final : StepBackend {
  struct State {
    int position = 0;
    bool poisoned = false;
  };
  Mode mode = Mode::success;
  int opens = 0, closes = 0, steps = 0, seeds = 0, early_free = 0;
  bool open(int, void*& p, std::string&) override {
    ++opens;
    p = new State{};
    return true;
  }
  bool step(void* p, int, long pos, std::vector<float>& logits,
            std::string& err) override {
    State& state = *static_cast<State*>(p);
    if (state.poisoned || pos != state.position++) {
      err = "poisoned/replayed state";
      return false;
    }
    ++steps;
    logits.assign(8, -1.f);
    logits[2] = 1.f;
    return true;
  }
  PrefillResult prefill(void* p, const std::vector<int>& prompt,
                        std::vector<float>& logits,
                        std::string& err) override {
    ++seeds;
    State& state = *static_cast<State*>(p);
    if (mode == Mode::unsupported) return PrefillResult::unsupported;
    if (mode == Mode::failed || mode == Mode::poisoned) {
      err = "fake seeded request failure";
      state.poisoned = true;
      return PrefillResult::failed;
    }
    state.position = static_cast<int>(prompt.size());
    logits.assign(8, -1.f);
    logits[2] = 1.f;
    return PrefillResult::seeded;
  }
  void close(void* p) noexcept override {
    if (!p) return;
    ++closes;
    delete static_cast<State*>(p);
  }
};

void verify(bool result, const char* label) {
  if (!result) throw std::runtime_error(label);
}
void run(int T, bool seeded, Mode mode, bool cancel_admitted = false) {
  Backend backend;
  backend.mode = mode;
  SchedulerConfig cfg;
  cfg.vocab_size = 8;
  cfg.max_context = 128;
  cfg.max_active = 1;
  cfg.max_queued = 2;
  cfg.steps_per_tick = 16;
  cfg.max_retained = 16;
  cfg.enable_batched_prefill = seeded;
  int terminals = 0, tokens = 0, admitted = 0;
  JobStatus final_status = JobStatus::queued;
  ContinuousScheduler* scheduler_ptr = nullptr;
  cfg.on_event = [&](const SchedulerEvent& ev) {
    if (ev.kind == EventKind::admitted) {
      ++admitted;
      if (cancel_admitted) scheduler_ptr->cancel(ev.id);
    }
    if (ev.kind == EventKind::token) ++tokens;
    if (ev.kind == EventKind::terminal) {
      ++terminals;
      final_status = ev.status;
      verify(ev.prompt_consumed == static_cast<size_t>(T) ||
             ev.status == JobStatus::failed,
             "terminal prompt usage must match seeded state or be a failure");
    }
  };
  ContinuousScheduler scheduler(cfg, backend);
  scheduler_ptr = &scheduler;
  std::vector<int> prompt(static_cast<size_t>(T), 7);
  verify(scheduler.enqueue({"s", prompt, 1}).code == SubmitCode::accepted,
         "request accepted");
  for (int tick = 0; tick < 100 && terminals == 0; ++tick)
    scheduler.tick();
  scheduler.shutdown();
  const auto metrics = scheduler.metrics();
  verify(terminals == 1 && backend.opens == 1 && backend.closes == 1 &&
         backend.early_free == 0 && metrics.active == 0,
         "one state, one terminal, no duplicate backend owner");
  const bool attempted = seeded && T <= 64;
  verify(backend.seeds == (attempted ? 1 : 0),
         "seeded backend must run strictly under explicit opt-in T<=64");
  if (!attempted || mode == Mode::unsupported)
    verify(backend.steps == T && tokens == 1 &&
           final_status == JobStatus::completed,
           "default/unsupported must decode prompt without state duplication");
  else if (mode == Mode::failed || mode == Mode::poisoned)
    verify(backend.steps == 0 && tokens == 0 &&
           final_status == JobStatus::failed &&
           metrics.prefill_failed_total == 1 &&
           metrics.completed_total == 0,
           "failed poisoned seed cannot replay or report completed");
  else if (cancel_admitted)
    verify(backend.steps == 0 && tokens == 0 && admitted == 1 &&
           final_status == JobStatus::cancelled &&
           metrics.completed_total == 0 && metrics.cancelled_total == 1,
           "cancel at admitted must release one owner and emit no token");
  else
    verify(backend.steps == 0 && tokens == 1 && admitted == 1 &&
           final_status == JobStatus::completed &&
           metrics.prefill_seeded_total == 1 &&
           metrics.prefill_prompt_tokens_total == static_cast<size_t>(T),
           "seeded last row must count one completion token and prompt usage");
  std::printf("SCHEDULER_CASE_T%d_SEED%d_PASS\n", T, seeded ? 1 : 0);
}
}

int main() {
  for (int T : {1, 3, 64}) {
    run(T, false, Mode::success);
    run(T, true, Mode::success);
  }
  run(65, true, Mode::success);
  run(3, true, Mode::unsupported);
  run(3, true, Mode::failed);
  run(3, true, Mode::poisoned);
  run(3, true, Mode::success, true);
  std::puts("ACTUAL_SCHEDULER_CPU_ONLY_MOCK_PASS 11_CASES");
  return 0;
}
'''


def compiler() -> tuple[str, Path | None] | None:
    if os.name == "nt":
        for year in ("2022", "2026"):
            for edition in ("Community", "Professional", "Enterprise", "BuildTools"):
                path = Path(f"C:/Program Files/Microsoft Visual Studio/{year}/"
                            f"{edition}/VC/Auxiliary/Build/vcvars64.bat")
                if path.exists():
                    return ("msvc", path)
        return None
    for program in ("g++", "clang++"):
        if shutil.which(program):
            return (program, None)
    return None


def compile_run(source: str, *, actual_scheduler: bool) -> str:
    choice = compiler()
    if choice is None:
        raise unittest.SkipTest("No preinstalled C++ compiler: source-only CPU checks")
    which, vcvars = choice
    with tempfile.TemporaryDirectory(prefix="h27_last_logits_adapter_cpu_") as td:
        temp = Path(td)
        harness = temp / "harness.cpp"
        harness.write_text(source, encoding="utf-8")
        executable = temp / ("harness.exe" if os.name == "nt" else "harness")
        files = [harness]
        if actual_scheduler:
            files.append(BATCH_PATH)
        if which == "msvc":
            import subprocess as sp
            args = ["cl.exe", "/nologo", "/std:c++20", "/EHsc",
                    "/utf-8", "/W4", "/WX", "/TP", "/Od", "/Zi",
                    "/fsanitize=address", f"/I{ROOT / 'distributed'}",
                    f"/Fo:{temp}{os.sep}", f"/Fe:{executable}"]
            if actual_scheduler:
                args.append("/DHERMES_ADMISSION_CPU_ONLY")
            args.extend(str(path) for path in files)
            # Windows subprocess.list2cmdline quotes a multi-word argument
            # passed after cmd.exe /c *as a whole*, producing a malformed
            # nested quote before 'call "vcvars64.bat"'. A task-owned
            # temporary .cmd preserves exactly the compiler/environment
            # command-line and does not modify the shared repository.
            batch = temp / "build_and_run.cmd"
            batch.write_text(
                "@echo off\n"
                f'call "{vcvars}" >nul || exit /b 91\n'
                + sp.list2cmdline(args) + " || exit /b 92\n"
                f'"{executable}" || exit /b 93\n',
                encoding="ascii",
            )
            executed = sp.run(["cmd.exe", "/d", "/c", str(batch)],
                              cwd=ROOT, text=True, capture_output=True,
                              timeout=120)
        else:
            args = [which, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                    "-pthread", "-O1", "-g", "-fsanitize=address,undefined",
                    "-fno-omit-frame-pointer", "-I", str(ROOT / "distributed")]
            if actual_scheduler:
                args.append("-DHERMES_ADMISSION_CPU_ONLY")
            args += ["-x", "c++", *(str(file) for file in files),
                     "-o", str(executable)]
            built = subprocess.run(args, cwd=ROOT, text=True,
                                   capture_output=True, timeout=120)
            if built.returncode:
                raise AssertionError("Linux CPU compilation failed:\n" +
                                     built.stdout + built.stderr)
            executed = subprocess.run([str(executable)], cwd=ROOT, text=True,
                                      capture_output=True, timeout=60)
        if executed.returncode:
            raise AssertionError(
                f"CPU witness exited {executed.returncode}:\n"
                + executed.stdout + "\n" + executed.stderr
            )
        return executed.stdout


class LastLogitsAdapterCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.batch = BATCH_PATH.read_text(encoding="utf-8")
        cls.header = BATCH_HEADER_PATH.read_text(encoding="utf-8")
        cls.fwd = FWD_PATH.read_text(encoding="utf-8")
        cls.fwd_header = FWD_HEADER_PATH.read_text(encoding="utf-8")

    def test_01_frozen_dependency_and_source_contract(self) -> None:
        fwd_sha = hashlib.sha256(FWD_PATH.read_bytes()).hexdigest()
        hpp_sha = hashlib.sha256(FWD_HEADER_PATH.read_bytes()).hexdigest()
        self.assertEqual({
            "31fac23561ee1d3f05a46253692c6ce99e4b9b6409c285d2863366bf756e250d":
                "e9d534baca01031a8469db453b13db8f922356a6ad341c46b5d46f7dea4bf0cd",
            "405c15c5c125b0784b3bb7b59b23e3838c4207863d15b4283c791996b84020f0":
                "e9d534baca01031a8469db453b13db8f922356a6ad341c46b5d46f7dea4bf0cd",
        }, {sha: FWD_SOURCE_HPP_SHAS[sha] for sha in (
            "31fac23561ee1d3f05a46253692c6ce99e4b9b6409c285d2863366bf756e250d",
            "405c15c5c125b0784b3bb7b59b23e3838c4207863d15b4283c791996b84020f0",
        )})
        check_source_pair(fwd_sha, hpp_sha)
        check_contract(self.batch, self.header, self.fwd, self.fwd_header)

    def test_02_output_geometry_T1_T3_T64(self) -> None:
        for T in (1, 3, 64):
            with self.subTest(T=T):
                self.assertEqual(VOC, 248320)
                self.assertEqual((T - 1) * VOC + VOC, T * VOC)
                self.assertEqual(VOC * 4, 993280)
                self.assertLessEqual(VOC * 4, T * VOC * 4)
        self.assertEqual(64 * VOC * 4, 63569920)

    def test_03_strict_negative_source_mutants(self) -> None:
        with self.assertRaisesRegex(AssertionError, "source pair mismatch"):
            check_source_pair(
                "da1d95bf84ebffd7e3370b036c748342661ae20f59638aa0a44664f516810638",
                "e9d534baca01031a8469db453b13db8f922356a6ad341c46b5d46f7dea4bf0cd",
            )
        body = adapter_function(self.batch)
        mutations = (
            ("pp2::prefill_into_decode_state_last_logits(prompt, ds, stats, error)",
             "pp2::prefill_into_decode_state(prompt, ds, stats, error)"),
            ("if (final.size() != VOC)",
             "if (final.size() != prompt.size() * VOC)"),
            ("last_logits = std::move(final);",
             "last_logits.assign(final.end() - VOC, final.end());"),
            ("if (prompt.empty() || prompt.size() > 64)",
             "if (prompt.empty() || prompt.size() > 65)"),
            ("!ds.inited || ds.ever_advanced || prompt.size() > static_cast<size_t>(ds.capacity)",
             "!ds.inited || prompt.size() > static_cast<size_t>(ds.capacity)"),
            ("return PrefillResult::unsupported;",
             "return PrefillResult::failed;"),
            ("return PrefillResult::seeded;",
             "return PrefillResult::failed;"),
            ("last_logits.clear();", "last_logits.resize(0);"),
        )
        for old, new in mutations:
            with self.subTest(mutant=old[:42]):
                self.assertEqual(body.count(old), 1, "mutant anchor not unique")
                mutant = self.batch.replace(body, body.replace(old, new, 1), 1)
                with self.assertRaises(AssertionError):
                    check_contract(mutant, self.header, self.fwd, self.fwd_header)
        fwd_mutants = (
            ('if(last_only && bf16){', 'if(false){'),
            ('return prefill_into_decode_state_impl(ids,ds,st,err,h_last_out,true);',
             'return prefill_into_decode_state_impl(ids,ds,st,err,h_last_out,false);'),
            ('const size_t output_rows=last_only?1:T;',
             'const size_t output_rows=T;'),
        )
        for old, new in fwd_mutants:
            with self.subTest(fwd_mutant=old):
                self.assertIn(old, self.fwd)
                changed = self.fwd.replace(old, new, 1)
                with self.assertRaises(AssertionError):
                    check_contract(self.batch, self.header, changed, self.fwd_header)
        with self.assertRaises(AssertionError):
            check_contract(self.batch,
                           self.header.replace("bool enable_batched_prefill = false;",
                                               "bool enable_batched_prefill = true;", 1),
                           self.fwd, self.fwd_header)

    def test_04_exact_real_adapter_compiled_with_fake_pp2(self) -> None:
        fixture = ADAPTER_FIXTURE.replace(
            "/*EXACT_PRODUCTION_PREFILL*/", adapter_function(self.batch)
        ).replace(
            "/*EXACT_PRODUCTION_CLOSE*/",
            extract_function(self.batch, "void PP2StepBackend::close("),
        )
        output = compile_run(fixture, actual_scheduler=False)
        for T in (1, 3, 64):
            self.assertIn(f"ADAPTER_ROW_T{T}_PASS", output)
        self.assertIn("ADAPTER_EXTRACTED_CPP_MOCK_PASS", output)

    def test_05_actual_scheduler_cpu_only_fake_backend(self) -> None:
        output = compile_run(SCHEDULER_FIXTURE, actual_scheduler=True)
        for T in (1, 3, 64):
            self.assertIn(f"SCHEDULER_CASE_T{T}_SEED0_PASS", output)
            self.assertIn(f"SCHEDULER_CASE_T{T}_SEED1_PASS", output)
        self.assertIn("ACTUAL_SCHEDULER_CPU_ONLY_MOCK_PASS 11_CASES", output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
