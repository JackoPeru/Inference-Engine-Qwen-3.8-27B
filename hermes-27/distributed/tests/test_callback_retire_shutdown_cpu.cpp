// HERMES-27 CPU-only lifecycle acceptance: terminal-delivery generation
// fences, history trim/OOM, poison, and no-allocation shutdown.
// Real ContinuousScheduler + fake StepBackend. No GPU/model/HTTP/network.
#include "pp2_batch.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
using namespace pp2batch;
using namespace std::chrono;

int checks = 0;
void check(bool condition, const char* why) {
  ++checks;
  if (!condition) throw std::runtime_error(why);
}

struct FakeBackend final : StepBackend {
  struct State { std::atomic<bool> stepping{false}; };
  std::atomic<int> opened{0}, closed{0}, closed_while_step{0}, steps{0};
  bool supports_parallel_steps() const noexcept override { return true; }
  bool open(int, void*& out, std::string&) override {
    out = new State{};
    ++opened;
    return true;
  }
  bool step(void* raw, int, long, std::vector<float>& logits,
            std::string&) override {
    auto* state = static_cast<State*>(raw);
    state->stepping = true;
    ++steps;
    logits.assign(8, -1.f);
    logits[2] = 1.f;
    state->stepping = false;
    return true;
  }
  void close(void* raw) noexcept override {
    auto* state = static_cast<State*>(raw);
    if (state->stepping) ++closed_while_step;
    delete state;
    ++closed;
  }
};

struct EventGate {
  std::mutex mu;
  std::condition_variable cv;
  int old_entered = 0, old_returned = 0, emergency_calls = 0;
  bool release_old = false;
  bool block_first_terminal = true;
  bool throw_first_terminal = false;
  std::vector<JobStatus> statuses;
  std::unordered_map<std::string, int> terminal_by_id;

  void event(const SchedulerEvent& event) {
    if (event.kind != EventKind::terminal) return;
    bool throw_now = false;
    {
      std::unique_lock<std::mutex> guard(mu);
      ++terminal_by_id[event.id];
      statuses.push_back(event.status);
      if (event.id == "X" && ++old_entered == 1 && block_first_terminal) {
        cv.notify_all();
        cv.wait(guard, [&] { return release_old; });
        throw_now = throw_first_terminal;
        ++old_returned;
      }
    }
    cv.notify_all();
    if (throw_now) throw std::bad_alloc();
  }

  void emergency(const std::string& id, JobStatus) noexcept {
    // The borrowed-ID fallback must be usable without any allocation or
    // string copy, including when the last callback throws std::bad_alloc.
    (void)id;
    std::lock_guard<std::mutex> guard(mu);
    ++emergency_calls;
    cv.notify_all();
  }
  bool wait_old() {
    std::unique_lock<std::mutex> guard(mu);
    return cv.wait_for(guard, seconds(3),
                       [&] { return old_entered >= 1; });
  }
  bool wait_terminal_count(const std::string& id, int count) {
    std::unique_lock<std::mutex> guard(mu);
    return cv.wait_for(guard, seconds(3), [&] {
      const auto it = terminal_by_id.find(id);
      return it != terminal_by_id.end() && it->second >= count;
    });
  }
  bool wait_emergency(int count) {
    std::unique_lock<std::mutex> guard(mu);
    return cv.wait_for(guard, seconds(3), [&] {
      return emergency_calls >= count;
    });
  }
  void unblock() {
    {
      std::lock_guard<std::mutex> guard(mu);
      release_old = true;
    }
    cv.notify_all();
  }
};

SchedulerConfig cfg(EventGate& events) {
  SchedulerConfig c;
  c.vocab_size = 8;
  c.max_context = 64;
  c.max_active = 2;
  c.max_queued = 32;
  c.steps_per_tick = 2;
  c.max_retained = 64;
  c.enable_parallel_steps = true;
  c.enable_ready_completion_dispatch = true;
  c.enable_ready_callback_delivery = true;
  c.on_event = [&](const SchedulerEvent& e) { events.event(e); };
  c.on_terminal_delivery_failure = [&](const std::string& id,
                                       JobStatus status) noexcept {
    events.emergency(id, status);
  };
  return c;
}

// Wait for worker acknowledgment, not merely the callback's own CV exit:
// the acknowledgment takes place only AFTER user code has returned and the
// per-job mailbox in-flight reference has been released.
bool await_reuse(ContinuousScheduler& scheduler, const std::string& id) {
  const auto deadline = steady_clock::now() + seconds(3);
  while (steady_clock::now() < deadline) {
    const auto result = scheduler.enqueue({id, {3}, 1});
    if (result.code == SubmitCode::accepted) return true;
    if (result.code != SubmitCode::duplicate) return false;
    std::this_thread::yield();
  }
  return false;
}

void test_queued_terminal_fence(bool retire, bool trim, bool history_oom,
                                bool poisoned) {
  EventGate events;
  events.throw_first_terminal = poisoned;
  FakeBackend backend;
  auto config = cfg(events);
  if (trim) config.max_retained = 0;
  std::atomic<int> history_faults{0};
  if (history_oom) {
    config.terminal_before_history_append = [&] {
      ++history_faults;
      throw std::bad_alloc();
    };
  }
  ContinuousScheduler scheduler(config, backend);
  check(scheduler.enqueue({"X", {1}, 1}).code == SubmitCode::accepted,
        "original queued request accepted");
  check(scheduler.cancel("X"), "original queued request cancelled");
  const bool held = events.wait_old();
  const bool retire_result = retire ? scheduler.retire("X") : true;
  JobSnapshot snapshot;
  const bool kept = scheduler.inspect("X", snapshot);
  const auto early = scheduler.enqueue({"X", {2}, 1});
  // Do not assert before releasing the blocking callback: RED failures must
  // terminate normally rather than deadlock in the scheduler destructor.
  events.unblock();
  const bool emergency_done = !poisoned || events.wait_emergency(1);
  const bool reused_after_ack = await_reuse(scheduler, "X");
  const bool newer_cancel = reused_after_ack && scheduler.cancel("X");
  const bool new_terminal = newer_cancel && events.wait_terminal_count("X", 2);
  scheduler.shutdown();
  const auto metrics = scheduler.metrics();
  check(held && retire_result && kept && snapshot.status == JobStatus::cancelled,
        "closed original stays inspectable while terminal callback is pending");
  check(early.code == SubmitCode::duplicate,
        "ID reuse forbidden while previous terminal callback is outstanding");
  check(emergency_done && reused_after_ack && newer_cancel && new_terminal,
        "ID can be reused after final callback or poison acknowledgment");
  check(metrics.cancelled_total == 2 && metrics.completed_total == 0 &&
            backend.opened == 0 && backend.closed == 0,
        "cancel/reuse never allocated backend state or reported false success");
  if (history_oom)
    check(history_faults == 2 && metrics.terminal_history_failures_total == 2,
          "both history allocation failures preserve callback ID fence");
  if (poisoned) {
    check(events.emergency_calls == 1 &&
              metrics.terminal_delivery_failures_total >= 1,
          "throwing original terminal recovered with one emergency notifier");
  } else {
    check(events.emergency_calls == 0, "ordinary callback does not poison");
  }
  std::printf("PASS queued generation fence retire=%d trim=%d "
              "historyOOM=%d poison=%d\n", retire, trim,
              history_oom, poisoned);
}

struct Pump {
  ContinuousScheduler& scheduler;
  std::atomic<bool> stop{false};
  std::thread thread;
  explicit Pump(ContinuousScheduler& s) : scheduler(s),
      thread([this] {
        while (!stop) {
          scheduler.tick();
          std::this_thread::yield();
        }
      }) {}
  void join() {
    stop = true;
    if (thread.joinable()) thread.join();
  }
  ~Pump() { join(); }
};

void test_active_terminal_retire_and_reuse() {
  EventGate events;
  FakeBackend backend;
  auto config = cfg(events);
  ContinuousScheduler scheduler(config, backend);
  check(scheduler.enqueue({"X", {1}, 1}).code == SubmitCode::accepted,
        "active X accepted");
  Pump pump(scheduler);
  const bool held = events.wait_old();
  pump.join();
  const bool retired = scheduler.retire("X");
  const auto early = scheduler.enqueue({"X", {2}, 1});
  const int old_closed = backend.closed;
  events.unblock();
  const bool accepted = await_reuse(scheduler, "X");
  const bool cancelled = accepted && scheduler.cancel("X");
  const bool terminal = cancelled && events.wait_terminal_count("X", 2);
  scheduler.shutdown();
  const auto m = scheduler.metrics();
  check(held && retired && early.code == SubmitCode::duplicate &&
            old_closed == 1 && accepted && cancelled && terminal,
        "running job closed once; terminal ID reserved through callback completion");
  check(backend.opened == 1 && backend.closed == 1 &&
            backend.closed_while_step == 0 &&
            m.completed_total == 1 && m.cancelled_total == 1,
        "backend state join/close ownership and terminal statuses unchanged");
}

void test_reentrant_retire_from_terminal_callback() {
  FakeBackend backend;
  std::mutex mu;
  std::condition_variable cv;
  std::atomic<int> callback_count{0};
  std::atomic<bool> retire_ok{false}, duplicate_guard{false};
  ContinuousScheduler* scheduler_ptr = nullptr;
  auto config = SchedulerConfig{};
  config.vocab_size = 8;
  config.max_context = 64;
  config.max_active = 2;
  config.max_queued = 32;
  config.steps_per_tick = 2;
  config.enable_parallel_steps = true;
  config.enable_ready_completion_dispatch = true;
  config.enable_ready_callback_delivery = true;
  config.on_event = [&](const SchedulerEvent& event) {
    if (event.id != "X" || event.kind != EventKind::terminal) return;
    if (++callback_count == 1) {
      // Reentrant consumer calls are part of the documented callback
      // contract. Retire is accepted but must not release the generation
      // fence before this callback actually returns.
      retire_ok = scheduler_ptr->retire("X");
      duplicate_guard =
          scheduler_ptr->enqueue({"X", {1}, 1}).code ==
          SubmitCode::duplicate;
    }
    cv.notify_all();
  };
  config.on_terminal_delivery_failure = [](const std::string&,
                                           JobStatus) noexcept {};
  ContinuousScheduler scheduler(config, backend);
  scheduler_ptr = &scheduler;
  check(scheduler.enqueue({"X", {1}, 1}).code == SubmitCode::accepted,
        "reentrant original accepted");
  check(scheduler.cancel("X"), "reentrant original cancelled");
  bool called;
  {
    std::unique_lock<std::mutex> guard(mu);
    called = cv.wait_for(guard, seconds(3), [&] {
      return callback_count.load() >= 1;
    });
  }
  const bool reused_after_return = await_reuse(scheduler, "X");
  const bool cancelled_new = reused_after_return && scheduler.cancel("X");
  scheduler.shutdown();
  check(called && retire_ok && duplicate_guard &&
            reused_after_return && cancelled_new,
        "reentrant retire returns true, blocks same-ID enqueue until ACK");
  check(scheduler.metrics().cancelled_total == 2 &&
            backend.opened == 0 && backend.closed == 0,
        "reentrant callback does not create backend state or false success");
}

void test_synchronous_retire_reuse_unchanged() {
  FakeBackend backend;
  EventGate events;
  events.block_first_terminal = false;
  auto config = cfg(events);
  config.enable_ready_callback_delivery = false;
  ContinuousScheduler scheduler(config, backend);
  check(scheduler.enqueue({"X", {1}, 1}).code == SubmitCode::accepted,
        "legacy synchronous original accepted");
  check(scheduler.cancel("X"), "legacy synchronous original cancelled");
  const bool retired = scheduler.retire("X");
  const auto reused = scheduler.enqueue({"X", {2}, 1});
  check(retired && reused.code == SubmitCode::accepted,
        "opt-in off: synchronous terminal permits immediate post-retire ID reuse");
  check(scheduler.cancel("X"), "legacy synchronous reused request cancelled");
  scheduler.shutdown();
  check(scheduler.metrics().cancelled_total == 2,
        "legacy synchronous counters unchanged");
}

void test_noalloc_shutdown_full_48() {
  EventGate events;
  events.block_first_terminal = false;
  FakeBackend backend;
  auto config = cfg(events);
  config.max_active = 16;
  config.max_queued = 32;
  config.steps_per_tick = 16;
  config.max_retained = 0;
  std::atomic<int> injection{0}, history{0};
  config.shutdown_before_cleanup = [&] {
    ++injection;
    throw std::bad_alloc();
  };
  config.terminal_before_history_append = [&] {
    ++history;
    throw std::bad_alloc();
  };
  ContinuousScheduler scheduler(config, backend);
  for (int i = 0; i < 16; ++i) {
    check(scheduler.enqueue({"A" + std::to_string(i), {1}, 3}).code ==
              SubmitCode::accepted, "first cohort accepted for active states");
  }
  // The first tick may launch admitted + decode. It must admit all 16
  // before new queued requests are enqueued under max_queued=32.
  scheduler.tick();
  const auto admitted = scheduler.metrics();
  for (int i = 0; i < 32; ++i) {
    check(scheduler.enqueue({"Q" + std::to_string(i), {1}, 1}).code ==
              SubmitCode::accepted, "full 32 waiting slots accepted");
  }
  const auto before = scheduler.metrics();
  scheduler.shutdown();
  scheduler.shutdown();  // idempotence must not spawn or leak new workers
  const auto after = scheduler.metrics();
  check(admitted.active == 16 && before.active == 16 && before.queued == 32,
        "48-boundary is exactly 16 active plus 32 waiting states");
  check(injection == 2 && history == 48,
        "both idempotent shutdown calls tolerate injected bad_alloc; "
        "each of 48 terminal histories fails closed once");
  check(after.active == 0 && after.queued == 0 && after.retained == 0 &&
            after.cancelled_total == 48 && after.completed_total == 0 &&
            after.terminal_history_failures_total == 48,
        "48 jobs finalized; no lingering unretained ID tombstones or false successes");
  check(backend.opened == 16 && backend.closed == 16 &&
            backend.closed_while_step == 0,
        "all active backend states freed exactly once before thread joins");
  int deliveries = 0;
  {
    std::lock_guard<std::mutex> guard(events.mu);
    for (const auto& pair : events.terminal_by_id) deliveries += pair.second;
    deliveries += events.emergency_calls;
  }
  check(deliveries == 48,
        "every shutdown job delivered exactly one terminal or fail-closed emergency");
}

bool no_dynamic_shutdown_snapshot(const std::string& source) {
  const auto begin = source.find("void ContinuousScheduler::shutdown()");
  if (begin == std::string::npos) return false;
  const auto end = source.find("#ifndef HERMES_ADMISSION_CPU_ONLY", begin);
  if (end == std::string::npos) return false;
  const auto block = source.substr(begin, end - begin);
  return block.find("std::array<std::shared_ptr<Job>, 16 + 32> jobs{}") !=
             std::string::npos &&
         block.find("jobs.insert(") == std::string::npos &&
         block.find("std::vector<std::shared_ptr<Job>> jobs") ==
             std::string::npos;
}

bool has_retire_generation_fence(const std::string& source) {
  const auto begin = source.find("bool ContinuousScheduler::retire(");
  if (begin == std::string::npos) return false;
  const auto end = source.find("SchedulerMetrics ContinuousScheduler::metrics",
                               begin);
  if (end == std::string::npos) return false;
  const auto block = source.substr(begin, end - begin);
  return block.find("it->second->terminal_id_fenced") != std::string::npos &&
         block.find("it->second->retire_after_terminal_ack = true") !=
             std::string::npos;
}

void test_source_negative_mutant() {
  std::ifstream input("distributed/pp2_batch.cu");
  check(input.good(), "read actual scheduler source for shutdown policy gate");
  const std::string original((std::istreambuf_iterator<char>(input)),
                             std::istreambuf_iterator<char>());
  check(no_dynamic_shutdown_snapshot(original),
        "published shutdown source has fixed 48-entry noalloc snapshot");
  std::string mutant = original;
  const std::string needle =
      "std::array<std::shared_ptr<Job>, 16 + 32> jobs{}";
  const auto at = mutant.find(needle);
  check(at != std::string::npos, "source mutant has exact noalloc declaration");
  mutant.replace(at, needle.size(),
                 "std::vector<std::shared_ptr<Job>> jobs;");
  check(!no_dynamic_shutdown_snapshot(mutant),
        "negative source mutant catches regression to allocating vector");
  check(has_retire_generation_fence(original),
        "published retire source defers removal across pending callback ACK");
  mutant = original;
  const std::string fence = "it->second->retire_after_terminal_ack = true";
  const auto fence_at = mutant.find(fence, mutant.find(
      "bool ContinuousScheduler::retire("));
  check(fence_at != std::string::npos,
        "retire mutant locates exact deferred retirement assignment");
  mutant.erase(fence_at, fence.size());
  check(!has_retire_generation_fence(mutant),
        "negative retire source mutant catches immediate generation release");
}
}  // namespace

int main() {
  try {
    test_queued_terminal_fence(true, false, false, false);
    test_queued_terminal_fence(false, true, false, false);
    test_queued_terminal_fence(false, false, true, false);
    test_queued_terminal_fence(true, false, false, true);
    test_active_terminal_retire_and_reuse();
    test_reentrant_retire_from_terminal_callback();
    test_synchronous_retire_reuse_unchanged();
    test_noalloc_shutdown_full_48();
    test_source_negative_mutant();
    std::printf("PASS callback retire/shutdown CPU assertions=%d\n", checks);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL callback retire/shutdown CPU: %s\n",
                 error.what());
    return 1;
  }
}
