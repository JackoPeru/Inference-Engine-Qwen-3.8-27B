# HERMES-27 — P1-B bounded gguf_dump startup in tokenizer bridge

Date: **2026-11-14**. **Status: implementation complete; Windows Python AST PASS; eight independent Linux CPU smoke cases PASS; exact nine-case unit-test module still awaits the prime's Linux runner. Production/GPU: NO-GO.** This worker owns only the three paths in this report. No source outside the assigned files, Git, network, SSH, services or GPU was used.

## Root cause and exact frozen base

- Original `serving/tokenizer_bridge.py` SHA256: `f04ea28c71214a9636c93f2643a84d4b1b16e18584b65fb5b17770030ee74e98` (verified before edit).
- Original source lines **88–90** called `subprocess.check_output([args.gguf_dump, args.model, '--chat-template'], text=True)` with no timeout, no stdout bound and no independently owned child group. If gguf_dump hung, filled output endlessly, or forked a descendant inheriting stdout, Python could fail to send `{ready: ...}` to its parent; the C++ startup bridge could then time out while the dump process or its descendants survived.
- Retained unchanged: `Tokenizer.from_file`, ByteLevel capability detection, GGUF template passed to `ImmutableSandboxedEnvironment`, `raise_exception`, all `encode/decode/stream_*` operations, JSON line protocol and existing startup `{"error": ...}` error framing.

## Narrow source change

**Modified only** `serving/tokenizer_bridge.py`, SHA256 **`ec880747272ec6f7f9bc4178f1aeaecfa35c7cbb0e69e25b521f42c55870ab7a`** (Windows freeze, also verified byte-identical in the independent offline Linux sandbox). The new `load_gguf_chat_template()` replaces the single unbounded call at new line **235**. Its constraints:

1. Uses `subprocess.Popen([gguf_dump, model, '--chat-template'], stdin=DEVNULL, stdout=PIPE, stderr=PIPE, close_fds=True, start_new_session=True)`. No shell and no signal to any pre-existing process group.
2. One `time.monotonic()` end-to-end **10-second** deadline covers output collection **and** the child exit. `selectors` reads both pipes nonblocking, so a full stderr pipe cannot deadlock stdout reading, and a descendant holding inherited pipes open cannot extend startup indefinitely.
3. Hard limits are **1,048,576 stdout bytes** (template) and **65,536 stderr bytes**. One extra byte triggers immediate error; no unbounded `communicate()` buffer. UTF-8 decoding remains strict on successful output. Nonzero exit status and bounded stderr become an exception that the existing `main()` converts into one JSON startup error.
4. Failure cleanup sends **SIGTERM only to the fresh `gguf_dump` session/process group** and allows **0.4 s** for all live members to exit, as determined from Linux `/proc/*/stat` with zombie states excluded. **SIGKILL is reserved for group members surviving grace** or exceptional failure to reap the direct leader, not routine cleanup. Process-group signaling precedes leader reaping to avoid PID/PGID reuse. Once the leader has been reaped after a completed normal read, no numeric group-ID signal is attempted. All own stdout/stderr handles are closed.
5. A child that exits but leaves active same-group descendants behind is rejected before reaping the leader. `waitid(WNOWAIT)` first verifies that the leader has exited without releasing its PID; a final `/proc` group scan then excludes a fork-between-check-and-wait race. Descendants that deliberately create their **own** process group or session can escape a group-only cleanup; there is no safe general way to kill such processes without expanding authority. The source does **not** claim arbitrary descendant containment or physical process namespace isolation; Linux namespace/cgroup restrictions would be a distinct production hardening task.

The existing parent C++ bridge has its own **15-second** startup response wait. The new 10 s limit plus failure cleanup is designed to fit this budget in ordinary host conditions; it cannot guarantee timing under uninterruptible kernel I/O, systemic CPU starvation, or a broken `/proc` mount.

## Synthetic CPU tests, exclusively new path

New `serving/tests/test_tokenizer_dump_timeout_cpu.py`, SHA256 **`8cb06391c02e7edbd1942eb972a800bfa3b800ff01f6585cf118dd48e6e6b952`**. Pure stdlib, imports production bridge by file path, runs no gguf/model/GPU/network. Its disposable executable Python `gguf_dump` emulates the same positional arguments and modes:

- Success with Unicode template, `model` filename containing spaces and shell metacharacters, and exact `--chat-template` argv identity (no shell interpretation).
- Nonzero exit code **7**, bounded stderr and explicit error.
- A dump that hangs forever after startup; test overrides **only the in-process Python module constant** to 0.25 s to keep deterministic fixtures fast. No production environment timeout override was added.
- A dump spawning a sleeping descendant inheriting stdout/stderr, and a leader that exits leaving those descriptors held open; both must time out and leave no *live* same-group child. Zombie processes are harmless and await normal OS reaping.
- An intentionally SIGTERM-resistant same-group descendant, validating escalation **only** after grace.
- Independent stdout and stderr output-limit exceedance.
- End-to-end real `tokenizer_bridge.py` execution with fake, local-only `tokenizers` and `jinja2.sandbox` Python modules: normal `ready` + `encode` + `decode` JSON responses; failure emits **one** startup `error` JSON and no false `ready`.

For each unit fixture, the test shortens the function's deadline to **2 s** using `unittest.mock.patch.object`, allowing cold-start Python overhead on a busy CPU runner. The production constant remains **10 s**. Every test uses isolated temporary child executables and no network services. There is no shell invocation.

## Verification record

| Gate | Actual result |
|---|---|
| Input source SHA before edit | **PASS**: `f04ea28c...` exact |
| Windows Python 3.11.15 AST parse of both resulting Python files | **PASS**: `AST_PARSE_PASS 2; python 3.11.15`, exit 0 |
| SHA frozen for changed source + new CPU test | **PASS**, hashes above |
| Independent Linux CPU smoke of exact frozen source SHA | **PASS**, 8/8 scenarios, no GPU/network/SSH; see measurements below |
| The new nine-method Python unit-test script itself (including full JSON protocol) | **NOT RUN**: shared workspace runner is Windows-only; prime must execute it on its Linux runner |
| Real `gguf_dump` on GGUF / real Jinja tokenizer startup | **NOT RUN**: task requires synthetic CPU witness and no GPU/services |
| End-to-end C++ `hermes_server` host integration, CUDA 12.8 compile | **DELEGATED TO PRIME** |

Run on an **isolated Linux CPU runner** with Python 3.11+ and `/proc` mounted, against the frozen files:

```bash
python3 -B serving/tests/test_tokenizer_dump_timeout_cpu.py
```

### Actual independent offline Linux source smoke

An isolated local Linux Python environment was used to execute a byte-identical copy of the frozen `serving/tokenizer_bridge.py` (SHA256 `ec880747...` checked on Linux) against executable disposable `gguf_dump` fixtures, with the function timeout shortened to 0.7 s for hangs and 1.5 s for the finite-output modes. **These are separate smoke probes, not an execution of the newly authored nine-method test module.** Actual output:

```text
ok        0.853s OK:'template happy\n'
error     0.705s RuntimeError:gguf_dump failed (exit 7): bad
stdout    0.544s ValueError:gguf_dump stdout exceeded size limit
stderr    0.499s ValueError:gguf_dump stderr exceeded size limit
hung      0.711s TimeoutError:gguf_dump chat template timed out
child     0.724s TimeoutError:... descendant_alive=False
orphan    0.724s TimeoutError:... descendant_alive=False
resistant 0.724s TimeoutError:... descendant_alive=False
```

No GGUF, CUDA, backend server, network or shared-services were used in these CPU smoke cases. They demonstrate basic timeout/output caps/owned-group cleanup, but **not** the full production startup JSON protocol or integration with the C++ server.

Expected successful outcome is all nine test methods passing, **not** a claim of observed PASS. If any test fails, preserve the exact output and source SHA and keep P1-B / deployment marked **NO-GO** until corrected and independently revalidated. No test script or CMake registration existing prior to this task was modified.
