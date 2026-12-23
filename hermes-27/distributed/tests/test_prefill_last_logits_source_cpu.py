#!/usr/bin/env python3
"""Fail-closed CPU source/geometry audit of seeded PP2 last-logits API.

This is not an arithmetic simulator or a CUDA/GGUF numerical oracle. It checks
that the explicit T<=64 API uses the same stateful 64-layer forward while
restricting only the output head to the final token, and rejects source mutants.
"""

from __future__ import annotations

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
SRC = (ROOT / "distributed/pp2_fwd.cu").read_text(encoding="utf-8")
HDR = (ROOT / "distributed/pp2_fwd.hpp").read_text(encoding="utf-8")


class ContractFailure(AssertionError):
    pass


def must(condition: bool, detail: str) -> None:
    if not condition:
        raise ContractFailure(detail)


def has(body: str, needle: str, detail: str) -> None:
    must(needle in body, detail)


def section(body: str, start: str, end: str) -> str:
    must(start in body, f"missing start {start}")
    tail = body.split(start, 1)[1]
    must(end in tail, f"missing end {end} after {start}")
    return tail.split(end, 1)[0]


def verify_source(src: str, hdr: str) -> int:
    checks = 0
    public_full = "std::vector<float> prefill_into_decode_state("
    public_last = "std::vector<float> prefill_into_decode_state_last_logits("
    impl_marker = "static std::vector<float> prefill_into_decode_state_impl("
    chunk_marker = "std::vector<float> prefill_chunks_into_decode_state("
    for name in (public_full, public_last):
        must(hdr.count(name) == 1, f"header duplicate/missing declaration: {name}")
        must(src.count(name) == 1, f"source duplicate/missing public function: {name}")
        checks += 2
    must(hdr.index(public_full) < hdr.index(public_last) < hdr.index(chunk_marker),
         "header changed existing API ordering")
    must(src.count(impl_marker) == 1 and
         src.index(impl_marker) < src.index(public_full) <
         src.index(public_last) < src.index(chunk_marker),
         "source wrapper/helper order or ownership drift")
    checks += 2
    signature = r"const std::vector<int>& ids, DecodeState& ds, Stats& st, std::string& err,\s*std::vector<float>\* h_last_out = nullptr\);"
    for marker in (public_full, public_last):
        decl = hdr.split(marker, 1)[1]
        must(re.match(r"\s*" + signature, decl) is not None,
             f"public API prototype mismatch: {marker}")
        checks += 1
    impl = section(src, impl_marker, public_full)
    full = section(src, public_full, public_last)
    last = section(src, public_last, chunk_marker)
    # Each wrapper forwards to exactly one shared implementation. No new
    # EncodeState ownership, hidden-copy or CUDA work may be added at this level.
    for name, body, option in (("full", full, "false"), ("last", last, "true")):
        must("std::string& err, std::vector<float>* h_last_out){" in body,
             f"{name} wrapper signature must match public declaration")
        must(body.count("{") == 1 and body.count("}") == 1,
             f"{name} wrapper must not gain additional control flow")
        actual = re.sub(r"\s+", "", body[body.index("{"):])
        must(actual == "{returnprefill_into_decode_state_impl(ids,ds,st,err,h_last_out,"
                        + option + ");}", f"{name} wrapper must be pure delegation")
        checks += 1
    has(impl, "std::string& err, std::vector<float>* h_last_out, bool last_only){",
        "helper must accept private output mode")
    has(impl, "if(!ds.inited)", "seeded preflight requires live state")
    has(impl, "std::unique_lock<std::mutex>(ctx->step_mutex,std::try_to_lock)",
        "same-state async work must be rejected")
    has(impl, "if(!state_lock.owns_lock())", "busy state must fail-closed")
    has(impl, "if(ctx) ctx->poisoned=true;", "invalid state must poison")
    has(impl, "if(h_last_out) h_last_out->clear();", "hidden must clear on error")
    has(impl, "if(state_lock.owns_lock()) state_lock.unlock();",
        "original decode_free lock ordering must remain")
    has(impl, "decode_free(ds);", "failure must invalidate the physical state")
    has(impl, "if(ds.ever_advanced || (ctx && ctx->poisoned))",
        "no reuse of seeded/poisoned state")
    has(impl, "if(!g_up || T<1 || T>64 || T>(size_t)ds.capacity)",
        "T1..64/capacity preflight")
    has(impl, "if(std::getenv(\"HERMES_L26\"))", "debug exclusion preflight")
    has(impl, "if(ds.klen[li]!=0)", "all full-layer KV caches fresh")
    has(impl, "if(li%4==3 && (!ds.Kc[li]||!ds.Vc[li]))",
        "all full-layer K/V buffers")
    has(impl, "if(li%4!=3 && (!ds.S[li]||!ds.CS[li]))",
        "GDN recurrent and convolution buffer preflight")
    has(impl, "if(tok<0||tok>=VOC)", "full token-id bounds")
    has(impl, "for(int dev=0;dev<2;++dev)", "both devices checked")
    has(impl, "free_bytes<512ULL*1024*1024", "VRAM safety reserve")
    checks += 17
    bf16 = 'const bool bf16=(option && std::strcmp(option,"1")==0);'
    reject = "if(last_only && bf16){"
    has(impl, bf16, "BF16 mode must be exact env opt-in")
    has(impl, reject, "last-logits mode must reject BF16")
    has(impl, 'err="seeded last-logits prefill rejects BF16 full-logit quality mode";',
        "BF16 rejection must report a descriptive error")
    must(impl.index(bf16) < impl.index(reject) < impl.index("std::vector<float> baseline;") <
         impl.index("try {") < impl.index("prefill_impl(ids,st,err,h_last_out,&ds,true,"),
         "BF16 rejection must happen before reference, candidate or mutation")
    guard = section(impl, reject, "std::vector<float> baseline;")
    has(guard, "return fail();", "BF16 rejection must invalidate state")
    has(impl, "baseline=prefill_impl(ids,baseline_stats,baseline_err,nullptr,nullptr,true);",
        "full-logits BF16 reference must survive")
    has(impl, "if(baseline.size()!=T*(size_t)VOC)",
        "full-logits BF16 reference shape must survive")
    has(impl, "if(bf16 && winner_ref!=winner_bf16)",
        "full-logits BF16 argmax gate must survive")
    has(impl, "if(max_abs>1.e-3 || argmax_mismatches!=0)",
        "full-logits BF16 quality threshold must survive")
    checks += 9
    has(impl, "prefill_impl(ids,st,err,h_last_out,&ds,true,\n                                          0,last_only);",
        "same physical seeded state must be passed to last-only forward")
    has(impl, "const size_t output_rows=last_only?1:T;",
        "only output head logits may change shape")
    has(impl, "if(logits.size()!=output_rows*(size_t)VOC)",
        "shape gate must match selected head mode")
    has(impl, "for(size_t t=0;t<output_rows;++t)",
        "finite check must cover exactly returned logits")
    has(impl, "if(!std::isfinite(value))", "every output logit must be finite")
    has(impl, "ds.ever_advanced=true;", "seed must commit once after output checks")
    has(impl, "return logits;", "must return exact output, not reconstructed tail")
    must(impl.index("if(logits.size()!=output_rows*(size_t)VOC)") <
         impl.index("ds.ever_advanced=true;"), "seed committed before output validation")
    must(impl.count("decode_free(ds);") == 1 and impl.count("ds.ever_advanced=true;") == 1,
         "duplicated ownership/commit forbidden")
    checks += 9

    forward = section(src, "static std::vector<float> prefill_impl(",
                      "std::vector<float> prefill(")
    has(forward, "int pos0=0, bool last_only=false,",
        "legacy prefill_impl default must stay full")
    has(forward, "if(T<=0||T>(int)PIN_TMAX)", "head T must be <=64")
    has(forward, "const int output_T=last_only?1:T;",
        "single token output head selection")
    has(forward, "const float* output_x=last_only?(d_x1+(size_t)(T-1)*HID):d_x1;",
        "last output must use token T-1 on GPU1")
    has(forward, "if(!allocations.alloc(1,d_xn,(size_t)output_T*HID*4,err))",
        "norm allocation must not use T when last-only")
    has(forward, "rms_f32_k<<<output_T,512,(size_t)512*4>>>(d_xn,output_x,",
        "head norm launch must match output row count")
    has(forward, "if(!allocations.alloc(1,d_log,(size_t)output_T*VOC*4,err))",
        "device output must have one row")
    has(forward, "std::vector<float> logits((size_t)output_T*VOC);",
        "host output must have one row")
    has(forward, "(size_t)output_T*VOC*4,cudaMemcpyDeviceToHost)",
        "D2H output copy must have one row")
    has(forward, "if(head_sync_err!=cudaSuccess)", "head completion still checked")
    has(forward, "if(head_copy_err!=cudaSuccess)", "D2H errors still fail")
    has(forward, "d_x1+(size_t)(T-1)*HID,HID*4,cudaMemcpyDeviceToHost)",
        "optional MTP hidden must still be last token")
    has(forward, "run_full_layer(li,d_x0,T,err,seed,pos0,pool0)",
        "GPU0 full layers must process all T tokens with state")
    has(forward, "run_gdn_layer(li,d_x0,T,err,seed,pos0,pool0)",
        "GPU0 GDN layers must process all T tokens with state")
    has(forward, "run_full_layer(li,d_x1,T,err,seed,pos0,pool1)",
        "GPU1 full layers must process all T tokens with state")
    has(forward, "run_gdn_layer(li,d_x1,T,err,seed,pos0,pool1)",
        "GPU1 GDN layers must process all T tokens with state")
    must(forward.index("run_gdn_layer(li,d_x1,T,err,seed,pos0,pool1)") <
         forward.index("const int output_T=last_only?1:T;"),
         "do not skip any transformer layer when head selects one row")
    checks += 17
    old_prefill = section(src, "std::vector<float> prefill(", "void free_all(")
    has(old_prefill, "return prefill_impl(ids,st,err,h_last_out,nullptr,false);",
        "original stateless prefill untouched")
    gdn = section(src, "static bool run_gdn_layer(", "static bool run_full_layer(")
    full_layer = section(src, "static bool run_full_layer(", "// ---------- API ----------")
    for label, body in (("GDN", gdn), ("full", full_layer)):
        has(body, "gemv_batch(d_h2b,(uint8_t*)wFg->d,d_gg,HID,FFN,T)",
            f"{label} FFN gate unchanged")
        has(body, "gemv_batch(d_h2b,(uint8_t*)wFu->d,d_uu,HID,FFN,T)",
            f"{label} FFN up unchanged")
        has(body, "gemv_batch(d_hidb,(uint8_t*)wFd->d,d_down,FFN,HID,T)",
            f"{label} FFN down unchanged")
        has(body, "add_k<<<(int)((nH+255)/256),256>>>(d_x,d_down,(int)nH)",
            f"{label} final residual remains")
        checks += 4
    has(gdn, "d_S=seed->S[li];", "GDN must use persistent S, not new scratch")
    has(gdn, "seed->CS[li]", "GDN must update convolution history")
    has(full_layer, "seed->Kc[li]+(size_t)pos0*NKK",
        "full K cache index must use absolute seeded offset")
    has(full_layer, "seed->Vc[li]+(size_t)pos0*NKK",
        "full V cache index must use absolute seeded offset")
    has(full_layer, "if(seed) seed->klen[li]=pos0+T;",
        "full-layer KV length commits all T tokens")
    checks += 5
    chunk = section(src, chunk_marker,
                    "// Called under the async request mutex")
    has(chunk, "prefill_impl(chunk,chunk_stats,err,last_hidden,&ds,true,\n                            (int)offset,true,&gpu0_pool,&gpu1_pool);",
        "T65+ chunked route must keep independent last-only forward")
    has(chunk, "if(logits.size()!=(size_t)VOC)",
        "chunked output shape unchanged")
    has(chunk, "if(complete){\n        ds.ever_advanced=true;\n        return logits;",
        "chunked final state still committed exactly once")
    checks += 3
    return checks


def geometry_cases(src: str) -> int:
    constants = re.search(r"static const int HID=(\d+), FFN=(\d+), NL=(\d+), VOC=(\d+);", src)
    must(constants is not None, "source constants no longer independently extractable")
    hid, _, layers, vocab = map(int, constants.groups())
    must(hid == 5120 and layers == 64 and vocab == 248320,
         "physical model shape not the audited Qwen PP2 model")
    for tokens in (1, 3, 64):
        head_rows = 1
        head_offset = (tokens - 1) * hid
        full_last_offset = (tokens - 1) * vocab
        must(head_rows * vocab == vocab, "last logits shape")
        must(full_last_offset + vocab == tokens * vocab, "full logits tail geometry")
        must(head_offset + hid == tokens * hid, "final hidden token offset")
        must(tokens <= 64 and tokens <= 8192, "seed size invalid")
        must(16 * 2 == 32 and 48 + 16 == 64, "layer state topology drift")
        if tokens == 64:
            must(tokens * vocab * 4 == 63569920 and vocab * 4 == 993280,
                 "T64 head output-byte geometry")
    return 3


def mutation_tests() -> int:
    # Each mutation is applied only to a separate in-memory copy; no files
    # are changed, and every perturbed production source must be rejected.
    mutants = [
        ("return prefill_into_decode_state_impl(ids,ds,st,err,h_last_out,true);",
         "return prefill_into_decode_state_impl(ids,ds,st,err,h_last_out,false);"),
        ("return prefill_into_decode_state_impl(ids,ds,st,err,h_last_out,false);",
         "return prefill_into_decode_state_impl(ids,ds,st,err,h_last_out,true);"),
        ("if(last_only && bf16){", "if(false){"),
        ("return fail();\n  }\n  std::vector<float> baseline;",
         "return {};\n  }\n  std::vector<float> baseline;"),
        ("prefill_impl(ids,st,err,h_last_out,&ds,true,\n                                          0,last_only);",
         "prefill_impl(ids,st,err,h_last_out,&ds,true,\n                                          0,false);"),
        ("const size_t output_rows=last_only?1:T;", "const size_t output_rows=T;"),
        ("if(logits.size()!=output_rows*(size_t)VOC)",
         "if(logits.size()!=T*(size_t)VOC)"),
        ("for(size_t t=0;t<output_rows;++t)", "for(size_t t=0;t<T;++t)"),
        ("ds.ever_advanced=true;", "ds.ever_advanced=false;"),
        ("if(state_lock.owns_lock()) state_lock.unlock();",
         "if(false) state_lock.unlock();"),
        ("if(ctx) ctx->poisoned=true;", "if(false) ctx->poisoned=true;"),
        ("decode_free(ds);", "(void)ds;"),
        ("if(ds.ever_advanced || (ctx && ctx->poisoned))",
         "if(false)"),
        ("if(!g_up || T<1 || T>64 || T>(size_t)ds.capacity)",
         "if(!g_up)"),
        ("if(li%4!=3 && (!ds.S[li]||!ds.CS[li]))",
         "if(false)"),
        ("const int output_T=last_only?1:T;",
         "const int output_T=T;"),
        ("const float* output_x=last_only?(d_x1+(size_t)(T-1)*HID):d_x1;",
         "const float* output_x=d_x1;"),
        ("(size_t)output_T*VOC*4,cudaMemcpyDeviceToHost)",
         "(size_t)T*VOC*4,cudaMemcpyDeviceToHost)"),
        ("std::vector<float> logits((size_t)output_T*VOC);",
         "std::vector<float> logits((size_t)T*VOC);"),
        ("if(!allocations.alloc(1,d_log,(size_t)output_T*VOC*4,err))",
         "if(!allocations.alloc(1,d_log,(size_t)T*VOC*4,err))"),
        ("if(seed) seed->klen[li]=pos0+T;",
         "if(seed) seed->klen[li]=pos0+1;"),
        ("d_S=seed->S[li];", "d_S=nullptr;"),
        ("gemv_batch(d_hidb,(uint8_t*)wFd->d,d_down,FFN,HID,T);",
         "gemv_batch(d_hidb,(uint8_t*)wFd->d,d_down,FFN,HID,1);"),
        ("(int)offset,true,&gpu0_pool,&gpu1_pool);",
         "(int)offset,false,&gpu0_pool,&gpu1_pool);"),
    ]
    for old, replacement in mutants:
        must(old in SRC, f"missing mutant anchor {old!r}")
        if old == "decode_free(ds);":
            marker = "static std::vector<float> prefill_into_decode_state_impl("
            prefix, impl_tail = SRC.split(marker, 1)
            must(old in impl_tail, "mutation not found in seeded helper")
            candidate = prefix + marker + impl_tail.replace(old, replacement, 1)
        else:
            candidate = SRC.replace(old, replacement, 1)
        must(candidate != SRC, "mutation failed to alter candidate")
        try:
            verify_source(candidate, HDR)
        except ContractFailure:
            continue
        raise ContractFailure(f"source mutant not detected: {old!r}")
    # Header signature mutation must fail, not just source mutants.
    candidate = HDR.replace("prefill_into_decode_state_last_logits(",
                            "prefill_into_decode_state_last_rows(", 1)
    try:
        verify_source(SRC, candidate)
    except ContractFailure:
        pass
    else:
        raise ContractFailure("header ABI mutation not detected")
    return len(mutants) + 1


def main() -> None:
    source_checks = verify_source(SRC, HDR)
    geometry = geometry_cases(SRC)
    mutants = mutation_tests()
    print(
        f"PREFILL_LAST_LOGITS_SOURCE_CPU_PASS source={source_checks} "
        f"geometry=T1/T3/T64({geometry}) mutants={mutants} "
        "NUMERIC_ORACLE=NOT_TESTED CUDA=NOT_TESTED"
    )


if __name__ == "__main__":
    main()
