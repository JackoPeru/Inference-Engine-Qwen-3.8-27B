# Sampling target-only PP2 — 2026-11-14

Il candidato integra il sampling condiviso in CLI e HTTP. Il valore predefinito resta greedy. `temperature > 0` applica softmax stabile, `top_k` e poi `top_p`. Il seed è per richiesta. I logit intermedi del prompt vengono validati senza consumare estrazioni casuali. In questo modo, con gli stessi logit, il primo token generato usa la stessa estrazione in stepwise e in prefill in blocco.

## Verifica riproducibile

Su una copia isolata del candidato, con CUDA 12.8.93 e GPU fuori dal test:

```bash
cmake -S . -B build -DHERMES_REQUIRE_SERVER=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cmake --build build --target hermes_generate hermes_server test_sampling \
  test_generate_sampling_host host_test_sampling_scheduler -j3
ctest --test-dir build -R 'sampling' --output-on-failure
HERMES_CPU_SCRATCH="$(mktemp -d /tmp/h27-http-sampling.XXXXXX)" \
  bash serving/tests/prod_sched_cpu_gate.sh
```

Il primo test HTTP con prompt di due token falliva nello scheduler continuo stepwise (`hello` invece di ` world`). Dopo la correzione verifica JSON e SSE con lo stesso seed, sia stepwise sia con prefill in blocco. Lo scheduler CPU copre anche l'emissione parallela e ready-completion. Nel candidato integrato, 39/39 CTest host passati. La suite HTTP CPU passa con 20/20 per ciascuna modalità legacy e continua e uno skip previsto nella prova storica del tokenizer. Entrambi i target CUDA sono stati compilati e linkati. Log in `/tmp/h27-codex-audit.6lmRjt` su Hermes.

Queste prove usano logit sintetici nei test di generazione. Restano aperti il confronto del candidato col GGUF reale su entrambe le GPU, il gate numerico a vocabolario completo, le misure di throughput e il sampling speculativo MTP.
