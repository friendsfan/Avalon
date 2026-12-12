# RDNA 4 (`gfx1200`) Kernel-Tuning-Protokoll — Avalon (`Qwen4-35B-A3B`)

## 1. Umgebung & Phase 0 (Bestandsaufnahme)

- **Host:** `cachyos-desktop` (`192.168.178.5`), CPU AMD Ryzen 7 5800X3D (8C/16T), 64 GB RAM
- **GPU:** AMD Radeon RX 9060 XT (`gfx1200`, 32 Compute Units, 16.304 MB GDDR6, 128-bit Bus, Mem-Clock Level 5: 1258 MHz, Visible VRAM: 256 MB / ReBAR aus)
- **Repository:** `/home/dirk/Avalon` (`https://github.com/freriadoc/Avalon`), Basis-Commit `26bffae`, Arbeits-Branch `rdna4-kernel-tuning`
- **Build-Konfiguration (`/home/dirk/Avalon/build`):**
  - Generator: `Unix Makefiles`, `CMAKE_BUILD_TYPE=Release`
  - Compiler: `/opt/rocm/bin/amdclang++` / `/opt/rocm/lib/llvm/bin/clang++` (`AMD clang 24.0.0git`)
  - Flags: `GGML_HIP=ON`, `AMDGPU_TARGETS=gfx1200`, `GGML_HIP_GRAPHS=ON`, `GGML_CUDA_FA=ON`, `GGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;q8_0-q4_0`, `LLAMA_BUILD_TESTS=ON`, `LLAMA_BUILD_TOOLS=ON`
- **ROCm & Tools:** ROCm `10.2.0` (`HIP 7.16.0`), `rocprofv3` `1.4.2` (`rocprofiler-sdk 10.2-2.1`), `test-backend-ops` und `llama-bench` inkrementell in `/home/dirk/Avalon/build/bin/` gebaut
- **Zielmodell (`/home/dirk/Avalon-models/Qwen4-35B-A3B-Avalon-GGUF/`):**
  - Hauptmodell: `Qwen4-35B-A3B-Avalon-IQ4K-00001-of-00003.gguf` (`qwen4exp`, 40 Layer = 30 GDN + 10 Full-Attention mit QSA-Indexer, Hyper-Connections, 256 Experten / 8 aktiv in `IQ4_K` [45], `IQ5_K` [46], `IQ6_K` [47], dichte Gewichte `Q8_0` [8] & `BF16` [30])
  - MTP-Draft: `MTP/mtp-Qwen4-35B-A3B-shared-Q8_0.gguf`

---

## 2. Phase 1: Baseline-Messwerte

### 2.1 `avalon-server-qwen4` (MTP `--spec-type draft-mtp --spec-draft-n-max 2`)
Startflags: `-c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1 -ubd 1024 --spec-draft-vocab /home/dirk/Avalon/data/draft-vocab/latin.bin -ctkd q8_0 -ctvd q8_0 --mmproj ... --no-mmproj-offload` mit `GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=256`.

- **VRAM geladen:** `16.027 / 16.304 MB` (`FREE_VRAM: 277 MB`), Expert-Pool `5896/5896` Experten (`11424 MiB`), KV-Cache `2834 MiB`, Hit-Rate `90.1 % – 95.4 %`.
- **Long Prompt (4096 Token Input, 256 Token Output, `temperature=0.0`, `seed=42`, `cache_prompt=false`, 3 Läufe nach Warmup):**
  - Run 1: Prefill `1423.90 t/s` (`2876.60 ms`) | Decode `95.69 t/s` (`2664.84 ms`, Draft `160/181` = `88.40 %`) | SHA256 `71fde7dc...`
  - Run 2: Prefill `1504.75 t/s` (`2722.05 ms`) | Decode `94.64 t/s` (`2694.46 ms`, Draft `157/186` = `84.41 %`) | SHA256 `4de22adc...`
  - Run 3: Prefill `1503.06 t/s` (`2725.11 ms`) | Decode `89.03 t/s` (`2864.12 ms`, Draft `150/194` = `77.32 %`) | SHA256 `0168ae36...`
  - **Mediane:** **1503.06 t/s Prefill**, **94.64 t/s Decode**
- **Short Prompt (128 Token Input, 256 Token Output, 3 Läufe):**
  - Run 1: Prefill `407.75 t/s` | Decode `86.23 t/s` (`2957.05 ms`, Draft `143/197` = `72.59 %`)
  - Run 2: Prefill `418.24 t/s` | Decode `90.25 t/s` (`2825.48 ms`, Draft `147/193` = `76.17 %`)
  - Run 3: Prefill `417.82 t/s` | Decode `87.43 t/s` (`2916.68 ms`, Draft `143/199` = `71.86 %`)
  - **Median:** **87.43 t/s Decode**

*(Hinweis: Zwischen den Greedy-Läufen weichen die Token-Hashes leicht ab, u. a. durch laufend sich ändernde MoE-Cache-Belegung/CPU-vs-GPU-Reduktionsreihenfolge bzw. `unsafeAtomicAdd`. Für die Korrektheitsprüfung in Phase 2 wird daher `test-backend-ops` als strenger Referenztest genutzt.)*

### 2.2 Isolierte `llama-bench` Baseline (ohne MTP)
Befehl: `GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=256 /home/dirk/Avalon/build/bin/llama-bench -m ... -fitt 1024 -fitc 16384 -fa 1 -ctk q8_0 -ctv q4_0 -b 4096 -ub 4096 -r 3`

| Test | Ergebnis (`t/s`) | Bemerkung |
|---|---:|---|
| `pp2048` | `1440.52 ± 10.76` | Prefill 2048 Token |
| `pp4096` | `1560.23 ± 2.49` | Prefill 4096 Token |
| `tg128` | `42.97 ± 7.27` | Decode ohne vorigen 4k-Prefill (kalter Cache, hohe Varianz zwischen Rep 1–3) |
| `tg128 @ d4096` | `53.17 ± 2.23` | Decode nach 4096-Token-Prefill (warmer Cache) |

---

## 3. Phase 1: `rocprofv3`-Profiling (gemessener Pass nach Warmup)

### 3.1 Prefill (`pp4096`, `llama-bench` unter `rocprofv3`: `1599.27 t/s`)
- **Kernel-Dispatches:** `2.731`, **Summe Kernel-Dauer:** `2545.91 ms` auf `2583.50 ms` Span (**98,5 % GPU-Auslastung**)
- **H2D-Memcpy (überlappt auf Copy-Stream):** `9.922` Calls, `765.29 ms` Summe; D2H `39` Calls, `0.31 ms`
- **Register-Spilling (`Scratch_Size > 0`):** nur `flash_attn_ext_f16<256,...>` (`24 B`, `1,84 %`)

| Rang | Kernel | Anteil | Zeit (ms) | Aufrufe | Avg (us) | VGPR | LDS (B) | Scratch (B) | WG |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `mul_mat_q<IQ5_K(46), 128, false, 30, true>` (`summed=true`) | **32,84 %** | 836,08 | 60 | 13934,7 | 240 | 0 | 0 | `32x8x1` |
| 2 | `Cijk_Alik_Bljk_..._FMA_...` (hipBLAS Tensile BF16) | **13,05 %** | 332,28 | 197 | 1686,7 | 72 | 1536 | 0 | `256x1x1` |
| 3 | `mul_mat_q<IQ6_K(47), 128, false, 30, true>` (`summed=true`) | **9,90 %** | 252,12 | 18 | 14006,5 | 256 | 0 | 0 | `32x8x1` |
| 4 | `mul_mat_q<Q8_0(8), 128, false, 30, false>` | **9,78 %** | 248,90 | 330 | 754,2 | 216 | 0 | 0 | `32x8x1` |
| 5 | `mul_mat_q<IQ4_K(45), 128, false, 30, false>` | **6,40 %** | 162,82 | 60 | 2713,6 | 200 | 0 | 0 | `32x8x1` |
| 6 | `gated_delta_net_cuda<128, false, false, 4, false>` | 4,94 % | 125,82 | 30 | 4193,9 | 88 | 0 | 0 | `32x4x1` |
| 7 | `dsv4_hc_pre_f32<true>` | 3,53 % | 89,78 | 79 | 1136,4 | 32 | 0 | 0 | `256x1x1` |
| 8/9 | `rms_norm_mul_inject_f32<512, 4, true, false/true>` | 5,18 % | 131,71 | 77 | ~1710 | 64 | 0 | 0 | `512x1x1` |
| 10 | `mul_mat_q<IQ5_K(46), 128, false, 30, false>` | 2,12 % | 54,06 | 18 | 3003,6 | 240 | 0 | 0 | `32x8x1` |
| 11 | `flash_attn_ext_f16<256, 256, 16, 4, ...>` | 1,84 % | 46,82 | 10 | 4682,2 | 240 | 0 | 24 | `32x8x1` |

*ISA-Befund (`llvm-objdump` auf `gfx1200`):* `mul_mat_q<IQ5_K, 128, ..., true>` enthält `64x global_atomic_add_f32 ... scope:SCOPE_DEV` + `64x global_store_b32` (gegenüber `0` Atomics bei `summed=false`); `mul_mat_q<IQ5_K, true>` läuft durchschnittlich `13,93 ms` (vs. `3,00 ms` bei `summed=false`!).

### 3.2 Decode (`tg128`, `llama-bench` unter `rocprofv3`: `45.66 t/s`, 128 Tokens)
- **Kernel-Dispatches:** `107.418`, **Summe Kernel-Dauer:** `2301.32 ms` auf `2764.07 ms` Span (**83,3 % GPU-Auslastung**)
- **H2D-Memcpy:** `2.019` Calls, `168.01 ms` Summe
- **Register-Spilling (`Scratch_Size > 0`):** nur `flash_attn_tile<256,...>` (`24 B`, `0,34 %`)

| Rang | Kernel | Anteil | Zeit (ms) | Aufrufe | Avg (us) | VGPR | LDS (B) | Scratch (B) | WG |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `mul_mat_vec_q<Q8_0(8), 1, false, ...>` (+ #10 `1, true, ...`: 2,29 %) | **37,33 %** (39,62 %) | 859,16 (911,83) | 15744 (+5120) | 54,6 | 16 | 1024 | 0 | `32x8x1` |
| 2 | `k_moe_hosted_merge` | **10,14 %** | 233,24 | 5120 | 45,6 | 24 | 512 | 0 | `256x1x1` |
| 3 | `qwen4_hc_up_pre_q8_0<1, 8, Q8_0(8)>` (+ #6 `BF16`: 5,55 %) | **6,39 %** (11,94 %) | 147,15 (274,84) | 5120 (+5120) | 28,7 | 88 | 0* | 0 | `1024x1x1` |
| 4 | `qwen4_hc_k1_k2<1, BF16(30)>` (+ #8 `Q8_0`: 4,00 %) | **5,96 %** (9,96 %) | 137,23 (229,35) | 5120 (+4864) | 26,8 | 72 | 512 | 0 | `1024x1x1` |
| 5 | `mul_mat_vec_q_moe<IQ4_K(45), 2, true, ...>` (alle `q_moe`: 13,13 %) | **5,67 %** (13,13 %) | 130,58 (302,11) | 3840 (+6400) | 34,0 | 72 | 0 | 0 | `32x1x1` |

*\* `qwen4_hc_up_pre_q8_0` nutzt dynamisches Shared Memory.*

---

## 4. Phase 1: Bottleneck-Einschätzung & Priorisierte RDNA-4-Hypothesen

### Bottleneck-Diagnose
1. **Prefill (98,5 % GPU-busy, nicht PCIe-limitiert):**
   - **Primär-Bottleneck (42,74 % / 1.088 ms):** Unkoaleszierte `SCOPE_DEV`-FP32-Atomics (`global_atomic_add_f32`) in `ggml_cuda_mmq_write_back_mma` (`summed=true`) für MoE-Down (`IQ5_K`/`IQ6_K`). Im `DATA_LAYOUT_J_MAJOR`-WMMA-Output liegen aufeinanderfolgende Lanes auf verschiedenen Token-Spalten `j`, dazu führt `row < 0` (`MMQ_SUM_STORE`) zu Warp-Divergenz zwischen Atomic-Add und Store.
   - **Sekundär-Bottleneck (22,83 % + 4,94 %):** Avalon schaltet RDNA3-only-WMMA-Pfade (`dense-f16.cu`, `gdn-wmma.cu`, `moe-f16.cu`, `hc-mix.cu`, `qattn-i8.cu`) auf `gfx1200` ab. Für `BF16` fällt RDNA 4 auf langsamen skalaren hipBLAS-Tensile-FMA (`MT64x32x8_..._FMA`, 13,05 %) zurück; dichte `Q8_0`-Projektionen laufen über DP4A/IU8-MMQ (9,78 %).
2. **Decode (83,3 % GPU-busy):**
   - **VRAM-Bandbreite + Launch-Geometrie (`39,62 %` in `Q8_0`-MMVQ):** In `mmvq.cu` ist `MMVQ_PARAMETERS_RDNA4` auf `nwarps=8` (1 Row/Block) für `ncols_dst=1` und `nwarps=1` für `ncols_dst=2..4` (MTP-Verifikation) gesetzt, während die RDNA3-`small_k`-Optimierung (`rows_per_block = nwarps` für kurze `K`-Matrizen) fehlt.
   - **Zusätzlich (nicht-MMVQ):** `k_moe_hosted_merge` (10,14 % GPU-Spin/Merge auf CPU-Experten + ~16,7 % Host/CPU-Gap im Span) sowie `qwen4_hc_*` (21,90 % bei `1024`-Thread-WGs auf `32` CUs).
   - **Register-Spilling:** Vernachlässigbar (< 2 % in Prefill, 0,34 % in Decode).

### Top-3 Optimierungshypothesen (isoliert über `#if defined(__gfx1200__) || defined(__gfx1201__)` / `GGML_CUDA_CC_IS_RDNA4`)
1. **Hypothese 1 (Prefill, ~42,74 % Zielanteil): Koaleszierter LDS-Transpositions-Writeback für `mmq_summed_store` in `ggml/src/ggml-cuda/mmq.cuh`**
   - Für `summed == true` die WMMA-Akkumulatoren pro Token-Spalte `j` über das ohnehin für die K-Schleife genutzte Shared Memory (`x_tile` / `y_tile`) transponieren, sodass alle 32 Lanes einer Wave koaleszierte, aufeinanderfolgende `i`-Elemente derselben Token-Zeile (`ids_dst[j]*stride + i..i+31`) schreiben bzw. atomar addieren (eliminiert Scatter + Divergenz zwischen `row < 0` Store und `unsafeAtomicAdd`).
2. **Hypothese 2 (Prefill, ~22,83 % Zielanteil): RDNA-4-FP16-WMMA-Pfad in `ggml/src/ggml-cuda/dense-f16.cu`**
   - Portierung von `dense-f16.cu` auf `gfx1200`/`gfx1201` mit `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`, `v8h` (`__attribute__((ext_vector_type(8))) _Float16`) Fragment-Loads und RDNA-4-`DATA_LAYOUT_J_MAJOR`-Mapping (`8*hi + e` für Ergebnis-Zeile `m`), aktiviert über `GGML_CUDA_CC_IS_RDNA4(cc)`. Ersetzt den skalaren Tensile-FMA-Fallback (13,05 %) sowie `mul_mat_q<Q8_0>` für große dichte Batches (9,78 %).
3. **Hypothese 3 (Decode + MTP, ~39,62 % Zielanteil): RDNA-4-`MMVQ`-Tuning (`small_k`, `nwarps` für `ncols_dst=1` und `ncols_dst=2..4`) in `ggml/src/ggml-cuda/mmvq.cu`**
   - Freischalten von `small_k` (`rows_per_block = nwarps`) auf `MMVQ_PARAMETERS_RDNA4` für kurze `K`-Matrizen (z. B. `ffn_down_shexp` `K=512`), Test von `nwarps=2/4` vs. `8` für `Q8_0` (`ncols_dst=1`) sowie Anhebung von `nwarps=1` auf `4` für `ncols_dst=2..4` (relevant für MTP `--spec-draft-n-max 2` mit bis zu 3 Token pro Verifikationsschritt).

*(Nachgelagerte Kandidaten für spätere Runden: `qwen4-hc.cu` kleinere Workgroups für >32-CU-Occupancy im Decode; `gdn-wmma.cu` Portierung für 4,94 % GDN-Prefill.)*

---

## 5. Versuchstabelle (Phase 2)

| Versuch | Hypothese | Geänderte Datei | Build | Korrektheitstest | Prefill (t/s) | Decode (t/s) | Fazit |
|---|---|---|---|---|---:|---:|---|
| 0 (Baseline) | — (Commit `26bffae`) | — | OK | Baseline | `1503.06` (Server MTP) / `1560.23` (`llama-bench pp4096`) | `94.64` (Server MTP long) / `87.43` (short) / `53.17` (`tg128@d4096`) | Baseline |
| 1 (H1) | Koaleszierter LDS-Transpositions-Writeback für `mmq_summed_store` (`#if defined(__gfx1200__) \|\| defined(__gfx1201__)`) | `ggml/src/ggml-cuda/mmq.cuh` | OK | `MUL_MAT_ID` 1014/1014 OK, `MUL_MAT(iq4/5/6_k)` 39/39 OK, Server-Text kohärent | `1758.15` (Server MTP, **+17,0 %**) / `1780.54` (`pp2048`, **+23,6 %**) / `1777.52` (`pp4096`, **+13,9 %**) | `93.53` (MTP long) / `83.99` (short) / `53.29` (`tg128@d4096`) | **Keep** (`IQ5_K`/`IQ6_K` `summed=true` Kernelzeit -30 %) |
| 2a (H2a) | RDNA-4 FP16-WMMA `dense-f16.cu` für `Q8_0` + `BF16` (`#elif defined(__gfx1200__) \|\| defined(__gfx1201__)`) | `ggml/src/ggml-cuda/dense-f16.cu` | OK | `MUL_MAT(q8_0\|bf16)` 338/338 OK (default + `MIN_TOKENS=16`/`MIN_ROWS=64`), Server-Text kohärent | `1922.62` (Server MTP) / `1938.56` (`pp4096`) / `1625.25` (`pp2048`, **-8,7 %**) | `92.55` (MTP long) / `92.45` (short) / `52.51` (`tg128@d4096`) | **Refined -> H2b** (`Q8_0` auf FP16-WMMA langsamer als natives RDNA-4-INT8-WMMA `MMQ<Q8_0>`) |
| 2b (H2b) | RDNA-4 FP16-WMMA `dense-f16.cu` **BF16-only** (`!GGML_CUDA_CC_IS_RDNA4(cc)` für `Q8_0`) | `ggml/src/ggml-cuda/dense-f16.cu` | OK | `MUL_MAT(q8_0\|bf16)` 338/338 OK (default + `MIN_TOKENS=16`), Server-Text kohärent | `1849.85` Med. / `1978.47` Peak (Server MTP) / `1987.67–2076.85` (`pp4096`) / `1974.63` (`pp2048` full-boost; `rocprofv3` `k_dense_f16` 34,4 ms/Pass) | `92.59` (MTP long) / `89.32` (short) / `51.85` (`tg128@d4096`) | **Keep** (`pp4096` Gesamt-Kernelzeit **-11,0 %** vs. H1 / **-22,9 %** vs. Baseline; `BF16` 4,3x schneller, `scr=0`) |
| 3a (H3a) | `MMVQ_PARAMETERS_RDNA4`: `small_k` (`rows_per_block = nwarps` für kurze `K`) | `ggml/src/ggml-cuda/mmvq.cu` | OK | `MUL_MAT(q8_0)` 120/120 OK, Server-Text kohärent | `1974.84` (Server MTP) / `1979.38` (`pp4096`) | `93.72` (MTP long) / `91.62` (short, **+2,6 %** vs. H2b) / `50.12` (`tg128@d0`) / `52.61` (`tg128@d4096`) | **Keep** (`small_k`-Kernel `58,56 -> 34,78 ms` [**-40,6 %**], `Q8_0`-MMVQ gesamt `919,15 -> 893,09 ms` [**-2,84 %**]) |
| 3b (H3b) | `MMVQ_PARAMETERS_RDNA4`: `nwarps = 4` für `Q8_0 && ncols_dst <= 4` (MTP-Verifikation) | `ggml/src/ggml-cuda/mmvq.cu` | OK | `MUL_MAT(q8_0)` 120/120 OK, Server-Text kohärent | `1978.74` (Server MTP) / `2082.97` (`pp4096`) | `98.91` (MTP long, **+5,5 %** vs. H3a; Peak `104.16`) / `105.00` (short, **+14,6 %** vs. H3a / **+20,1 %** vs. Baseline) / `53.58` (`tg128@d4096`) | **Keep** (massiver MTP-Decode-Gewinn) |
| 3c (H3c) | `MMVQ_PARAMETERS_RDNA4`: `nwarps = 2` (statt `8`) für `Q8_0 && ncols_dst == 1` | `ggml/src/ggml-cuda/mmvq.cu` | OK | `MUL_MAT(q8_0)` 120/120 OK, Server-Text kohärent | `1979.50` (Server MTP) | `99.35` (MTP long) / `98.84` (short, **-5,9 %** vs. H3b) / `46.50` (`tg128@d0`) / `43.18` (`tg128@d4096`) | **Revert** (`Q8_0`-MMVQ im Trace `893,09 -> 1076,53 ms` [**+20,5 % langsamer**]; auf `f986fa0` zurückgesetzt) |

---

## 6. Endergebnis: Baseline (`26bffae`) vs. Final (`rdna4-kernel-tuning`)

### Behaltene Commits auf `rdna4-kernel-tuning`
1. `550a749` — `ggml/src/ggml-cuda/mmq.cuh`: Koaleszierter warp-lokaler LDS-Transpositions-Writeback für `summed=true` in `ggml_cuda_mmq_write_back_mma` (streng gekapselt über `#if defined(__gfx1200__) || defined(__gfx1201__)` / `GGML_CUDA_CC_IS_RDNA4(cc)`).
2. `fab95ce` — `ggml/src/ggml-cuda/dense-f16.cu`: RDNA-4-FP16-WMMA-Pfad (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`) für dichte `BF16`-Projektionen (streng gekapselt über `__gfx1200__`/`__gfx1201__`; `Q8_0` verbleibt auf schnellerer nativer RDNA-4-INT8-WMMA).
3. `67962c7` — `ggml/src/ggml-cuda/mmvq.cu`: `small_k` (`rows_per_block = nwarps`) auf `MMVQ_PARAMETERS_RDNA4` für kurze `K`-Matrizen.
4. `f986fa0` — `ggml/src/ggml-cuda/mmvq.cu`: `nwarps = 4` (statt `1`) für `Q8_0 && ncols_dst <= 4` auf `MMVQ_PARAMETERS_RDNA4` (MTP-Verifikation).

*(Verworfen: H2a `Q8_0` in `dense-f16.cu` zugunsten von BF16-only H2b verfeinert; H3c `Q8_0` `nwarps=2` per `git checkout` verworfen.)*

### Vorher-Nachher-Vergleich (`Qwen4-35B-A3B-IQ4K` + MTP auf RX 9060 XT `gfx1200`)

| Metrik | Baseline (`26bffae`) | Final (`f986fa0`) | Veränderung |
|---|---:|---:|---:|
| **`avalon-server-qwen4` Long Prefill (4096 tok, Median)** | `1503.06 t/s` | **`1978.74 t/s`** | **+31,6 %** |
| **`avalon-server-qwen4` Long Decode (MTP, Median)** | `94.64 t/s` | **`98.91 t/s`** (Peak `104.16`) | **+4,5 %** |
| **`avalon-server-qwen4` Short Decode (MTP, Median)** | `87.43 t/s` | **`105.00 t/s`** | **+20,1 %** |
| **`llama-bench` `pp4096`** | `1560.23 ± 2.49 t/s` | **`2082.97 ± 9.91 t/s`** | **+33,5 %** |
| **`llama-bench` `tg128 @ d4096` (warmer Cache)** | `53.17 ± 2.23 t/s` | **`53.58 ± 2.39 t/s`** | **+0,8 %** (keine Regression) |
| **`rocprofv3` `pp4096` Gesamt-Kernelzeit (H2b-Stand)** | `5083.63 ms` | `3917.45 ms` | **-22,9 %** |


---

## 7. Runde 2 (Basis: `27fd43d`, Branch `rdna4-kernel-tuning-r2`)

### Baseline-Messwerte Runde 2 (`27fd43d`)
- **`avalon-server-qwen4` (MTP, ~4058 Prompt-Tokens):** Long Prefill **`1877.88 t/s`** | Long Decode **`78.71 t/s`** | Short Decode **`91.23 t/s`**
- **`llama-bench`:** `pp2048` **`1956.79 ± 20.93 t/s`** | `pp4096` **`1990.62 ± 4.16 t/s`** | `tg128` **`53.71 ± 2.97 t/s`** | `tg128 @ d4096` **`45.94 ± 6.92 t/s`**
- **`rocprofv3` Decode (`tg128`, 2 Pässe = `2533.82 ms`):** `qwen4_hc_up_pre_q8_0<1,8,Q8_0>` `143.66 ms` (5,67 %) + `<1,8,BF16>` `128.88 ms` (5,09 %) + `qwen4_hc_k1_k2<1,BF16>` `138.76 ms` (5,48 %) + `<1,Q8_0>` `94.94 ms` (3,75 %) = **`506.24 ms` (19,98 %)**; `qwen4_hc_k1_k2` startet mit `37` Workgroups à `1024` Threads auf `32` CUs (Tail-Wave), `qwen4_hc_up_pre_q8_0` mit `64` WGs à `1024` Threads (`vgpr=88`, 1 WG/CU).
- **`rocprofv3` Prefill (`pp4096`, 2 Pässe = `4273.84 ms`):** `dsv4_hc_pre_f32<true>` `276.14 ms` (6,46 %) + `rms_norm_mul_inject_f32` `259.68 ms` (6,08 %) + `gated_delta_net_cuda` `248.49 ms` (5,81 %).

| Versuch | Hypothese | Geänderte Datei | Build | Korrektheitstest | Prefill (t/s) | Decode (t/s) | Fazit |
|---|---|---|---|---|---:|---:|---|
| R2-Base | Baseline Runde 2 (`27fd43d`) | — | OK | Baseline | `1877.88` (Server) / `1990.62` (`pp4096`) | `78.71` (MTP long) / `91.23` (short) / `45.94` (`tg128@d4096`) | Baseline (`qwen4_hc` `506.24 ms`, `gdn` `248.49 ms`) |
| R2-H1a | `qwen4_hc_k1_k2` mit 512-Thread-WGs (`__launch_bounds__(512, 2)`, `#if defined(__gfx1200__) \|\| defined(__gfx1201__)`) | `ggml/src/ggml-cuda/qwen4-hc.cu` | OK | `DSV4_HC_.*\|QWEN4_HC_.*` 89/89 OK, Server-Text kohärent | `1877.72` (Server) | `84.46` (MTP long, **+7,3 %**) / `91.47` (short) / `45.94` (`tg128@d4096`) / `45.04` (`tg128` unter `rocprofv3`) | **Keep** (`k1_k2` `233,70 -> 219,68 ms` [**-6,0 %**]; `<Q8_0>` `94,94 -> 77,80 ms` [**-18,1 %**]) |
| R2-H1b | `qwen4_hc_up_pre_q8_0` mit 512-Thread-WGs (`__launch_bounds__(512, 2)`, 2 WGs/CU auf RDNA 4) | `ggml/src/ggml-cuda/qwen4-hc.cu` | OK | `DSV4_HC_.*\|QWEN4_HC_.*` 89/89 OK, Server-Text kohärent | `1666.10` (Server, Prefill unberührt) | `84.14` (MTP long) / `91.38` (short) / `52.32` (`tg128`) / `46.39` (`tg128@d4096`) / `45.56` (`tg128` unter `rocprofv3`) | **Keep** (`up_pre` `272,54 [Base] / 277,41 [H1a] -> 249,99 ms` [**-8,3 % / -9,9 %**]; `<Q8_0>` `148,40 -> 123,63 ms` [**-16,7 %**]; `llama-bench tg128` +1,1 %) |
| R2-H2 | RDNA-4-FP16-WMMA-Portierung für fused HC Up-Mix (`k_hc_upmix` / `k_hc_upmix2` + Lazy Streams, `__gfx1200__`/`__gfx1201__`) | `ggml/src/ggml-cuda/hc-mix.cu` | OK | `DSV4_HC_.*\|QWEN4_HC_.*` 89/89 OK (Default & `UPMIX_NT=256`), Server-Text kohärent | `2084.74` (`pp2048`, **+6,5 %**) / **`2230.36`** (`pp4096`, **+12,0 %**) / `2132.19` (`pp4096` unter `rocprofv3`) | `52.63` (`tg128`) / `46.65` (`tg128@d4096`) / `81.03` (MTP long, CPU-Expert-Page-In-Spike 358 ms) / `89.05` (short) | **Keep** (`pp4096` Gesamt-Kernelzeit `4273,84 -> 3756,70 ms` [**-12,1 %**]; `dsv4_hc_pre` `276 ms` eliminiert, `k_hc_upmix2` `79,75 ms`, `rms_norm_mul_inject` `-166,8 ms`) |
| R2-H3 | RDNA-4-FP16-WMMA-Portierung für Chunk-GDN (`gdn-wmma.cu`, C16 Standard; C64 getestet & langsamer; `gdn_f16` auf RDNA 4 deaktiviert) | `ggml/src/ggml-cuda/gdn-wmma.cu` | OK | `GATED_DELTA_NET` 112/112 OK (C16 & C64), Server-Text kohärent | **`2191.83`** (`pp2048`, +5,1 %) / **`2350.69`** (`pp4096`, **+18,1 % vs. R2-Base**) / `2087.50` Median (Peak `2244.57` Server) | **`87.95`** (MTP long, **+11,7 % vs. R2-Base**) / `88.17` (short, `93.32` Peak) / `52.18` (`tg128`) / `46.64` (`tg128@d4096`) | **Keep** (`C16`: `pp4096` Gesamt-Kernelzeit `3756,70 -> 3442,02 ms` [**-8,4 % / -19,5 % vs. R2-Base**], GDN `250,69 -> 64,09 ms` [**3,91x schneller**]; `C64` verworfen wg. `101,87 ms` / `64512 B` LDS) |

### Endergebnis Runde 2: `R2-Base` (`27fd43d`) vs. `R2-Final` (`rdna4-kernel-tuning-r2`)

#### Behaltene Commits auf `rdna4-kernel-tuning-r2`
1. `8da73072c` — `ggml/src/ggml-cuda/qwen4-hc.cu`: `qwen4_hc_k1_k2` mit `512`-Thread-Workgroups (`__launch_bounds__(512, 2)`, zweisegmentige `qwen4_hc_combine_norm_body` unter `#if defined(__gfx1200__) || defined(__gfx1201__)`, Host-Dispatch über `GGML_CUDA_CC_IS_RDNA4`).
2. `35e29bd63` — `ggml/src/ggml-cuda/qwen4-hc.cu`: `qwen4_hc_up_pre_q8_0` mit `512`-Thread-Workgroups (2 WGs/CU, `QK8_1`-Block über 2 Warp-Iterationen bei `512` Threads).
3. `ff2acf720` — `ggml/src/ggml-cuda/hc-mix.cu`: RDNA-4-FP16-WMMA-Portierung (`k_hc_upmix` & `k_hc_upmix2` inkl. Lazy-Streams über `HC_MIX_DEVICE_GFX12` und `GGML_CUDA_CC_IS_RDNA4`).
4. `6e0bf7302` — `ggml/src/ggml-cuda/gdn-wmma.cu`: RDNA-4-FP16-WMMA-Portierung (`gdn_wmma_prep/scan` & `gdn_c64_prep/scan` über `GDN_WMMA_DEVICE_GFX12` und `GGML_CUDA_CC_IS_RDNA4`; Standard-`C16` schneller als `C64`; `ggml_cuda_gdn_f16()` auf RDNA 4 deaktiviert, da `GGML_CUDA_GDN_F16=1` dort einen `MMQ`-Speicherfehler auslöste).

#### Vorher-Nachher-Vergleich Runde 2 & kumuliert ab Phase-1-Baseline (`26bffae`)

| Metrik | R1-Base (`26bffae`) | R2-Base (`27fd43d`) | R2-Final (`6e0bf7302`) | Delta vs. R2-Base | Delta vs. R1-Base |
|---|---:|---:|---:|---:|---:|
| **`llama-bench` `pp4096`** | `1560.23 ± 2.49 t/s` | `1990.62 ± 4.16 t/s` | **`2350.69 ± 4.47 t/s`** | **+18,1 %** | **+50,7 %** |
| **`llama-bench` `pp2048`** | `1440.52 ± 10.76 t/s` | `1956.79 ± 20.93 t/s` | **`2191.83 ± 13.93 t/s`** | **+12,0 %** | **+52,2 %** |
| **`rocprofv3` `pp4096` Gesamt-Kernelzeit** | `5083.63 ms` (Skala 2 Pässe) | `4273.84 ms` | **`3442.02 ms`** | **-19,5 %** | **-32,3 %** |
| **`avalon-server-qwen4` Long Prefill (Median)** | `1503.06 t/s` | `1877.88 t/s` | **`2087.50 t/s`** (Peak `2244.57`) | **+11,2 %** (Peak +19,5 %) | **+38,9 %** |
| **`avalon-server-qwen4` Long Decode (MTP, Median)** | — | `78.71 t/s` *(4058 tok)* | **`87.95 t/s`** *(4058 tok)* | **+11,7 %** | — |
| **`llama-bench` `tg128 @ d4096`** | `53.17 ± 2.23 t/s` | `45.94 ± 6.92 t/s` | **`46.64 ± 7.12 t/s`** | +1,5 % (keine Regression) | — |

*(Abschließende Verifikation nach letztem Code-Commit `6e0bf7302`: `test-backend-ops -b ROCm0 -o 'DSV4_HC_.*|QWEN4_HC_.*|GATED_DELTA_NET'` **206/206 OK**, `git diff main -- ggml/src/ggml-cuda/` ausschließlich auf `__gfx1200__`/`__gfx1201__` bzw. `GGML_CUDA_CC_IS_RDNA4` beschränkt.)*
