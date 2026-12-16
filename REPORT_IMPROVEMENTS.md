# Qwen4 Decode-Performance – Diagnosebericht

**Stand:** 16.12.2026  
**Engine:** `src_qwen4` / `bin/qwen4` (unverändert)  
**Modell:** `/home/quinn/colibri-models/qwen4-35b/UD-Q4_K_XL` (2 GGUF-Shards, zusammen 36,09 GB)  
**Hardware:** Intel Core Ultra 7 258V, 8 Kerne (CPU 0–3 = P-Cores, max. 4,7–4,8 GHz; CPU 4–7 = LPE-/Atom-Kerne, max. 3,7 GHz), 12 MB L3, 30 GB RAM, Governor `powersave`

---

## 1. Kurzfassung

Die Messungen zeigen zwei getrennte, klar quantifizierbare Probleme:

1. **Threading-/OpenMP-Overhead im warmen Decode-Pfad (ca. 25 % Tokendurchsatz).**  
   Mit der Standardkonfiguration sind im Mittel nur **4,55 von 8 Kernen** beschäftigt (57 %), es fallen **ca. 6.400 freiwillige Context-Switches pro Token** an. Die vielen kurzen OpenMP-Regionen (80 HC-Mixer, 40 MoE-Regionen, GDN-Rekurrenz, Attention usw.) führen dazu, dass Threads an Barriers schlafen, verzögert aufwachen und zwischen P- und LPE-Kernen wandern. Bei den 8 Routed Experts eines Layers starten im Trace typischerweise zunächst nur 6 Experten, die letzten beiden erst ca. 0,2 ms später („zweite Welle“).
   **Über OpenMP-Laufzeitvariablen** (`OMP_WAIT_POLICY=active`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`) sinkt die mittlere Tokenzeit von **66,6 ms auf 54,0 ms** (Median 65,9 → 52,3 ms), der Durchsatz steigt von ca. **15,0 auf 19,2 Tok/s (+27 %)**, die CPU-Auslastung auf **7,8 von 8 Kernen (97,7 %)** und die freiwilligen Context-Switches auf **39 pro Token**. Diese Konfiguration ist inzwischen als Engine-Default in `src_qwen4/90_cli/q4_main.c` umgesetzt; der gepaarte Vorher/Nachher-Benchmark in Abschnitt 3.4 misst **63,30 → 50,16 ms Median (+26,2 % Tokendurchsatz)**.

2. **Speicherbandbreite ist im optimal eingebundenen Zustand die Hauptgrenze.**  
   Pro Token werden ca. **2,57 GB Gewichte** gelesen (Details in Abschnitt 5). Das entspricht bei 66,6 ms ca. **39 GB/s**, mit aktiver Thread-Bindung ca. **48–49 GB/s**. Ein einfacher 8-Thread-Streaming-Lesetest auf derselben Maschine erreicht **48,9 GB/s**. Der bereinigte Decode-Pfad liegt damit praktisch am gemessenen Speicherbandbreiten-Limit. Weitere große Durchsatzgewinne im warmen Decode erfordern daher **weniger gelesene Bytes** (niedrigere Quantisierung der größten Posten, ggf. Architektur/Expertenreduktion) – nicht nur weitere Thread-Optimierung.

3. **Teuerste Einzelposten (warm, 64 Prompt-Tokens, 8 Threads):**

   | Posten | Default Mean | Anteil | Mit `active`+Bindung | Anteil | Gelesene Gewichte/Token |
   |---|---:|---:|---:|---:|---:|
   | **Routed Experts (8/256, 40 Layer)** | 18,18 ms | 27,3 % | 13,78 ms | 25,5 % | 0,668 GB |
   | **Hyper-Connections (80 Mixer)** | 12,32 ms | 18,5 % | 9,03 ms | 16,7 % | 0,360 GB |
   | **GDN-Projektionen + GDN-Ausgabe** | 12,70 ms | 19,0 % | 10,99 ms | 20,4 % | 0,633 GB |
   | **LM-Head** | 6,72 ms | 10,1 % | 5,95 ms | 11,0 % | 0,417 GB |
   | **Full-Attention-Projektionen + Ausgabe** | 5,06 ms | 7,6 % | 4,63 ms | 8,6 % | 0,290 GB |
   | **Shared Expert + Router** | 5,04 ms | 7,6 % | 3,92 ms | 7,3 % | 0,155 GB |
   | **Attention-Kern (10 SA-Layer)** | 0,71 ms | 1,1 % | 0,78 ms | 1,5 % | – (KV-Cache) |
   | **GDN Conv + Rekurrenz + Normen** | 4,15 ms | 6,2 % | 3,49 ms | 6,5 % | – |
   | **PLE (nur Layer 1)** | 0,71 ms | 1,1 % | 0,77 ms | 1,4 % | 0,042 GB + 16 Tabellenzeilen |

   Der **Attention-Kern wächst mit der Kontexttiefe**: 0,71 ms bei 64 Tokens, 3,42 ms bei 512, 12,97 ms bei 2048 Tokens; bei 2048 kommt der Indexer mit 0,94 ms hinzu. Bei 2048 Kontext steigt die mittlere Tokenzeit auf 73,0 ms (Median 72,3 ms), die SA-Layer kosten dann 2,68 ms/Layer gegenüber 1,32 ms bei GDN-Layern.

4. **Stalls/Rechenwerk:** Die `perf`-Zähler (User-Space, während der Decode-Phase) zeigen **IPC ≈ 3,08**, eine sehr niedrige Branch-Miss-Rate (0,18 %) und eine **LLC-Load-Miss-Rate von 70,5 %**. Das Muster ist eindeutig speicherlastig; Branch- oder Rechenwerk-Stalls dominieren nicht. Die CPU-Zeit ist mit 4,55 von 8 Kernen im Default jedoch schlecht genutzt – das ist kein Rechen-Engpass, sondern Thread-Synchronisation/Scheduling.

---

## 2. Messaufbau

### 2.1 Bestehende Instrumentierung

`src_qwen4/00_base/q4_profile.c` (`QW4_PROFILE=1`) liefert nur globale Wall-Clock-Summen über alle Tokens und Layer (`hc`, `attn`, `moe`, `head`, `gdn_bundle`, `gdn_recur`, `sa_proj`, `sa_attend`, `sa_out`). Es gibt keine Layer-, Thread-, Speicher- oder CPU-Zeit-Aufschlüsselung.

### 2.2 Temporärer Trace-Build

Für diese Analyse wurde eine Kopie unter `/tmp/opencode/q4-perf/src_qwen4` verwendet und mit `q4_trace.c/.h` instrumentiert; `src_qwen4` im Repository blieb unverändert. Das Besondere:

- Binäres Ereignisformat (40 Byte): `timestamp_ns, tid, cpu_id, token_idx, layer, op, kind, a, b`
- `kind = 0/1` = Begin/End für verschachtelte Phasen; `kind = 2` = Complete-Events für Worker-Threads (Routed Experts, HC-Unterschritte)
- Token-CSV mit Wand-/CPU-Zeit, Minor-/Major-Page-Faults, Block-I/O, RSS, Context-Switches
- Aktiv nur mit `Q4_TRACE_OUT=<pfad>`; ohne Variable keine Ausgabe
- Tracepunkte:
  - Token: Embedding, 40 Layer, HC-Head, LM-Head, Sampling
  - Layer: PLE (nur Layer 1), HC-Mix A/F, HC-Combine A/F, GDN-/Attention-Hälfte, MoE
  - GDN: Projektionsbundle, Conv+SiLU, q/k-L2-Norm, DeltaNet-Rekurrenz, Head-Norm/Gate, Ausgabe-Projektion
  - Full Attention: Projektionsbundle, Q/K-Norm+RoPE, Indexer-Auswahl, Attention (QK/Softmax/AV/Gate), Ausgabe-Projektion
  - MoE: Router+Shared-Bundle, Softmax/Top-8, Shared-Down, Routed-Region, **jeder der 8 Experten**, Combine
  - HC: intern Norm, Down-Projektion, Up-Projektion, gated Mix

**Overhead-Kontrolle:** Der Trace-Build ohne Trace-Ausgabe erreicht praktisch dieselbe Geschwindigkeit wie `bin/qwen4` (Median ca. 66,0 ms gegenüber 66,4 ms unbemerkt). Der Trace selbst (ca. 150.000 Ereignisse für 64 Tokens inkl. Prefill, 4 MB) ändert die Median-Zeit nur im Rauschen. Die Messungen sind Einzel-Läufe nach einem Warmup-Lauf; die Streuung zwischen Läufen liegt bei ca. 3–6 %.

### 2.3 „Warm“ – was das hier bedeutet

Das Modell ist mit 36,09 GB größer als der verfügbare RAM (30 GB, davon ca. 18 GB frei). „Warm“ heißt hier daher **nicht**, dass alle Gewichte im RAM liegen, sondern:

- derselbe deterministische Prompt und dieselbe Tokenfolge (`temp=0`, Seed 42) werden zuvor mindestens einmal komplett durchlaufen,
- der heiße Working Set (genutzte Experten, dichte Gewichte) befindet sich im Page-Cache,
- im Trace: **0 Major-Page-Faults, 0 gelesene Blöcke (`inblock=0`), 0 geschriebene Blöcke**, maximale RSS ca. 13–14 GB (bei 64 Kontext) bzw. 16,6 GB (bei 512 Kontext).

Es wird also aus dem Page-Cache gelesen, aber die Gewichte müssen trotzdem bei jedem Token vom DRAM zu den Kernen transportiert werden. Der 47/48-GB/s-Engpass ist DRAM-Bandbreite, nicht Disk-I/O.

### 2.4 Perf

`perf_event_paranoid=2`, kein passwortloses `sudo`. `perf stat` funktioniert für User-Space-Events. `perf record -g` schlug an den Rechte-/Mlock-Grenzen fehl. Die `perf`-Zähler wurden nach dem Prefill an den laufenden Engine-Prozess angehängt (`perf stat -p <pid>`), sodass nur die Decode-Phase gezählt wird und weder Modellladen noch Prefill oder Python-Treiber enthalten sind.

### 2.5 Reproduktion der wichtigsten Läufe

```bash
cd /tmp/opencode/q4-perf

# Warmup + Trace, 64 Prompt, 64 generierte Tokens, 63 Decode-Forwards
python3 bench/run_once.py --engine bin/qwen4-trace \
  --model /home/quinn/colibri-models/qwen4-35b \
  --ctx 512 --threads 8 --prompt-length 64 --gen 64 --warmups 1 \
  --trace-out /tmp/opencode/q4-perf/trace_gdn64.bin
python3 analyze.py trace_gdn64.bin

# Mit optimierter OpenMP-Konfiguration
OMP_WAIT_POLICY=active OMP_PROC_BIND=close OMP_PLACES=cores \
python3 bench/run_once.py --engine bin/qwen4-trace \
  --model /home/quinn/colibri-models/qwen4-35b \
  --ctx 512 --threads 8 --prompt-length 64 --gen 64 --warmups 1 \
  --trace-out /tmp/opencode/q4-perf/trace_active64.bin

# Perf-Counter nur während Decode
python3 bench/perf_decode.py --engine bin/qwen4-trace \
  --model /home/quinn/colibri-models/qwen4-35b \
  --ctx 512 --threads 8 --prompt-length 64 --gen 64 \
  --out /tmp/opencode/q4-perf/perf_decode_stat.txt
```

---

## 3. Basiswerte und Threading

### 3.1 Standardkonfiguration (8 Threads, warm, 64/64)

| Metrik | Wert |
|---|---:|
| Tokenzeit Mittel / Median | 66,55 / 65,93 ms |
| Tokenzeit min / max | 62,66 / 76,49 ms |
| Durchsatz | ca. 15,0 Tok/s |
| Prozess-CPU-Zeit pro Token | 303,2 ms |
| CPU/Wall | 4,55 von 8 Kernen = **56,8 %** |
| Freiwillige Context-Switches/Token | **6.393** |
| Unfreiwillige Context-Switches/Token | 178 |
| Minor Page-Faults/Token | 535 |
| Major Page-Faults / Disk-Blöcke/Token | 0 / 0 |
| Max. RSS | ca. 13,1–14,4 GB |

### 3.2 Thread-Skalierung (64 Prompt, 32 generierte Tokens, warm, Default-Engine)

| Threads | Median ms/Token | Tok/s | Anmerkung |
|---:|---:|---:|---|
| 1 | 187,03 | 5,34 | ein Kern, keine Parallelität |
| 2 | 107,73 | 9,29 | |
| 4 | 69,86 | 14,25 | |
| 6 | 69,92 | 14,28 | kein Gewinn gegenüber 4 |
| 8 | 64,60 | 15,49 | Default |
| 4, nur P-Cores (0–3) | 67,04 | 14,79 | besser als 4 beliebige Threads |
| 4, nur LPE-Cores (4–7) | 94,82 | 10,55 | ca. 1,4× langsamer als P-Cores |

Die Skalierung sättigt früh: 4 → 6 Threads bringt nichts, 4 → 8 nur ca. 8 %. Gleichzeitig sind 4 P-Cores allein fast so schnell wie 8 Threads auf allen Kernen. Das passt zu einer Mischung aus Bandbreitenlimit und Threading-Overhead; die LPE-Kerne helfen nur begrenzt, weil sie langsamer und schlechter in die Barrieren eingebunden sind.

### 3.3 OpenMP-Laufzeit – der größte Einzelhebel

Gleicher Lauf wie 3.2, nur mit Umgebungsvariablen (keine Codeänderung):

| Konfiguration (8 Threads) | Median ms/Token | Tok/s | Delta |
|---|---:|---:|---:|
| Default | 64,60 | 15,49 | – |
| `OMP_WAIT_POLICY=active` | 54,00 | 18,03 | +16 % |
| `GOMP_SPINCOUNT=INFINITE` | 51,84 | 18,10 | +17 % |
| `OMP_PROC_BIND=close OMP_PLACES=cores` | 52,81 | 18,68 | +21 % |
| `OMP_WAIT_POLICY=active OMP_PROC_BIND=close OMP_PLACES=cores` | **51,03** | **19,16** | **+24 %** |

Im Trace mit `active`+Bindung (63 Decode-Forwards) sinkt die mittlere Tokenzeit von 66,55 auf **53,97 ms** (Median 52,34 ms). Dabei ändern sich:

| Metrik | Default | `active` + Bindung |
|---|---:|---:|
| CPU/Wall | 4,55 / 8 (56,8 %) | **7,81 / 8 (97,7 %)** |
| Freiwillige Context-Switches/Token | 6.393 | **39** |
| Unfreiwillige Context-Switches/Token | 178 | 100 |
| Expert-Events pro Thread | ungleich (2.525–3.909 CPU-Zuordnungen) | exakt 2.520 pro Thread |
| Worker-CPU-Zuordnung | 0–3 häufiger als 4–7 | je 2.520 Events pro Kern |
| Minor Page-Faults/Token | 535 | 535 |
| Major Page-Faults/Token | 0 | 0 |

**Mechanismus:** Die vielen kleinen OpenMP-Regionen (besonders die 80 HC-Mixer mit je ca. 0,1 ms und die 40 MoE-Regionen mit je ca. 0,3–0,5 ms) zwingen die Threads zu häufigen Barrieren. Im Default lassen die Threads die CPU zwischen den Regionen schlafen (hohe freiwillige Context-Switches); beim Aufwachen entsteht eine Verzögerung von ca. 0,1–0,25 ms, und die Arbeit läuft in Wellen statt parallel. Beispiel Layer 0, Token 1 im Default-Trace:

- 6 Experten starten bei t ≈ 0,00–0,01 ms und enden bei ca. 0,19–0,24 ms,
- 2 weitere Experten starten erst bei ca. 0,19 bzw. 0,24 ms und enden bei 0,35 bzw. 0,46 ms.

Die Summe der maximalen Expertenzeiten pro Layer (12,3 ms) unterschätzt deshalb die tatsächliche Routed-Region (18,2 ms). Mit `active`+Bindung verschwindet diese zweite Welle.

**Wichtige Einschränkung:** `OMP_WAIT_POLICY=active` lässt wartende Threads busy-spinnen. Das kostet Energie und kann bei parallelen Prozessen oder im Akkubetrieb Nachteile haben. `OMP_PROC_BIND=close OMP_PLACES=cores` allein bringt bereits etwa +21 % und ist möglicherweise der bessere Default; ein endlicher Spin-Count (`GOMP_SPINCOUNT`) kann einen Kompromiss darstellen. Das sollte separat auf Energieaufnahme und Mehrbenutzerbetrieb geprüft werden.

### 3.4 Umsetzung als Engine-Default und finaler Benchmark

**Implementierung (`src_qwen4/90_cli/q4_main.c`):**

- Die Engine setzt beim Start Defaults für `OMP_PROC_BIND=close`, `OMP_PLACES=cores` und `OMP_WAIT_POLICY=active`; zusätzlich `omp_set_dynamic(0)` und bei `--threads N` `omp_set_num_threads(N)`.
- Explizit vom Nutzer gesetzte `OMP_*`-Variablen werden **nicht** überschrieben. Ist `OMP_PROC_BIND` bereits gesetzt, wird kein Re-Exec durchgeführt: `libgomp` pinnt den Main-Thread sonst schon vor `main()` auf einen Platz, sodass das Kind eine Single-CPU-Maske erben würde; in diesem Fall übernimmt die explizite Bindung die Kontrolle.
- GCCs `libgomp` liest die OpenMP-ICVs bereits vor `main()` und bietet keine portable Setter-API für Wait-Policy, Proc-Bind oder Places. Deshalb exportiert die Engine die fehlenden Defaults und startet sich einmalig über `execv("/proc/self/exe", argv)` neu (Sentinel `QW4_OMP_DEFAULTS_APPLIED`). Damit greifen die Defaults unabhängig davon, ob die Engine direkt, über den Server oder über Benchmarks gestartet wird.

**Gepaarter Benchmark** (3 randomisierte, überlappende Runden; jeweils 1 Warmup + 2 Messläufe mit 64 Prompt-/64 Decode-Tokens, `ctx=512`, 8 Threads; Median über die Runden; alter und neuer Stand abwechselnd in derselben Messreihe):

| Konfiguration | Median ms/Token | Tok/s | Prefill s | Delta Tok/s vs. alt |
|---|---:|---:|---:|---:|
| Alter Default (`qwen4` vor Änderung) | 63,30 | 15,77 | 1,536 | – |
| **Neuer Default (`close`/`cores`/`active`)** | **50,16** | **19,53** | **1,454** | **+23,8 %** |
| Explizit `active` + `close` + `cores` | 51,32 | 18,80 | 1,475 | +19,2 % |
| `spread` + `cores` + `active` | 50,15 | 19,46 | 1,454 | +23,4 % |
| `GOMP_SPINCOUNT=300000` + `close` + `cores` (passiv) | 50,13 | 19,35 | 1,454 | +22,7 % |
| `GOMP_SPINCOUNT=1000000` + `close` + `cores` (passiv) | 50,10 | 19,74 | 1,449 | +25,2 % |
| `close` + `cores`, passiv (ohne Spin) | 54,09 | 18,18 | 1,469 | +15,3 % |

Die Varianten mit `active`, endlichem `GOMP_SPINCOUNT` (300k/1M) und `spread` liegen alle innerhalb der Messstreuung um ca. 50,1 ms; der neue Default ist also praktisch am Optimum. Gewählt wurde die Standard-OpenMP-Konfiguration `close` + `cores` + `active` ohne GCC-spezifische `GOMP_*`-Abhängigkeit. `spread` wäre bei weniger als 8 Threads schlechter (verteilt 4 Threads auf gemischte P-/LPE-Kerne), `close` legt 4 Threads auf die vier P-Cores. Der Prefill profitiert ebenfalls leicht (1,536 → 1,454 s, −5,3 %). Die frühere Absolutzeit von 66,6 ms lag an etwas anderer Hintergrundlast; für die Bewertung ist der gepaarte Vergleich in derselben Messreihe maßgeblich.

**Hinweis Energie:** `active` hält die Threads an Barrieren busy. Falls Energie/Mehrbenutzerbetrieb wichtiger sind als die letzten Prozent, sind `OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=passive` (~54 ms) oder ein expliziter `GOMP_SPINCOUNT` die Alternativen; die Defaults lassen sich per Umgebungsvariable überschreiben.

---

## 4. Phasenaufschlüsselung pro Token

**Messung:** 64 Prompt-Tokens, 63 Decode-Forwards (64 generierte Tokens, letzter Token benötigt keinen Forward), 8 Threads, warm. Werte sind Mittel über alle Decode-Tokens; `n/tok` ist die Anzahl der Aufrufe pro Token. Die Summe der Einzelphasen liegt leicht unter der Tokenzeit, weil kleine Anteile (u. a. Sampling/Protokoll, Cache-/Schleifenoverhead) nicht in allen Blöcken enthalten sind.

### 4.1 Default (ohne OpenMP-Tuning)

| Phase | n/tok | Mean ms | Median ms | Anteil Token |
|---|---:|---:|---:|---:|
| Embedding | 1 | 0,006 | 0,002 | 0,0 % |
| **HC-Mix (A+F)** | 80 | **12,324** | 0,136 | **18,5 %** |
| HC-Combine (A+F) | 80 | 0,236 | 0,002 | 0,4 % |
| GDN-Projektionen (5 GEMVs) | 30 | 9,168 | 0,286 | 13,7 % |
| GDN Conv+SiLU | 30 | 1,261 | 0,038 | 1,9 % |
| GDN q/k-L2-Norm | 30 | 0,028 | 0,001 | 0,0 % |
| GDN DeltaNet-Rekurrenz | 30 | 2,498 | 0,073 | 3,7 % |
| GDN Head-Norm + z-Gate | 30 | 0,358 | 0,010 | 0,5 % |
| GDN Ausgabe-Projektion | 30 | 3,536 | 0,108 | 5,3 % |
| SA-Projektionen (5 GEMVs) | 10 | 3,513 | 0,340 | 5,3 % |
| SA Q/K-Norm + RoPE | 10 | 0,126 | 0,009 | 0,2 % |
| SA Indexer-Auswahl | 10 | 0,028 | 0,003 | 0,0 % |
| SA Attention-Kern | 10 | 0,705 | 0,070 | 1,1 % |
| SA Ausgabe-Projektion | 10 | 1,548 | 0,137 | 2,3 % |
| MoE Router+Shared-Bundle | 40 | 3,317 | 0,077 | 5,0 % |
| MoE Softmax + Top-8 | 40 | 0,120 | 0,003 | 0,2 % |
| MoE Shared Expert | 40 | 1,607 | 0,035 | 2,4 % |
| **MoE Routed Experts ×8** | 40 | **18,183** | 0,420 | **27,3 %** |
| MoE Combine | 40 | 0,143 | 0,003 | 0,2 % |
| PLE (nur Layer 1) | 1 | 0,705 | 0,684 | 1,1 % |
| **Attention-Hälfte gesamt** | 40 | 22,918 | 0,543 | 34,4 % |
| **MoE-Hälfte gesamt** | 40 | 23,488 | 0,542 | 35,2 % |
| **Layer 0–39 gesamt** | 40 | 59,778 | 1,404 | 89,6 % |
| HC-Head | 1 | 0,158 | 0,134 | 0,2 % |
| **LM-Head** | 1 | **6,722** | 6,858 | **10,1 %** |
| Sampling | 1 | 0,217 | 0,231 | 0,3 % |
| **Token gesamt** | 1 | **66,684** | **65,927** | 100 % |

Layer-Mittel: GDN-Layer 1,496 ms, SA-Layer 1,491 ms (bei 64 Kontext). Einzelne Layer: Minimum 1,37 ms (Layer 10), Maximum 2,17 ms (Layer 1 wegen PLE).

### 4.2 Mit `OMP_WAIT_POLICY=active` + Bindung

| Phase | Mean ms | Anteil Token | Veränderung gegenüber Default |
|---|---:|---:|---:|
| HC-Mix | 9,034 | 16,7 % | −27 % |
| GDN-Projektionen | 7,998 | 14,8 % | −13 % |
| GDN Conv | 1,227 | 2,3 % | −3 % |
| GDN Rekurrenz | 1,910 | 3,5 % | −24 % |
| GDN Ausgabe | 2,990 | 5,5 % | −15 % |
| SA-Projektionen | 3,247 | 6,0 % | −8 % |
| SA Attention-Kern | 0,784 | 1,5 % | +11 % (Rauschen) |
| SA Ausgabe | 1,380 | 2,6 % | −11 % |
| MoE Bundle | 2,714 | 5,0 % | −18 % |
| MoE Shared | 1,094 | 2,0 % | −32 % |
| **MoE Routed** | **13,779** | **25,5 %** | **−24 %** |
| MoE Combine | 0,113 | 0,2 % | −21 % |
| PLE | 0,771 | 1,4 % | +9 % |
| Attention-Hälfte | 20,060 | 37,2 % | −12 % |
| MoE-Hälfte | 17,863 | 33,1 % | −24 % |
| LM-Head | 5,948 | 11,0 % | −12 % |
| Sampling | 0,387 | 0,7 % | Rauschen |
| **Token gesamt** | **53,968** | 100 % | **−19 % (Mean); Median 52,3 ms** |

Die prozentualen Gewinne sind bei den stark barriere-/wellenbehafteten Phasen (HC, Routed Experts, Shared, Rekurrenz) am größten, bei den bereits gut gesättigten großen GEMVs (GDN-Projektionen, SA-Projektionen, LM-Head) kleiner.

### 4.3 HC-Mixer intern

Die 81 HC-Mix-Aufrufe pro Token (80 Layer-Mixer + HC-Head) verteilen sich wie folgt (Complete-Events; Summen über alle Aufrufe pro Token, inkl. Head):

| Unterschritt | Default ms/Token | Mit `active`+Bindung ms/Token | Bemerkung |
|---|---:|---:|---|
| Down-Projektion `[260×8192]` | 4,718 | 4,444 | 260 Zeilen, je 8192 Spalten; Q8_0 |
| Up-Projektion `[8192×256]` | 4,884 | 3,855 | 8192 Zeilen, je 256 Spalten; Q8_0 |
| Gated Mix (4×2048 Sigmoid/Mul) | 2,105 | 0,812 | reine Elementwise-Arbeit, im Default stark von Barrieren/Scheduling betroffen |
| RMSNorm (4×2048) | ca. 0,8 | ca. 0,1–0,3 | aus Differenz zu HC-PRE/HEAD_HC abgeleitet |
| **HC-Mix gesamt** | **12,48** | **9,15** | inkl. HC-Head |

Obwohl die HC-Mathematik nur ca. 4,2 Mio. MACs pro Mixer kostet, liest jeder Mixer zwei Q8_0-Matrizen mit zusammen ca. **4,49 MB**; über 80 Layer-Mixer sind das **359 MB pro Token** (plus 4,5 MB Head). HC ist damit der drittgrößte Gewichtsleser und praktisch reine Speicherbandbreiten-/Overhead-Arbeit. Die gated Mix-Schleife (8192-mal 4 Sigmoid+Mul) ist im Default mit 2,1 ms unverhältnismäßig teuer und zeigt, wie stark die kurze parallele Region unter Thread-Aufweckverzögerungen leidet.

---

## 5. Speicherbandbreite und Gewichte

### 5.1 Tatsächlich gelesene Gewichtsbytes pro Token

Basierend auf den Tensorformen/-typen der verwendeten GGUF-Shards (40 Layer; MTP-Block 40 nicht mitgerechnet) und der Laufzeitkonvertierung von GDN-Dense-Matrizen nach `Q4_D32` (20 Byte pro 32 Werte = 0,625 Byte/Parameter, Default `QW4_DENSE_Q4="gdn"`):

| Gruppe | Bytes pro Token | Anteil an 2,57 GB | Datenformat / Hinweis |
|---|---:|---:|---|
| Routed Experts (8/256 pro Layer) | **0,668 GB** | 26,0 % | Gate/Up Q4_K, Down Q5_K; 21,39 GB über alle 256 Experten × 40 Layer, davon 8/256 = 1/32 pro Token |
| GDN-Dense (30 Layer) | **0,633 GB** | 24,6 % | nach Laufzeit-Konvertierung Q4_D32 (aus Q8_0); inkl. Projektionen, W_out, kleine Vektoren |
| LM-Head | **0,417 GB** | 16,2 % | `output.weight` Q6_K `[248320×2048]` |
| Hyper-Connections (80 Mixer) | **0,360 GB** | 14,0 % | Q8_0; 4,49 MB pro Mixer |
| Full-Attention-Dense (10 Layer) | **0,290 GB** | 11,3 % | Q8_0/Q5_K/F32; nicht von der GDN-Konvertierung betroffen |
| Shared Expert + Router (40 Layer) | **0,155 GB** | 6,0 % | überwiegend Q8_0 + F32-Router/Shared-Gate |
| PLE-Dense (nur Layer 1) | 0,042 GB | 1,6 % | W_key/W_value etc. |
| HC-Head | 0,004 GB | 0,2 % | Q8_0 |
| Embedding-Zeile / PLE-Tabellenzeilen | < 0,001 GB | 0,0 % | 16 Zeilen der PLE-Tabelle |
| **Summe Gewichte** | **2,569 GB** | 100 % | zzgl. Aktivierungen/KV-Cache |

Nicht in den 2,57 GB enthalten sind Aktivierungen, KV-Cache und Indexer-Cache. Bei 2048 Kontext kommt z. B. der Attention-Lesezugriff auf ca. 80 MB KV-Cache über 10 SA-Layer hinzu (2048 Tokens × 4 KiB/Token × 10 Layer), was die steigende Attention-Zeit miterklärt, aber die Gewichtsbandbreite nicht dominiert.

### 5.2 Effektive Bandbreite

| Zustand | Tokenzeit (Median) | Gewichtsbandbreite (2,569 GB) |
|---|---:|---:|
| Default, 8 Threads | 65,93 ms | **39,0 GB/s** |
| `active` + Bindung, 8 Threads | 52,34 ms | **49,1 GB/s** |
| Einfacher 8-Thread-Streaming-Lesetest (1 GiB Array, 20 Passes) | – | **48,9 GB/s** |
| Einfacher 4-Thread-Lesetest | – | 28,5 GB/s |
| Einfacher 1-Thread-Lesetest | – | 7,9 GB/s |

Die Übereinstimmung von **49,1 GB/s** im optimierten Decode mit **48,9 GB/s** im einfachen Lesetest ist der zentrale Speicherbefund: Im warmen, thread-optimierten Decode ist die DRAM-Lesebandbreite praktisch ausgeschöpft. Das ist auch plausibel für die einzelnen Bandbreiten-sensitive Posten:

- Routed Experts: 0,668 GB / 13,78 ms ≈ **48,5 GB/s**
- HC: 0,360 GB / 9,03 ms ≈ **39,8 GB/s** (mit Bindung; Luft durch Scheduling/Wakeup und Elementwise-Anteil)
- LM-Head: 0,417 GB / 5,95 ms ≈ **70,1 GB/s** (Q6_K-Kern mit guter ILP/Prefetch; der einfache Summen-Lesetest ist nicht das absolute Hardware-Limit)
- GDN-Projektionen + Ausgabe: 0,633 GB / 10,99 ms ≈ **57,6 GB/s** (Q4_D32-Kern, ebenfalls sehr bandbreiteneffizient)

Die niedrigere Default-Bandbreite (39 GB/s) ist also kein Speicherzugriffsproblem der Kerne selbst, sondern die Folge davon, dass die Threads während der kurzen Regionen nicht durchgehend Daten anfordern.

### 5.3 `perf`-Zähler (Default, nur Decode-Phase, 63 Tokens, 4,60 s)

| Zähler | cpu_atom (4–7) | cpu_core (0–3) | Summe / Kennzahl |
|---|---:|---:|---:|
| Cycles (User) | 65,96 Mrd. | 75,67 Mrd. | 141,63 Mrd. |
| Instructions (User) | 189,04 Mrd. | 247,49 Mrd. | 436,52 Mrd. |
| Branches | 13,42 Mrd. | 17,48 Mrd. | 30,90 Mrd. |
| Branch-Misses | 5,89 Mio. | 49,50 Mio. | 55,39 Mio. (0,18 %) |
| LLC-Loads | 52,88 Mio. | 177,04 Mio. | 229,92 Mio. |
| LLC-Load-Misses | 52,88 Mio. | 109,31 Mio. | 162,19 Mio. (**70,5 %**) |

Abgeleitet: **IPC ≈ 3,08** (Instructions/Cycles), **Branch-Miss-Rate 0,18 %**, **LLC-Load-Miss-Rate 70,5 %**. Die Atom-Kerne haben bei LLC-Loads praktisch 100 % Misses (52,88 Mio. von 52,88 Mio.), was zu ihrem kleineren Cache und der Strom-/Streaming-Last passt. Die absoluten Cycle-Werte wirken im Verhältnis zur gemessenen CPU-Zeit hoch (die PMU-Zählung auf Hybrid-CPUs und die Frequenzskalierung sollten hier nicht überinterpretiert werden); die Verhältnisse (IPC, Miss-Raten) sind die belastbare Aussage. Demand-LLC-Misses allein erklären nicht die volle Gewichtsbandbreite, da Hardware-Prefetcher und Streaming-Zugriffe nicht vollständig in `LLC-loads` erscheinen.

**Fazit Speicher:** Kein Hinweis auf fehlerhafte Speicherbelegung, evtl. übermäßige Page-Faults oder Disk-I/O im warmen Zustand. Die Zugriffsmuster der großen GEMVs sind bereits bandbreiteneffizient. Optimierungen müssen an den **Bytes** oder an der **Thread-Auslastung** ansetzen.

---

## 6. Kontextabhängigkeit (Attention und Indexer)

Gleiche Engine, 8 Threads, Default-OpenMP (ohne `active`/Bindung), warm, 64 generierte Tokens:

| Prompt-/Kontextlänge | SA_ATTN ms/Token | SA_IDX ms/Token | SA-Layer ms/Layer | GDN-Layer ms/Layer | Token Mean / Median | CPU/Wall |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0,705 | 0,028 | 1,49 | 1,50 | 66,68 / 65,93 ms | 4,55 / 8 (56,8 %) |
| 512 | 3,420 | 0,084 | 1,74 | 1,45 | 67,58 / 66,97 ms | 4,64 / 8 (58,0 %) |
| 2048 | 12,968 | 0,935 | 2,68 | 1,32 | 72,97 / 72,33 ms | 4,68 / 8 (58,6 %) |

Beobachtungen:

- **Bis 512 Tokens** bleibt der Attention-Kern mit ca. 3,4 ms moderat; die Gesamtzeit steigt kaum, weil andere Phasen (u. a. Expertenwahl) leicht schwanken.
- **Bei 2048 Tokens** kosten die 10 SA-Layer zusammen ca. 13 ms Attention + 0,94 ms Indexer; die SA-Layer sind dann doppelt so teuer wie GDN-Layer (2,68 vs. 1,32 ms). Der Token-Median steigt auf 72,3 ms (+10 % gegenüber 64 Kontext).
- Der Indexer wird erst ab `nb > 512` Blöcken aktiv (`pos ≥ 2048` bei 4-Token-Blöcken). Bei 2048–2110 Tokens liegt `nb` bei 513–528, also knapp über der Schwelle; die 0,94 ms sind bereits sichtbar, wachsen aber mit längerem Kontext linear (ein Score pro 4-Token-Block, 512 MACs/Block).
- Die Attention selbst ist bei 2048 auf ≤ 2048 selektierte Tokens begrenzt (`nsel = min(pos+1, 2048)`), sodass ihre Kosten ab ca. 2048 Tokens nicht mehr mit der Kontextlänge wachsen – der Indexer-Aufwand wächst aber weiter.
- Die geringere CPU-Auslastung bei long context (58,6 %) zeigt, dass auch dort Threading-Overhead und nicht nur Bandbreite eine Rolle spielt; die `active`+Bindung-Optimierung wurde für 2048 Kontext nicht separat gemessen, dürfte aber ähnlich wirken.

---

## 7. Bewertung der einzelnen Komponenten

### 7.1 Routed Experts (MoE) – größter Einzelposten, bandbreitengesättigt

- 320 Expertenausführungen pro Token (8 × 40 Layer), je 3 GEMVs (Gate `[512×2048]`, Up `[512×2048]`, Down `[2048×512]`).
- Ein Experte liest ca. **1,90 MB** (Gate 0,59 MB Q4_K, Up 0,59 MB Q4_K, Down 0,72 MB Q5_K) → 8 Experten/Layer = **15,2 MB**, über 40 Layer **0,668 GB/Token**.
- Mit Bindung 13,78 ms → **48,5 GB/s**, praktisch am Speicherlimit. Im Default 18,18 ms, weil die Experten in Wellen laufen (siehe 3.3).
- Einzelne Experten dauern im Mittel ca. 0,22–0,245 ms (Median), die langsamsten bis ca. 5 ms (einzelne Ausreißer durch Scheduling). Die Routed-Region ist stark durch die langsamste Expertengruppe bzw. deren Startzeit bestimmt.
- **Optimierungshebel:** Weniger Bytes pro Experte (niedrigere Quantisierung von Down/Gate/Up, aber Qualitätsprüfung nötig), oder weniger Experten pro Token (Top-k-Änderung, ebenfalls Qualitätsfrage). Ein reiner CPU-Kernel-Tuning-Ansatz bringt hier wenig, solange die Bandbreite limitiert. Ein Prefetch/Read-ahead über Experten hinweg kann helfen, die Latenz zu verstecken, aber nicht die Bandbreitengrenze verschieben.

### 7.2 Hyper-Connections – überraschend teuer, stark Q8-bandbreiten- und overheadgetrieben

- 80 Mixer pro Token (2 pro Layer) plus Head-Mixer; jeder Mixer liest ca. **4,49 MB Q8_0** (Down 2,26 MB + Up 2,23 MB) → **0,360 GB/Token**.
- Default 12,32 ms, mit Bindung 9,03 ms. Intern: Down 4,44 ms, Up 3,86 ms, gated Mix 0,81 ms (jeweils für 81 Aufrufe inkl. Head).
- Der gated Mix (nur 8192 Sigmoid/Mul-Operationen) braucht im Default 2,1 ms, mit Bindung 0,81 ms – ein klares Symptom der Barrieren-/Weckproblematik in sehr kurzen Regionen.
- **Optimierungshebel:**
  1. HC-Gewichte von Q8_0 auf Q4 umstellen (`QW4_DENSE_Q4` unterstützt bereits `hc`; Default ist nur `gdn`). Das würde die HC-Bytes etwa halbieren (ca. 0,18 GB/Token) und bei Bandbreitenlimit ca. 3–6 ms/Token Potenzial bieten, muss aber gegen NLL/Qualität geprüft werden.
  2. Die HC-Mixer-Regionen stärker zusammenfassen oder die gated-Mix-Schleife in bestehende Regionen integrieren, um Barrieren zu sparen. Mit `active`+Bindung ist der Mix bereits auf 0,81 ms gesunken; weitere Fusion könnte v. a. bei Default-Threading helfen.
  3. Die Down-Projektion hat nur 260 Zeilen bei 8192 Spalten, die Up-Projektion 8192 Zeilen bei 256 Spalten; die Up-Projektion ist möglicherweise durch die kurze Zeilenlänge (256 Werte) und die Aktivierungspackung weniger effizient als die Down-Projektion. Ein Blick auf den generierten Q8-Kernel bzw. das Alignment der 256-Spalten-Zeilen lohnt sich.

### 7.3 GDN-Projektionen und -Ausgabe – großer, bereits guter Bandbreitenkern

- 30 GDN-Layer, zusammen **0,633 GB/Token** (nach Q4_D32-Konvertierung), größter Posten nach Routed Experts/HC.
- Default 12,70 ms (Projektionen 9,17 + Ausgabe 3,54), mit Bindung 10,99 ms. Das entspricht ca. 58 GB/s im optimierten Lauf – sehr nahe an der Bandbreitengrenze.
- Die Projektionen werden als 5er-Bundle (`qk`, `v`, `z`, `a`, `b`) ausgeführt; `a`/`b` sind mit 32 Zeilen sehr klein und werden im Bundle von den großen Matrizen mitgetragen.
- **Optimierungshebel:** Hier ist der Kernel bereits effizient. Weitere Gewinne nur über weniger Bytes (GDN ist mit 0,625 B/Param bereits im 5-Bit-Bereich; niedrigere Quantisierung wäre ein Qualitätsthema) oder über besseres Verstecken von Latenz. Die wiederholten `calloc/malloc/free` in `q4_matvec_bundle` (pro Bundle, 70×/Token) sind kleine, aber unnötige Allokationen; ein TLS-/Stack-Reuse würde die 535 Minor-Faults/Token und Allocator-Zeit senken. Das ist ein kleiner Hebel, kein Gamechanger.

### 7.4 LM-Head – fester 0,42-GB-Block pro Token

- `output.weight` ist Q6_K `[248320×2048]` = **417,2 MB**, wird pro Token komplett gelesen; 6,72 ms Default, 5,95 ms mit Bindung → **70 GB/s** effektiv. Das ist der einzige Posten, der die einfache Streaming-Bandbreite deutlich übertrifft (Q6_K-Kernel mit guter ILP/Prefetch).
- **Optimierungshebel:** Niedrigere Quantisierung des Heads (z. B. Q4_K/Q5_K) würde direkt ~0,2 GB/Token sparen; das ist bei 15–20 Tok/s ein potenzieller zweistelliger Prozentgewinn, muss aber gegen Logit-/Qualitätsverlust geprüft werden. Für `temp=0` (Argmax) könnte man theoretisch nur das Maximum berechnen, aber die Matrix muss trotzdem vollständig gelesen werden; der Engpass bleibt die Bandbreite, nicht die Speicherung der 248k Logits.

### 7.5 Full Attention / Indexer

- Bei kurzem Kontext (64) ist der Attention-Kern mit 0,71 ms/Tag unbedeutend; die Projektionen (SA_PROJ 3,5 ms, SA_OUT 1,5 ms) und die Dense-Gewichte (0,29 GB/Token) sind wichtiger.
- Ab 512/2048 Tokens wird der Attention-Kern relevant (3,4 / 13,0 ms). Ursachen: mehr selektierte Tokens (`nsel` steigt bis 2048), KV-Cache-Zugriffe (2 KV-Heads × 256, 4 KiB/Token × nsel, bei 2048 also ca. 8 MB pro Layer und Token, 80 MB über 10 Layer), Softmax und QK/AV.
- Der Indexer bleibt bis 2048 Kontext mit ≤ 0,94 ms moderat, wächst aber linear mit `nb` und wird bei sehr langem Kontext (z. B. 32k+) stärker.
- **Optimierungshebel:** KV-Cache kompakter (f16/q8) würde die Attention-Bandbreite halbieren bzw. vierteln, ändert aber die Numerik; blockweise kontiguierliche Speicherung der selektierten K/V-Zeilen und Prefetch könnten die Zugriffslatenz senken. Indexer-Top-k und Pooling sind derzeit noch klein; bei langem Kontext lohnt eine genauere Untersuchung.

### 7.6 PLE (nur Layer 1)

- 0,71 ms Default / 0,77 ms mit Bindung, 1,1–1,4 % der Tokenzeit. Die PLE-Tabelle wird nur an 16 Zeilen gelesen (8 Bigramm + 8 Trigramm); die 0,042 GB Dense-Gewichte (W_key 8192×2048, W_value 2048×2048) sind der größte Anteil. Kein dringender Handlungsbedarf.

### 7.7 Kleine Phasen / Overhead

- **GDN Conv+SiLU** 1,26 ms, **GDN Rekurrenz** 2,50 ms (Default) / 1,91 ms (optimiert), **GDN Head-Norm+Gate** 0,36 ms. Die Rekurrenz ist mit 32 Heads × 128×128 Matrixzustand eigentlich nur ~1,57 Mio. MACs + 0,52 Mio. Decay-Multiplikationen; 1,9 ms deuten auf Overhead durch die 32 parallelen Heads, Zustandszugriffe (2 MiB S pro Layer, 30 Layer = 60 MiB) und wenige Threads pro Region hin. Eine Zusammenführung von Conv/Norm/Rekurrenz in weniger parallele Regionen oder eine Thread-Zuordnung mit fester Kernbindung kann hier noch einige Zehntel ms bringen.
- **Minor Page-Faults** 535/Token (ca. 2 MB) bei 0 Major-Faults: wahrscheinlich überwiegend Allokationen in `q4_matvec_bundle`/Scratch-Puffern und Thread-Stacks; kein Speicherleck, aber ein Kandidat für Reuse.
- **Freiwillige Context-Switches** sind mit 6.393/Token der deutlichste Einzelindikator für die OpenMP-Problematik; nach Bindung nur noch 39.

---

## 8. Priorisierte Empfehlungen

### P0 – Umgesetzt: OpenMP-Konfiguration als Engine-Default

1. **`OMP_PROC_BIND=close`, `OMP_PLACES=cores`, `OMP_WAIT_POLICY=active` sind jetzt Default** in `src_qwen4/90_cli/q4_main.c` (Details und Begründung des einmaligen Re-Execs in Abschnitt 3.4). Explizite `OMP_*`-Overrides bleiben wirksam. Gepaarter Benchmark: **63,30 → 50,16 ms Median, 15,77 → 19,53 Tok/s (+23,8 %)**.
2. **Geprüfte Alternativen:** `close`/`cores` ohne Spin (~54,1 ms), `spread`/`cores`/`active` (~50,15 ms), endlicher `GOMP_SPINCOUNT` 300k/1M (~50,1 ms). Alle Spin-Varianten liegen innerhalb der Streuung; die Standard-OpenMP-Variante wurde wegen Portabilität gewählt. Bei Energie-/Mehrbenutzerbetrieb kann `OMP_WAIT_POLICY=passive` gesetzt werden.
3. **Thread-Anzahl:** 4 P-Cores allein erreichen ca. 67 ms, 8 Threads mit Bindung ca. 50–53 ms. 6 Threads bringen nichts. Bei Hintergrundlast/Energiebudget kann `--threads 4` auf P-Cores eine sinnvolle Alternative sein.

### P1 – Byte-Reduktion bei den größten Bandbreitenposten (größter struktureller Hebel)

Reihenfolge nach erwartetem Nutzen/Aufwand:

1. **HC-Gewichte quantisieren:** Q8_0 → Q4 (z. B. `QW4_DENSE_Q4=hc` oder selektiv nur `hc_attn_down/up`, `hc_ffn_down/up`). Halbiert ca. 0,36 GB/Token auf ca. 0,18 GB → bei Bandbreitenlimit grob 3–6 ms/Tag Potenzial. Qualität (NLL) muss geprüft werden.
2. **LM-Head niedriger quantisieren:** Q6_K → Q5_K/Q4_K würde 0,42 GB auf ca. 0,33/0,27 GB senken; Logit-Qualität und Sample-Ergebnisse vergleichen.
3. **Routed Experts:** Down ist Q5_K (0,185 GB/Layer), Gate/Up sind Q4_K (je 0,151 GB/Layer). Eine Q4-Down-Variante würde ca. 0,06 GB/Token sparen; bei 0,668 GB und Bandbreitenlimit sind das ca. 1–3 ms/Tag. Qualitätsprüfung zwingend, da Down-Projektionen empfindlich sein können.
4. **Full-Attention-Dense (0,29 GB):** aktuell Q8_0/Q5_K; hier greift `QW4_DENSE_Q4` mit `sa` (bzw. `all`). Halbierung wäre ca. 0,15 GB → ~3 ms/Tag Potenzial, aber Achtung: Q, K, V, O sind qualitätssensibel.
5. **Shared Expert/Router (0,155 GB):** Q8 → Q4 für Shared-Gate/Up/Down (`sh` in `QW4_DENSE_Q4`) spart ca. 0,08 GB.

Wichtig: Alle Quantisierungsänderungen müssen gegen eine belastbare Qualitätsmetrik (NLL/Perplexität auf mehreren Prompts, nicht nur ein Prompt) geprüft werden. Der erwartete Durchsatzgewinn skaliert bei Bandbreitenlimit ungefähr mit der Byte-Reduktion: 10 % weniger Bytes ≈ 10 % mehr Tok/s, solange die Thread-Auslastung hoch bleibt.

### P2 – Code-/Threading-Optimierungen

1. **OpenMP-Regionen zusammenfassen / Spin-Verhalten der Engine:** Die vielen kleinen Regionen (80 HC-Mixer, 40 GDN-/SA-Bundles, Attention, Rekurrenz) sind der Grund für die Wakeup-Wellen. Neben den Laufzeitvariablen könnte man HC-Norm/Down/Up/Mix sowie die GDN-Rekurrenz+Nachbearbeitung stärker in bestehende Regionen integrieren oder persistente Thread-Teams mit expliziten Barriers verwenden. Erwarteter Zusatzgewinn nach P0: klein bis mittel, aber ohne Qualitätsrisiko.
2. **Allokationen in `q4_matvec_bundle` entfernen:** `calloc`/`malloc`/`free` für `acts`, `scratch`, `use` bei jedem Bundle-Aufruf durch Thread-lokale oder Stack-Puffer ersetzen. Reduziert Allocator-Overhead und Minor-Faults; geringer, aber einfacher Gewinn.
3. **GDN Conv + Rekurrenz + Gate-Norm:** 3,5 ms mit Bindung; prüfen, ob die Rekurrenz mit 32 Heads sinnvoll auf 8 Threads verteilt ist (4 Heads/Thread) und ob die Zustandsmatrix S (2 MiB pro Layer) cachefreundlicher layoutet werden kann. Auch die 30-malige Allocation/Initialisierung von Scratch und die `memcpy`-Kopien in `q4_gdn_recur` sind Kandidaten.
4. **Attention bei langem Kontext:** KV-Cache in f16/q8 oder blockweise kontiguierliche K/V-Speicherung; Indexer-Top-k bei sehr langem Kontext. Nur priorisieren, wenn eure reale Workload-Kontextlänge deutlich über 512–2048 liegt.

### P3 – Weitere Diagnose (falls Hardware-/Kernel-Ebene gewünscht)

- `perf record -g` war wegen `perf_event_paranoid=2` und fehlendem `sudo` nicht möglich. Mit erhöhten Rechten könnte man Funktions-Hotspots und Stall-Gründe (Topdown: Frontend-/Backend-/Memory-Bound) direkt messen. Die Trace- und `perf stat`-Daten reichen für die vorliegende Diagnose aus, ersetzen aber keine PMU-Topdown-Analyse.
- Eine gezielte Mikrobenchmark-Reihe pro Kernel (Q4_K/Q5_K/Q6_K/Q8_0/Q4_D32, verschiedene Zeilenzahlen 256/512/2048/8192) würde zeigen, ob einzelne Formate (z. B. Up-Projektion mit 256 Spalten) unter ihrem jeweiligen Bandbreitenpotenzial bleiben.
- Tests mit `QW4_DENSE_Q4=all`, `hc`, `sa`, `sh`, `gdn` und ggf. Head-Quantisierung sind direkt möglich und sollten zusammen mit NLL-Messungen erfolgen.

---

## 9. Fazit

- **Im warmen Decode ist die Engine im Default-Zustand nicht rechen-, sondern thread- und bandbreitenlimitiert.** Die Kerne sind zu 43 % untätig, obwohl die Daten im Page-Cache liegen und keine Disk-I/O stattfindet.
- **Der einfachste große Gewinn ist die OpenMP-Konfiguration und ist umgesetzt:** `OMP_PROC_BIND=close`, `OMP_PLACES=cores` und `OMP_WAIT_POLICY=active` sind jetzt Engine-Default in `q4_main.c`; der gepaarte Benchmark zeigt **63,30 → 50,16 ms Median (+23,8 % Tokendurchsatz)**, die CPU-Auslastung steigt von 57 % auf 98 %. Explizite `OMP_*`-Overrides bleiben möglich.
- **Danach liegt der Decode mit ca. 49 GB/s praktisch am gemessenen DRAM-Bandbreitenlimit von 48,9 GB/s.** Weitere nennenswerte Gewinne erfordern weniger gelesene Gewichtsbytes, insbesondere bei **Routed Experts (0,668 GB/Token)**, **HC-Mixern (0,360 GB, Q8 → Q4 naheliegend)**, **LM-Head (0,417 GB Q6_K)** und ggf. **GDN-Dense (0,633 GB, bereits Q4_D32)**. Jede Byte-Reduktion ist eine Qualitätsentscheidung und muss mit NLL-/Perplexitätsmessungen abgesichert werden.
- **Attention und Indexer sind bei kurzem/mittlerem Kontext (≤ 512) Nebenposten**, werden aber ab ca. 2048 Tokens relevant (Attention 13 ms, Indexer 0,94 ms). Bei langem Kontext lohnt eine eigene Optimierung von KV-Cache und Block-Speicherung.
- **HC-Mixer sind der unerwartet teure Posten** (ca. 17–19 % der Tokenzeit), obwohl sie mathematisch klein sind: Q8_0-Gewichte, viele kurze parallele Regionen und die gated-Mix-Schleife machen sie zu einem guten Ziel für Quantisierung und Regionen-Fusion.

---

## 10. Artefakte und Annahmen

- Trace-Build, Trace-Dateien, Analyse-Skripte und `perf`-Rohdaten liegen temporär unter `/tmp/opencode/q4-perf/` (nicht im Repository; `src_qwen4` blieb für die Diagnose unverändert, nur der OpenMP-Default in `src_qwen4/90_cli/q4_main.c` wurde anschließend umgesetzt):
  - `trace_gdn64.bin`, `trace_gdn512.bin`, `trace_gdn2048.bin`
  - `trace_active64.bin`, `trace_hc64.bin`, `trace_hc_active64.bin`
  - `analyze.py`, `analysis_*.txt`
  - `perf_decode_stat.txt`, `perf_stat.txt`
  - `gguf_info.py` (Tensorinventar/Byte-Abschätzung)
  - `benchmarks/final/` (gepaarter OpenMP-Vorher/Nachher-Benchmark, `summary.json`)
- Alle Messungen sind warm (ein Warmup-Lauf mit identischem Prompt, `temp=0`, Seed 42). Die absoluten Zeiten können je nach Hintergrundlast, CPU-Temperatur und Governor um einige Prozent schwanken; die Relationen und die Größenordnung der Effekte waren über mehrere Läufe stabil.
- Die Gewichtsbytes sind aus den Tensorformen/-typen der installierten `UD-Q4_K_XL`-GGUF-Shards und der Laufzeitkonvertierung (`QW4_DENSE_Q4="gdn"`) berechnet. Für andere Modell-/Quantisierungsvarianten ändern sich die Bytezahlen und damit die Bandbreitenbilanz proportional.
- `perf`-Zähler beziehen sich auf die Decode-Phase nach dem Prefill, angehängt an den Engine-Prozess; `perf record` war ohne erhöhte Rechte nicht verfügbar.
