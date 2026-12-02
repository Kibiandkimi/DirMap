# DirMap: where wall time and memory go — measurements for the Rust-migration question

Measurements only; no recommendation. Everything here was produced by the scripts in `/tmp/dirmap-profile/scripts/`; raw outputs are in `/tmp/dirmap-profile/out/`.

## 0. What was measured, and how

**Code.** Commit `17ac626` (HEAD of `main`), exported with `git archive` to `/tmp/dirmap-profile/src` and imported from there. The working tree at `/home/kibi/Work/DirMap` acquired uncommitted edits from another session while this work ran (9 modified files, among them `dirmap/service.py`, `dirmap/legend.py`, `dirmap/travel.py`; new `dirmap/transfer.py`), so the live tree would not have been the same program from one run to the next. Nothing under the repository was written. By the time the report was finished `main` itself had moved on to `c78b521` (seven commits, five of which change code behind steps 2 and 3); §11 repeats those two steps there. All other figures are `17ac626`.

**Data.** A byte copy of `/tmp/dirmap-work/data` at `/tmp/dirmap-profile/data`, used for all four steps, so that neither the store's lock file nor `plan_course` output touches `/tmp/dirmap-work`; `DIRMAP_CACHE_DIR=/tmp/dirmap-profile/cache`. Maps `szu-3` and `upload-f4fd82f6605e`.

**Machine.** Development laptop: AMD Ryzen 7 5700U (8 cores / 16 threads, clock capped at 1.8 GHz), 13 GiB RAM, Linux 7.0, Python 3.14.4, numpy 2.5, opencv-python-headless 4.14.0.94, scipy 1.18.1, ortools 9.15, tesseract 5. The machine was shared: a desktop session throughout (load average ≈ 3), and from about 14:15 other sessions running a browser-test server, pytest and another profiling script (load average 8–9). Repeated runs differ by about ±10 %, memory-bound C calls by more (§3, §10).

**Pinning.** Each step ran in its own process, one process at a time, pinned to two physical cores (`sched_setaffinity({4, 6})` before cv2/numpy are imported; cv2 then reports 2 threads) to resemble the 2-vCPU server. One extra unpinned run per step is given for reference. Seconds on the server will differ (other CPU; 892 MiB RAM, so the larger steps swap there); the shares are the transferable part.

**Three instruments.**

1. *Unprofiled runs* (3–4 per step): wall clock, CPU time, RSS, and inclusive wall timers wrapped around a few functions.
2. *cProfile*, one run per step: the `tottime` grouping the brief asked for (§4, §5).
3. *py-spy 0.4.4* `record --native --idle` at 10 Hz on the main thread, 4 runs pooled per step: merged Python + C/C++ stacks, so each sample says whether the process was in an element loop of a library, in a library's per-call set-up code, or in the interpreter (§2).

**Why cProfile alone does not answer "how much is already native".** Two measured effects:

- *Blind spots.* cProfile records calls of Python functions and of builtin C functions. It does not see NumPy operators and indexing (`a + b`, `a[mask]`, `a > 0`), ufunc objects (`np.maximum`, `np.sqrt`, `np.hypot`), extension-class constructors (`cKDTree(...)`, `csr_matrix(...)`) or ctypes calls; their time lands in the `tottime` of the calling `dirmap` function. Group (b) is therefore an upper bound on interpreter work, and a loose one where the code is vectorised: the cold graph build is 21–24 % (b) by cProfile and 0.0 % `dirmap` bytecode when sampled.
- *Overhead.* cProfile costs roughly 4–7 µs per recorded call on this machine (recognition makes 3.8 and 6.3 million of them). Call-dense code is inflated, compiled calls are not: recognition runs 1.4–1.8× slower under it, and `graph.expand_route` goes from 0.19 s to 1.98 s on szu-3. Seconds in §4/§5 are profiled seconds; do not add them to unprofiled wall times.

**Why 10 Hz for py-spy.** With `--native` every sample stops the process for about 5–7 ms. At the default 100 Hz that made recognition about 2.5× slower and distorted the shares (Python-driven 38 % instead of 16 %, tesseract wait 9 % instead of 25 %); those runs were discarded (the `*@100Hz` entries in `out/analysis.json` are kept only as a record). At 10 Hz the sampled runs take the same time as the unprofiled ones, and the shares agree with exact wall timers taken in the same runs (§3).

**How to read the splits.** The samples fall into three kinds of time, kept apart in §2:

1. *Library algorithms* — OpenCV, tesseract (child process), zlib, CP-SAT, the C++ Dijkstra kernel, SciPy.
2. *NumPy element loops* — compiled loops executing array expressions written in `dirmap` (masks, look-ups, fancy indexing over whole images or edge lists).
3. *Python-driven* — interpreter bytecode in `dirmap/*.py`, bytecode in numpy/scipy/stdlib `.py` wrappers, and numpy's per-call machinery (argument parsing, dtype and loop resolution, iterator set-up, array allocation). The last item is compiled code; it is counted here because its cost is per call and it dominates where Python loops handle small arrays one call at a time. It is identified by symbol name, a heuristic: allocation and release of large temporaries is also booked there.

## 1. Headline table

- **wall** — median of the unprofiled runs pinned to two physical cores, [min–max], n runs; **16 thr** — one unprofiled run on all 16 hardware threads.
- **CPU** — user+system seconds of the process, + of its children (tesseract).
- **peak RSS** — `resource.getrusage(RUSAGE_SELF).ru_maxrss` of the Python process, high-water mark reset when the measured call starts; largest of the runs. Whole process (interpreter and imported libraries are ≈ 156 MiB of it), not an increment. Tesseract children are separate processes, see §6.
- **cProfile** — share of profiled `tottime`: **(a)** builtin/C functions of compiled libraries and site-packages code, **(b)** functions in `dirmap/*.py`, (c) interpreter builtins (`len`, `list.append`, `sorted` …) and stdlib `.py`. This is the split the brief asked for; under its two-way rule the builtin part of (c) would be added to (a), (b) stays as shown.
- **py-spy** — share of main-thread wall samples: **compiled bulk** (element loops of cv2/numpy/scipy, zlib, CP-SAT, the C++ kernel, waiting for tesseract, I/O) versus **Python-driven** = `dirmap` bytecode + bytecode of numpy/scipy/stdlib `.py` wrappers + numpy per-call machinery. See §0 for why both splits are given.

| step | map | wall s (2 cores) | wall s (16 thr) | CPU s | peak RSS MiB | cProfile `tottime`: (a) compiled / **(b) dirmap .py** / (c) other | py-spy wall: compiled bulk / **Python-driven** (= dirmap bytecode + wrapper .py + numpy per-call) |
|---|---|---|---|---|---|---|---|
| 1 | szu-3 | **30.8** [29.1–32.5], n=4 | 30.0 | 27.6 + 7.7 | **608** | 69% / **25%** / 6% | 83% / **16%** (= 2.0% + 3.8% + 10.3%), n=1368 |
| 2a | szu-3 | **14.2** [14.0–15.0], n=3 | 15.1 | 14.8 | **663** | 78% / **21%** / 1% | 98% / **2%** (= 0.0% + 0.6% + 1.1%), n=530 |
| 2b | szu-3 | **1.8** [1.7–1.9], n=3 | 1.7 | 1.9 | **453** | 72% / **19%** / 9% | 84% / **16%** (= 0.0% + 12.7% + 3.2%), n=63 |
| 3a | szu-3 | **6.9** [6.2–7.0], n=3 | 6.9 | 7.1 | **709** | 53% / **43%** / 4% | 94% / **6%** (= 0.4% + 1.3% + 4.3%), n=234 |
| 3b | szu-3 | **5.2** [4.9–7.4], n=3 | 5.6 | 5.3 | **709** | 45% / **51%** / 4% | 95% / **5%** (= 0.0% + 4.1% + 0.6%), n=169 |
| 4 | szu-3 | **4.6** [4.6–4.6], n=3 | 4.6 | 8.4 | **572** | 81% / **9%** / 11% | 85% / **15%** (= 5.2% + 6.3% + 3.7%), n=191 |
| 1 | upload-f4fd… | **62.3** [50.0–66.4], n=4 | 43.0 | 55.1 + 18.5 | **1084** | 64% / **28%** / 8% | 86% / **13%** (= 1.9% + 2.7% + 8.9%), n=2516 |
| 2a | upload-f4fd… | **25.6** [23.3–25.7], n=3 | 25.0 | 26.1 | **1159** | 75% / **24%** / 1% | 98% / **2%** (= 0.0% + 0.7% + 1.7%), n=1011 |
| 2b | upload-f4fd… | **3.8** [3.6–4.0], n=3 | 4.0 | 4.0 | **758** | 73% / **20%** / 7% | 90% / **10%** (= 0.0% + 8.6% + 1.7%), n=174 |
| 3a | upload-f4fd… | **13.0** [13.0–14.9], n=3 | 13.1 | 13.3 | **1252** | 55% / **42%** / 3% | 94% / **6%** (= 0.2% + 3.2% + 2.2%), n=538 |
| 3b | upload-f4fd… | **10.2** [9.6–10.5], n=3 | 10.2 | 10.2 | **1247** | 51% / **45%** / 4% | 94% / **6%** (= 0.0% + 3.5% + 2.0%), n=397 |
| 4 | upload-f4fd… | **4.7** [4.7–5.2], n=3 | 4.7 | 8.5 | **1009** | 84% / **5%** / 11% | 89% / **11%** (= 0.5% + 5.9% + 4.3%), n=186 |

Steps: **1** Recognition: `vision.analyze(image, labeler=ocr.label_controls)`; **2a** Graph build from stored terrain, cold (graph cache entry deleted); **2b** Graph load, warm disk cache (`GRAPH_CACHE.clear()` / fresh process); **3a** Legend variant `green` forbidden; base graph from disk cache, legend classes computed from the image; **3b** Legend variant again; legend classes from disk cache; **4** `service.plan_course` (16 controls, 4 teams × 5, `split_coverage`, 5 s limit; graph already in memory).

## 2. What the wall time is spent in (py-spy `--native --idle`, 10 Hz, runs pooled)

Share of main-thread wall samples; the innermost frame that is not libc/libm/libstdc++ decides the column. Left block = compiled bulk work, right block = Python-driven.

- **numpy loops** — array arithmetic, comparison, indexing, casting, sorting over whole arrays. Largely reached through operators inside `dirmap` function bodies, which cProfile cannot see and bills to the `dirmap` function.
- **numpy per-call** — numpy C code outside element loops: argument parsing, dtype/loop resolution, iterator set-up, array allocation and release (classified by symbol name). Compiled, but paid once per call; it is large where Python loops handle small arrays.
- **wrapper .py** — bytecode inside numpy/scipy/stdlib Python files (`np.mean`, `np.r_`, `np.linalg.norm`, `scipy.sparse` indexing, `zipfile`).
- **dirmap bytecode** — the interpreter executing `dirmap/*.py` itself (loops, list/dict/set work).

| step | map | samples / runs | cv2 | numpy loops | scipy | CP-SAT | C++ kernel | zlib | tesseract wait | I/O, other C | Σ compiled bulk | numpy per-call | wrapper .py | dirmap bytecode | Σ Python-driven |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | szu-3 | 1368 / 4 | 33.8% | 24.0% | 0.0% | 0.0% | 0.0% | 0.4% | 25.4% | 0.0% | **83.5%** | 10.3% | 3.8% | 2.0% | **16.2%** |
| 2a | szu-3 | 530 / 4 | 0.4% | 38.9% | 3.0% | 0.0% | 0.0% | 55.8% | 0.0% | 0.2% | **98.3%** | 1.1% | 0.6% | 0.0% | **1.7%** |
| 2b | szu-3 | 63 / 4 | 3.2% | 15.9% | 25.4% | 0.0% | 0.0% | 39.7% | 0.0% | 0.0% | **84.1%** | 3.2% | 12.7% | 0.0% | **15.9%** |
| 3a | szu-3 | 234 / 4 | 5.6% | 55.1% | 6.0% | 0.0% | 0.0% | 27.4% | 0.0% | 0.0% | **94.0%** | 4.3% | 1.3% | 0.4% | **6.0%** |
| 3b | szu-3 | 169 / 4 | 0.0% | 55.0% | 10.1% | 0.0% | 0.0% | 30.2% | 0.0% | 0.0% | **95.3%** | 0.6% | 4.1% | 0.0% | **4.7%** |
| 4 | szu-3 | 191 / 4 | 6.3% | 3.1% | 2.1% | 39.8% | 33.5% | 0.0% | 0.0% | 0.0% | **84.8%** | 3.7% | 6.3% | 5.2% | **15.2%** |
| 1 | upload-f4fd… | 2516 / 4 | 42.2% | 20.6% | 0.0% | 0.0% | 0.0% | 0.2% | 23.5% | 0.0% | **86.5%** | 8.9% | 2.7% | 1.9% | **13.5%** |
| 2a | upload-f4fd… | 1011 / 4 | 0.6% | 39.4% | 3.6% | 0.0% | 0.0% | 54.0% | 0.0% | 0.1% | **97.6%** | 1.7% | 0.7% | 0.0% | **2.4%** |
| 2b | upload-f4fd… | 174 / 4 | 0.6% | 10.3% | 16.7% | 0.0% | 0.0% | 62.1% | 0.0% | 0.0% | **89.7%** | 1.7% | 8.6% | 0.0% | **10.3%** |
| 3a | upload-f4fd… | 538 / 4 | 8.0% | 53.0% | 9.1% | 0.0% | 0.0% | 24.2% | 0.0% | 0.2% | **94.4%** | 2.2% | 3.2% | 0.2% | **5.6%** |
| 3b | upload-f4fd… | 397 / 4 | 0.8% | 53.4% | 12.8% | 0.0% | 0.0% | 27.2% | 0.0% | 0.3% | **94.5%** | 2.0% | 3.5% | 0.0% | **5.5%** |
| 4 | upload-f4fd… | 186 / 4 | 13.4% | 4.3% | 0.5% | 0.0% | 71.0% | 0.0% | 0.0% | 0.0% | **89.2%** | 4.3% | 5.9% | 0.5% | **10.8%** |

The same samples as three kinds of time (see §0):

| step | map | library algorithms (cv2, tesseract, zlib, CP-SAT, C++ kernel, scipy, I/O) | NumPy element loops | Python-driven | of which `dirmap` bytecode |
|---|---|---|---|---|---|
| 1 | szu-3 | 60% | 24% | 16% | 2.0% |
| 2a | szu-3 | 59% | 39% | 2% | 0.0% |
| 2b | szu-3 | 68% | 16% | 16% | 0.0% |
| 3a | szu-3 | 39% | 55% | 6% | 0.4% |
| 3b | szu-3 | 40% | 55% | 5% | 0.0% |
| 4 | szu-3 | 82% | 3% | 15% | 5.2% |
| 1 | upload-f4fd… | 66% | 21% | 13% | 1.9% |
| 2a | upload-f4fd… | 58% | 39% | 2% | 0.0% |
| 2b | upload-f4fd… | 79% | 10% | 10% | 0.0% |
| 3a | upload-f4fd… | 41% | 53% | 6% | 0.2% |
| 3b | upload-f4fd… | 41% | 53% | 6% | 0.0% |
| 4 | upload-f4fd… | 85% | 4% | 11% | 0.5% |

Arithmetic only: if a share p vanished and nothing else changed, a step would take (1 − p) of its present time. The table does not say how much faster the remaining compiled loops could be made.

95 % sampling error of a share p with n samples is ≈ ±2·√(p(1−p)/n): ±3 points at n≈600 for p=20 %, ±6 points at n≈180, ±12 points for the short warm graph load.

## 3. Cross-check of the sampler against exact wall timers

The timers are `perf_counter` wrappers around the named functions; they are exact for the block they cover. For recognition, three extra sampled runs carried the timers, so sampler and timer see the same run. For graph and planning the timers come from the unprofiled runs (median) and the samples from the pooled sampling runs.

| step | map | block | wall timer | timer share of wall | py-spy share of samples | runs |
|---|---|---|---|---|---|---|
| 1 | szu-3 | all `cv2.*` calls made by `dirmap` | 15.0 s | 39.6% | 38.5% | 2, sampled and timed in the same run |
| 1 | szu-3 | — of which `cv2.HoughLinesP` (2 calls) | 7.5 s | 19.9% | 21.6% (samples under `north_guides`) | 2, sampled and timed in the same run |
| 1 | szu-3 | tesseract subprocess wait (`subprocess.run`) | 7.8 s | 20.6% | 20.5% | 2, sampled and timed in the same run |
| 1 | szu-3 | everything else (NumPy + Python) | 15.1 s | 39.9% | 41.0% | 2, sampled and timed in the same run |
| 2a | szu-3 | `graph_cache.write` (npz compression) | 7.7 s | 53.8% | 54.5% (samples under `write`) | 3, separate runs |
| 4 | szu-3 | C++ Dijkstra kernel call | 1.76 s | 38.3% | 33.5% | 3, separate runs |
| 4 | szu-3 | CP-SAT (`exact.optimize`) | 1.86 s | 40.4% | 39.8% | 3, separate runs |
| 1 | upload-f4fd… | all `cv2.*` calls made by `dirmap` | 23.9 s | 40.0% | 43.6% | 1, sampled and timed in the same run |
| 1 | upload-f4fd… | — of which `cv2.HoughLinesP` (2 calls) | 7.8 s | 13.0% | 15.7% (samples under `north_guides`) | 1, sampled and timed in the same run |
| 1 | upload-f4fd… | tesseract subprocess wait (`subprocess.run`) | 14.3 s | 24.0% | 22.7% | 1, sampled and timed in the same run |
| 1 | upload-f4fd… | everything else (NumPy + Python) | 21.4 s | 36.0% | 33.8% | 1, sampled and timed in the same run |
| 2a | upload-f4fd… | `graph_cache.write` (npz compression) | 12.7 s | 49.8% | 51.7% (samples under `write`) | 3, separate runs |
| 4 | upload-f4fd… | C++ Dijkstra kernel call | 3.40 s | 71.9% | 71.0% | 3, separate runs |
| 4 | upload-f4fd… | CP-SAT (`exact.optimize`) | 0.00 s | 0.0% | 0.0% | 3, separate runs |

Reading. Where sampler and timers come from the same run (recognition) they agree within 1–4 points, which is the sampling error at these sample counts. Where they come from separate runs the difference also contains run-to-run change, and that is not small for memory-bound C calls: the two `cv2.HoughLinesP` calls of szu-3 took 5.1–5.2 s in two unprofiled runs and 7.4–9.1 s in five others (same input, same code), and one identical call repeated in a stand-alone script ranged from 3.7 to 6.0 s. The call does random access over a multi-megabyte accumulator and reacts to whatever else the machine is doing; from about 14:15 other sessions were running a browser-test server, pytest and another profiling script on the same laptop (load average 8–9). The cv2 share of recognition therefore moves between about 34 % and 40 % (szu-3) from one set of runs to the next. The Python-driven share was stable across independent sets of runs: 16.2 % and 16.6 % for szu-3 (n = 1368 and 795), 13.5 % and 12.5 % for the large sheet (n = 2516 and 631).


## 4. cProfile `tottime` by category (seconds; one profiled run per step and map)

(a) = the columns cv2 … site-pkgs .py; (b) = **dirmap .py**; (c) = interp builtins + stdlib .py. `kernel` is the `tottime` of `native.shortest_paths`: the C++ kernel is entered through ctypes, which cProfile does not record as a call. `subprocess` is `select.poll`/`waitpid` while tesseract runs. `tiny C calls` = the part of the cv2/numpy/scipy C time and of the site-packages `.py` time in functions averaging under 20 µs per call. `calls` = `dirmap` Python function calls / calls of builtin and C functions during the step.

| step | map | profiled wall s (× unprofiled) | cv2 | numpy C | scipy C | ortools | kernel | zlib | subprocess | I/O | site-pkgs .py | **dirmap .py** | interp builtins | stdlib .py | tiny C calls | calls: dirmap / C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | szu-3 | 55.7 (1.8×) | 15.28 | 3.81 | 0.00 | 0.00 | 0.00 | 0.00 | 8.88 | 0.02 | 10.31 | **13.91** | 3.42 | 0.04 | 9.34 | 179,816 / 2,339,357 |
| 2a | szu-3 | 12.9 (0.9×) | 0.03 | 1.98 | 0.05 | 0.00 | 0.00 | 7.69 | 0.00 | 0.08 | 0.30 | **2.67** | 0.06 | 0.06 | 0.15 | 987 / 43,297 |
| 2b | szu-3 | 2.0 (1.0×) | 0.03 | 0.08 | 0.05 | 0.00 | 0.00 | 1.01 | 0.00 | 0.03 | 0.21 | **0.39** | 0.06 | 0.12 | 0.08 | 951 / 37,362 |
| 3a | szu-3 | 8.0 (1.2×) | 0.62 | 1.22 | 0.25 | 0.00 | 0.00 | 1.59 | 0.00 | 0.04 | 0.52 | **3.48** | 0.12 | 0.16 | 0.22 | 1,228 / 66,982 |
| 3b | szu-3 | 7.2 (1.3×) | 0.04 | 1.24 | 0.18 | 0.00 | 0.00 | 1.29 | 0.00 | 0.04 | 0.47 | **3.67** | 0.10 | 0.17 | 0.20 | 1,127 / 58,591 |
| 4 | szu-3 | 6.4 (1.4×) | 0.33 | 0.29 | 0.10 | 1.01 | 1.94 | 0.00 | 0.00 | 0.01 | 1.53 | **0.56** | 0.59 | 0.08 | 1.28 | 19,732 / 361,882 |
| 1 | upload-f4fd… | 85.3 (1.4×) | 21.56 | 4.90 | 0.00 | 0.00 | 0.00 | 0.00 | 15.22 | 0.04 | 12.99 | **23.56** | 6.91 | 0.06 | 11.11 | 734,933 / 4,025,125 |
| 2a | upload-f4fd… | 25.4 (1.0×) | 0.09 | 4.72 | 0.14 | 0.00 | 0.00 | 13.33 | 0.00 | 0.18 | 0.61 | **6.09** | 0.11 | 0.10 | 0.28 | 1,715 / 82,156 |
| 2b | upload-f4fd… | 4.2 (1.0×) | 0.08 | 0.16 | 0.11 | 0.00 | 0.00 | 2.31 | 0.00 | 0.06 | 0.34 | **0.83** | 0.11 | 0.20 | 0.17 | 1,675 / 70,704 |
| 3a | upload-f4fd… | 14.2 (1.1×) | 0.96 | 2.17 | 0.26 | 0.00 | 0.00 | 3.63 | 0.00 | 0.08 | 0.72 | **5.94** | 0.18 | 0.29 | 0.29 | 1,985 / 111,015 |
| 3b | upload-f4fd… | 10.4 (0.9×) | 0.07 | 1.81 | 0.23 | 0.00 | 0.00 | 2.58 | 0.00 | 0.07 | 0.58 | **4.69** | 0.15 | 0.24 | 0.28 | 1,884 / 95,311 |
| 4 | upload-f4fd… | 7.5 (1.6×) | 0.68 | 0.32 | 0.13 | 0.00 | 3.11 | 0.00 | 0.00 | 0.01 | 2.06 | **0.41** | 0.71 | 0.09 | 1.66 | 9,297 / 463,898 |

## 5. Per step: phase timers and the top 10 `dirmap/` functions by cProfile `tottime`

`tottime` and `% of Σ` are cProfile, as requested. The two py-spy columns re-measure the same function without cProfile's blind spot: of all wall samples of the step whose innermost `dirmap` frame is this function, **Python-driven** = bytecode (its own and that of numpy/stdlib wrappers it calls) + numpy per-call machinery; **bulk** = element loops of numpy/cv2/scipy/zlib reached from it. A large `tottime` with a small Python-driven share is vectorised NumPy, not interpreter work. Functions are named `file:first line` in commit 17ac626.

### Map szu-3 (2555×2585 px, 6.6 MP)

#### 1 — Recognition: `vision.analyze(image, labeler=ocr.label_controls)`

- image decode + scale, outside the measured call: 0.09 s; RSS before the call 177 MiB
- result: 17 controls; OCR {"available": true, "recognized": 16, "preserved": 0, "method": "tesseract_global_and_digit_crops"}
- two further unprofiled runs with a wall timer around every `cv2` call, taken while other sessions were running test suites on the machine (load average 8–9): wall 39.7 / 38.9 s, of which all cv2 calls 16.7 / 16.4 s (`HoughLinesP` 9.1 / 8.7 s), tesseract 8.0 / 7.4 s
- inclusive wall timers, unprofiled (median): `subprocess.run (tesseract)` 7.33 s, `cv2.HoughLinesP` 5.12 s, `cv2.HoughCircles` 1.62 s

| # | function | calls | tottime s | % of Σ tottime | py-spy Python-driven, % of wall | py-spy bulk, % of wall | what the body is |
|---|---|---|---|---|---|---|---|
| 1 | `continue_barriers` (overprint.py:59) | 1 | 2.07 | 3.7% | 1.2% | 6.4% | 12 angles × 2 directions × gap offsets; each pass indexes all hidden pixels (NumPy bulk) |
| 2 | `refine_circle` (vision.py:375) | 17 | 1.78 | 3.2% | 4.5% | 0.7% | Python loop over 360 rays × ≤ 4 rounds per control; `np.diff`, `np.r_`, `np.mean` on ≈ 20-element rows |
| 3 | `ring_candidates` (vision.py:466) | 2 | 1.65 | 3.0% | 4.7% | 7.9% | Python loop over every Hough circle candidate; 120-point ring sampling on small arrays |
| 4 | `thin` (network_registration.py:128) | 1 | 1.49 | 2.7% | 0.1% | 7.7% | ≤ 120 passes of `cv2.filter2D` + look-up-table indexing over the whole image |
| 5 | `detect_stairs` (stairs.py:62) | 1 | 1.36 | 2.4% | 2.7% | 1.7% | Python loop over every connected component (thousands), a dozen small NumPy/cv2 calls each |
| 6 | `continue_roof_boundaries` (overprint.py:110) | 1 | 1.07 | 1.9% | 0.3% | 2.1% | 24 angles × 2 × offsets; NumPy bulk per pass |
| 7 | `trace_lines` (contours.py:14) | 1 | 0.55 | 1.0% | 0.1% | 0.1% | pixel-graph walk in pure Python (list/set work per skeleton pixel) |
| 8 | `lower_level_hatching` (hatching.py:36) | 1 | 0.54 | 1.0% | 0.0% | 2.3% | loops over offsets/periods with whole-image operations, then a per-component loop |
| 9 | `<lambda>` (contours.py:33) | 79,800 | 0.48 | 0.9% | 0.0% | 0.0% | edge key computed once per skeleton pixel pair |
| 10 | `colour_masks` (vision.py:31) | 2 | 0.46 | 0.8% | 0.1% | 1.8% | whole-image channel arithmetic and thresholds (NumPy bulk + cv2) |

Largest compiled entries (cProfile): `method 'poll' of 'select.poll'` 8.88 s ×61; `HoughLinesP` 7.87 s ×2; `HoughCircles` 1.59 s ×2; `filter2D` 1.45 s ×42; `method 'reduce' of 'numpy.ufunc'` 1.00 s ×109,357; `distanceTransform` 0.98 s ×91.

Ranked by Python-driven share of wall (py-spy) instead: `ring_candidates` (vision.py:466) 4.7%; `refine_circle` (vision.py:375) 4.5%; `detect_stairs` (stairs.py:62) 2.7%; `continue_barriers` (overprint.py:59) 1.2%.

Stage view, cumulative cProfile time of the largest `dirmap` functions (profiled seconds, overlapping): `detect_controls` 18.4; `accept_rings` 10.9; `refine_circle` 10.9; `label_controls` 9.2; `recognize` 9.1; `number_words` 9.1; `water_obstacles` 8.1; `north_guides` 8.0; `ring_candidates` 6.7; `extract` 5.3; `detect_stairs` 4.3; `registration_features` 4.1; `region_features` 3.9; `restore` 3.2.

#### 2a — Graph build from stored terrain, cold (graph cache entry deleted)

- graph: 456,769 nodes, 3,987,418 stored edges, 6,926 components; cache file 27.97 MiB (compressed npz)
- RSS before the call 156 MiB, after 604 MiB
- inclusive wall timers, unprofiled (median): `graph_cache.write` 7.71 s, `layers.build` 5.91 s, `service.sheet_registration` 0.14 s

| # | function | calls | tottime s | % of Σ tottime | py-spy Python-driven, % of wall | py-spy bulk, % of wall | what the body is |
|---|---|---|---|---|---|---|---|
| 1 | `_uniform_shortcuts` (graph.py:331) | 1 | 1.13 | 8.7% | 0.4% | 11.5% | loop over cell sizes × 4 directions; every pass is whole-array NumPy indexing |
| 2 | `_quadtree_graph` (graph.py:384) | 1 | 0.66 | 5.1% | 0.0% | 15.7% | `while size` over quadtree levels; whole-array NumPy per level |
| 3 | `__post_init__` (graph.py:59) | 1 | 0.27 | 2.1% | 0.0% | 2.8% | `cKDTree(...)` + `connected_components` — SciPy constructors, which cProfile bills to the caller |
| 4 | `_locate` (geometry.py:191) | 1 | 0.19 | 1.5% | 0.4% | 2.3% | point-in-triangle lookup, vectorised per bucket with short Python loops over triangles |
| 5 | `forward` (geometry.py:138) | 2 | 0.18 | 1.4% | 0.2% | 3.2% | vectorised piecewise-affine transform |
| 6 | `_symmetric_csr` (graph.py:310) | 1 | 0.08 | 0.7% | 0.0% | 4.0% | argsort + CSR assembly, vectorised |
| 7 | `matrix` (graph.py:326) | 2 | 0.06 | 0.5% | 0.0% | 0.6% | CSR matrix constructor |
| 8 | `sheet_registration` (service.py:604) | 1 | 0.05 | 0.4% | 0.0% | 0.8% | cv2 morphology/resize over the full sheet, `|=` over the masks |
| 9 | `__init__` (geometry.py:91) | 1 | 0.02 | 0.2% | 0.2% | 0.6% | Delaunay + affine set-up |
| 10 | `affine_points` (geometry.py:63) | 5 | 0.01 | 0.1% | 0.0% | 0.0% | vectorised |

Largest compiled entries (cProfile): `method 'compress' of 'zlib.Compress'` 7.30 s ×26; `method 'reduce' of 'numpy.ufunc'` 1.22 s ×2,028; `method 'argsort' of 'numpy.ndarray'` 0.29 s ×3; `method 'decompress' of 'zlib.Decompress'` 0.26 s ×372.

#### 2b — Graph load, warm disk cache (`GRAPH_CACHE.clear()` / fresh process)

- graph: 456,769 nodes, 3,987,418 stored edges, 6,926 components; cache file 27.97 MiB (compressed npz)
- RSS before the call 156 MiB, after 409 MiB
- inclusive wall timers, unprofiled (median): `graph_cache.read` 1.43 s, `service.sheet_registration` 0.13 s

| # | function | calls | tottime s | % of Σ tottime | py-spy Python-driven, % of wall | py-spy bulk, % of wall | what the body is |
|---|---|---|---|---|---|---|---|
| 1 | `__post_init__` (graph.py:59) | 1 | 0.29 | 14.6% | 0.0% | 30.2% | `cKDTree(...)` + `connected_components` — SciPy constructors, which cProfile bills to the caller |
| 2 | `sheet_registration` (service.py:604) | 1 | 0.06 | 3.0% | 0.0% | 6.3% | cv2 morphology/resize over the full sheet, `|=` over the masks |
| 3 | `__init__` (geometry.py:91) | 1 | 0.03 | 1.3% | 1.6% | 0.0% | Delaunay + affine set-up |
| 4 | `<genexpr>` (geometry.py:287) | 868 | 0.01 | 0.3% | 0.0% | 0.0% | generator over a few hundred items |
| 5 | `for_display` (geometry.py:276) | 1 | 0.00 | 0.0% | 0.0% | 0.0% | glue |
| 6 | `load_base_graph` (service.py:680) | 1 | 0.00 | 0.0% | 3.2% | 7.9% | glue |
| 7 | `read` (graph_cache.py:31) | 1 | 0.00 | 0.0% | 6.3% | 39.7% | np.load + CSR constructors |
| 8 | `snapshot` (travel.py:44) | 1 | 0.00 | 0.0% | 0.0% | 0.0% | glue |
| 9 | `key` (graph_cache.py:21) | 1 | 0.00 | 0.0% | 0.0% | 0.0% | SHA-256 over the terrain file |
| 10 | `affine_points` (geometry.py:63) | 2 | 0.00 | 0.0% | 0.0% | 0.0% | vectorised |

Largest compiled entries (cProfile): `method 'decompress' of 'zlib.Decompress'` 0.88 s ×986; `zlib.crc32` 0.13 s ×1,034; `scipy.sparse._sparsetools.csr_tocsc` 0.05 s ×1; `method 'reduce' of 'numpy.ufunc'` 0.05 s ×37.

Ranked by Python-driven share of wall (py-spy) instead: `read` (graph_cache.py:31) 6.3%; `read_json` (store.py:148) 4.8%; `load_base_graph` (service.py:680) 3.2%; `Registration.__init__` (geometry.py:91) 1.6%.

#### 3a — Legend variant `green` forbidden; base graph from disk cache, legend classes computed from the image

- graph: 456,769 nodes, 3,486,450 stored edges, 61,470 components
- RSS before the call 156 MiB, after 678 MiB
- inclusive wall timers, unprofiled (median): `legend.apply` 3.34 s, `service.load_base_graph` 1.91 s, `service.ground_legend` 1.46 s, `service.sheet_legend` 1.34 s, `legend.classify` 0.54 s, `legend.swatches` 0.09 s, `service.read_image` 0.09 s, `legend.ground_classes` 0.02 s

| # | function | calls | tottime s | % of Σ tottime | py-spy Python-driven, % of wall | py-spy bulk, % of wall | what the body is |
|---|---|---|---|---|---|---|---|
| 1 | `_edge_changes` (legend.py:247) | 1 | 2.17 | 27.1% | 2.6% | 33.3% | loop over a few hundred edge shapes; fancy indexing over all edges of a shape per pass |
| 2 | `apply` (legend.py:314) | 1 | 0.42 | 5.2% | 0.0% | 8.5% | whole-array look-ups, CSR rebuild |
| 3 | `__post_init__` (graph.py:59) | 1 | 0.32 | 3.9% | 0.0% | 7.3% | `cKDTree(...)` + `connected_components` — SciPy constructors, which cProfile bills to the caller |
| 4 | `classify` (legend.py:49) | 1 | 0.12 | 1.5% | 0.0% | 1.7% | cv2 colour conversion + whole-image masks |
| 5 | `mask` (legend.py:63) | 4 | 0.11 | 1.4% | 0.0% | 0.4% | `> 0` over a full-sheet mask |
| 6 | `absorb_strokes` (legend.py:106) | 1 | 0.10 | 1.3% | 0.0% | 6.4% | cv2 morphology + whole-image indexing |
| 7 | `sheet_registration` (service.py:604) | 1 | 0.06 | 0.7% | 0.0% | 2.1% | cv2 morphology/resize over the full sheet, `|=` over the masks |
| 8 | `__init__` (geometry.py:91) | 1 | 0.04 | 0.5% | 0.0% | 0.4% | Delaunay + affine set-up |
| 9 | `_get_graph` (service.py:657) | 1 | 0.04 | 0.4% | 0.4% | 0.0% | glue |
| 10 | `swatches` (legend.py:123) | 1 | 0.04 | 0.4% | 0.0% | 0.4% | sampled colour medians |

Largest compiled entries (cProfile): `method 'decompress' of 'zlib.Decompress'` 1.20 s ×1,460; `method 'reduce' of 'numpy.ufunc'` 0.54 s ×677; `scipy.sparse._sparsetools.csr_tocsc` 0.24 s ×2; `imdecode` 0.23 s ×1; `method 'searchsorted' of 'numpy.ndarray'` 0.22 s ×1; `zlib.crc32` 0.20 s ×1,554; `method 'argsort' of 'numpy.ndarray'` 0.20 s ×69; `method 'compress' of 'zlib.Compress'` 0.18 s ×4.

Ranked by Python-driven share of wall (py-spy) instead: `_edge_changes` (legend.py:247) 2.6%; `segment_profile` (legend.py:211) 1.3%.

#### 3b — Legend variant again; legend classes from disk cache

- graph: 456,769 nodes, 3,486,450 stored edges, 61,470 components
- RSS before the call 156 MiB, after 678 MiB
- inclusive wall timers, unprofiled (median): `legend.apply` 3.59 s, `service.load_base_graph` 1.75 s, `service.ground_legend` 0.12 s, `service.sheet_legend` 0.03 s, `legend.ground_classes` 0.03 s

| # | function | calls | tottime s | % of Σ tottime | py-spy Python-driven, % of wall | py-spy bulk, % of wall | what the body is |
|---|---|---|---|---|---|---|---|
| 1 | `_edge_changes` (legend.py:247) | 1 | 2.72 | 37.7% | 0.6% | 40.2% | loop over a few hundred edge shapes; fancy indexing over all edges of a shape per pass |
| 2 | `apply` (legend.py:314) | 1 | 0.50 | 6.9% | 0.0% | 13.0% | whole-array look-ups, CSR rebuild |
| 3 | `__post_init__` (graph.py:59) | 1 | 0.29 | 4.0% | 0.0% | 8.9% | `cKDTree(...)` + `connected_components` — SciPy constructors, which cProfile bills to the caller |
| 4 | `sheet_registration` (service.py:604) | 1 | 0.06 | 0.9% | 0.0% | 0.6% | cv2 morphology/resize over the full sheet, `|=` over the masks |
| 5 | `ground_classes` (legend.py:137) | 1 | 0.03 | 0.4% | 0.0% | 0.0% | whole-image look-up |
| 6 | `__init__` (geometry.py:91) | 1 | 0.03 | 0.4% | 0.0% | 0.0% | Delaunay + affine set-up |
| 7 | `segment_profile` (legend.py:211) | 68 | 0.02 | 0.3% | 1.2% | 0.0% | tiny arrays per call |
| 8 | `segment_pixels` (graph.py:18) | 68 | 0.02 | 0.2% | 0.6% | 0.0% | tiny arrays per call (`np.unique`, `np.arange`, `np.isclose` on < 100 elements): per-call cost only |
| 9 | `<genexpr>` (geometry.py:287) | 868 | 0.01 | 0.1% | 0.0% | 0.0% | generator over a few hundred items |
| 10 | `for_display` (geometry.py:276) | 1 | 0.00 | 0.0% | 0.0% | 0.0% | glue |

Largest compiled entries (cProfile): `method 'decompress' of 'zlib.Decompress'` 1.10 s ×1,116; `method 'reduce' of 'numpy.ufunc'` 0.42 s ×657; `method 'searchsorted' of 'numpy.ndarray'` 0.32 s ×1; `method 'argsort' of 'numpy.ndarray'` 0.21 s ×69; `zlib.crc32` 0.19 s ×1,184; `scipy.sparse._sparsetools.csr_tocsc` 0.17 s ×2.

Ranked by Python-driven share of wall (py-spy) instead: `load_base_graph` (service.py:680) 1.2%; `read_json` (store.py:148) 1.2%; `segment_profile` (legend.py:211) 1.2%.

#### 4 — `service.plan_course` (16 controls, 4 teams × 5, `split_coverage`, 5 s limit; graph already in memory)

- run: preparation 2.312 s → solver budget 2.038 s; algorithm `cp_sat_circuit_two_stage`, termination TIME_LIMIT, proven optimal: False
- run: preparation 2.459 s → solver budget 1.891 s; algorithm `cp_sat_circuit_two_stage`, termination TIME_LIMIT, proven optimal: False
- run: preparation 2.337 s → solver budget 2.013 s; algorithm `cp_sat_circuit_two_stage`, termination TIME_LIMIT, proven optimal: False
- 16 controls, start = finish = start symbol; status FEASIBLE; 9 of the approach positions chosen automatically; graph preload before the call 1.74 s
- inclusive wall timers, unprofiled (median): `service.plan_matrix` 2.27 s, `service.solve` 2.02 s, `optimizer.optimize_exact` 1.86 s, `RasterGraph.shortest_paths` 1.76 s, `native.shortest_paths` 1.76 s, `service.expand_route` 0.19 s, `optimizer.class_search` 0.17 s, `service.sheet_registration` 0.03 s, `service.get_graph` 0.03 s, `store.atomic_json` 0.03 s, `store.save_state` 0.01 s

| # | function | calls | tottime s | % of Σ tottime | py-spy Python-driven, % of wall | py-spy bulk, % of wall | what the body is |
|---|---|---|---|---|---|---|---|
| 1 | `changes` (route_scores.py:73) | 2,154 | 0.07 | 1.1% | 1.0% | 0.0% | pure-Python move scoring inside the time-boxed local search |
| 2 | `expand_route` (graph.py:634) | 4 | 0.06 | 1.0% | 2.1% | 0.5% | Python loop over path nodes with SciPy sparse scalar indexing (`graph.lengths[u, v]`) |
| 3 | `segment_pixels` (graph.py:18) | 230 | 0.06 | 0.9% | 5.2% | 0.0% | tiny arrays per call (`np.unique`, `np.arange`, `np.isclose` on < 100 elements): per-call cost only |
| 4 | `expand` (graph.py:198) | 40 | 0.05 | 0.8% | 0.0% | 0.0% | Python `while` following the predecessor array node by node |
| 5 | `improve_routes` (route_search.py:116) | 5 | 0.03 | 0.5% | 2.6% | 0.5% | pure-Python 2-opt / relocate / swap, time-boxed |
| 6 | `_components` (access.py:29) | 24 | 0.03 | 0.4% | 0.0% | 7.3% | cv2.connectedComponentsWithStats on a crop |
| 7 | `__init__` (geometry.py:91) | 1 | 0.02 | 0.4% | 0.0% | 0.0% | Delaunay + affine set-up |
| 8 | `release` (access.py:22) | 1 | 0.02 | 0.3% | 0.0% | 0.0% | cache release |
| 9 | `_resolve_symbol` (access.py:441) | 16 | 0.02 | 0.3% | 0.0% | 0.0% | per-control candidate search on small arrays |
| 10 | `_in_feature` (access.py:141) | 360 | 0.02 | 0.3% | 0.0% | 0.0% | small per-call test |

`native.shortest_paths` (ctypes call into the C++ kernel, billed by cProfile to this Python wrapper): 1.94 s = 30.1% of Σ tottime; counted under (a).

Largest compiled entries (cProfile): `ortools.sat.python.cp_model_helper.solve` 1.00 s ×1; `connectedComponentsWithStats` 0.30 s ×11; `builtins.isinstance` 0.13 s ×64,014; `builtins.len` 0.13 s ×65,606; `method 'append' of 'list'` 0.12 s ×60,960.

Ranked by Python-driven share of wall (py-spy) instead: `segment_pixels` (graph.py:18) 5.2%; `improve_routes` (route_search.py:116) 2.6%; `expand_route` (graph.py:634) 2.1%; `RouteScores.changes` (route_scores.py:73) 1.0%.

### Map upload-f4fd82f6605e (3613×4096 px, 14.8 MP)

#### 1 — Recognition: `vision.analyze(image, labeler=ocr.label_controls)`

- image decode + scale, outside the measured call: 0.16 s; RSS before the call 200 MiB
- result: 18 controls; OCR {"available": true, "recognized": 17, "preserved": 0, "method": "tesseract_global_and_digit_crops"}
- two further unprofiled runs with a wall timer around every `cv2` call, taken while other sessions were running test suites on the machine (load average 8–9): wall 77.0 / 64.3 s, of which all cv2 calls 31.2 / 26.9 s (`HoughLinesP` 12.2 / 11.7 s), tesseract 20.2 / 15.9 s
- inclusive wall timers, unprofiled (median): `subprocess.run (tesseract)` 17.39 s, `cv2.HoughLinesP` 9.17 s, `cv2.HoughCircles` 4.80 s

| # | function | calls | tottime s | % of Σ tottime | py-spy Python-driven, % of wall | py-spy bulk, % of wall | what the body is |
|---|---|---|---|---|---|---|---|
| 1 | `ring_candidates` (vision.py:466) | 2 | 2.93 | 3.4% | 5.1% | 9.9% | Python loop over every Hough circle candidate; 120-point ring sampling on small arrays |
| 2 | `trace_lines` (contours.py:14) | 1 | 2.81 | 3.3% | 0.4% | 0.3% | pixel-graph walk in pure Python (list/set work per skeleton pixel) |
| 3 | `thin` (network_registration.py:128) | 1 | 2.62 | 3.1% | 0.0% | 8.5% | ≤ 120 passes of `cv2.filter2D` + look-up-table indexing over the whole image |
| 4 | `<lambda>` (contours.py:33) | 410,117 | 2.38 | 2.8% | 0.2% | 0.0% | edge key computed once per skeleton pixel pair |
| 5 | `colour_masks` (vision.py:31) | 3 | 2.26 | 2.6% | 0.1% | 3.7% | whole-image channel arithmetic and thresholds (NumPy bulk + cv2) |
| 6 | `refine_circle` (vision.py:375) | 18 | 2.02 | 2.4% | 2.7% | 0.2% | Python loop over 360 rays × ≤ 4 rounds per control; `np.diff`, `np.r_`, `np.mean` on ≈ 20-element rows |
| 7 | `continue_barriers` (overprint.py:59) | 1 | 1.42 | 1.7% | 0.8% | 3.4% | 12 angles × 2 directions × gap offsets; each pass indexes all hidden pixels (NumPy bulk) |
| 8 | `lower_level_hatching` (hatching.py:36) | 1 | 0.89 | 1.0% | 0.0% | 2.9% | loops over offsets/periods with whole-image operations, then a per-component loop |
| 9 | `detect_stairs` (stairs.py:62) | 1 | 0.74 | 0.9% | 1.2% | 0.9% | Python loop over every connected component (thousands), a dozen small NumPy/cv2 calls each |
| 10 | `continue_roof_boundaries` (overprint.py:110) | 1 | 0.70 | 0.8% | 0.1% | 2.4% | 24 angles × 2 × offsets; NumPy bulk per pass |

Largest compiled entries (cProfile): `method 'poll' of 'select.poll'` 15.22 s ×121; `HoughLinesP` 7.44 s ×2; `HoughCircles` 3.97 s ×2; `filter2D` 2.20 s ×40; `distanceTransform` 2.01 s ×137; `connectedComponentsWithStats` 1.38 s ×99.

Ranked by Python-driven share of wall (py-spy) instead: `ring_candidates` (vision.py:466) 5.1%; `refine_circle` (vision.py:375) 2.7%; `detect_stairs` (stairs.py:62) 1.2%.

Stage view, cumulative cProfile time of the largest `dirmap` functions (profiled seconds, overlapping): `detect_controls` 26.0; `number_words` 15.5; `extract` 15.4; `ring_candidates` 12.8; `accept_rings` 12.3; `refine_circle` 12.3; `trace_lines` 9.7; `label_photos` 8.1; `water_obstacles` 7.8; `north_guides` 7.7; `label_controls` 7.6; `recognize` 7.5; `thin` 4.8; `registration_features` 4.0.

#### 2a — Graph build from stored terrain, cold (graph cache entry deleted)

- graph: 915,882 nodes, 7,492,612 stored edges, 11,863 components; cache file 63.16 MiB (compressed npz)
- RSS before the call 156 MiB, after 777 MiB
- inclusive wall timers, unprofiled (median): `graph_cache.write` 12.67 s, `layers.build` 11.53 s, `service.sheet_registration` 0.26 s, `graph_cache.key` 0.01 s

| # | function | calls | tottime s | % of Σ tottime | py-spy Python-driven, % of wall | py-spy bulk, % of wall | what the body is |
|---|---|---|---|---|---|---|---|
| 1 | `_uniform_shortcuts` (graph.py:331) | 1 | 2.54 | 10.0% | 0.3% | 6.8% | loop over cell sizes × 4 directions; every pass is whole-array NumPy indexing |
| 2 | `_quadtree_graph` (graph.py:384) | 1 | 1.50 | 5.9% | 0.2% | 18.8% | `while size` over quadtree levels; whole-array NumPy per level |
| 3 | `__post_init__` (graph.py:59) | 1 | 0.62 | 2.4% | 0.0% | 3.4% | `cKDTree(...)` + `connected_components` — SciPy constructors, which cProfile bills to the caller |
| 4 | `_locate` (geometry.py:191) | 2 | 0.45 | 1.8% | 1.0% | 3.9% | point-in-triangle lookup, vectorised per bucket with short Python loops over triangles |
| 5 | `forward` (geometry.py:138) | 2 | 0.32 | 1.3% | 0.0% | 2.0% | vectorised piecewise-affine transform |
| 6 | `_symmetric_csr` (graph.py:310) | 1 | 0.20 | 0.8% | 0.1% | 5.1% | argsort + CSR assembly, vectorised |
| 7 | `matrix` (graph.py:326) | 2 | 0.18 | 0.7% | 0.0% | 0.9% | CSR matrix constructor |
| 8 | `sheet_registration` (service.py:604) | 1 | 0.12 | 0.5% | 0.0% | 0.9% | cv2 morphology/resize over the full sheet, `|=` over the masks |
| 9 | `pieces` (geometry.py:172) | 1 | 0.07 | 0.3% | 0.0% | 0.4% | vectorised |
| 10 | `__init__` (geometry.py:91) | 1 | 0.04 | 0.2% | 0.1% | 0.5% | Delaunay + affine set-up |

Largest compiled entries (cProfile): `method 'compress' of 'zlib.Compress'` 12.40 s ×35; `method 'reduce' of 'numpy.ufunc'` 2.77 s ×4,767; `method 'argsort' of 'numpy.ndarray'` 0.80 s ×5; `method 'decompress' of 'zlib.Decompress'` 0.66 s ×807.

#### 2b — Graph load, warm disk cache (`GRAPH_CACHE.clear()` / fresh process)

- graph: 915,882 nodes, 7,492,612 stored edges, 11,863 components; cache file 63.16 MiB (compressed npz)
- RSS before the call 156 MiB, after 678 MiB
- inclusive wall timers, unprofiled (median): `graph_cache.read` 3.02 s, `service.sheet_registration` 0.28 s, `graph_cache.key` 0.01 s

| # | function | calls | tottime s | % of Σ tottime | py-spy Python-driven, % of wall | py-spy bulk, % of wall | what the body is |
|---|---|---|---|---|---|---|---|
| 1 | `__post_init__` (graph.py:59) | 1 | 0.66 | 15.8% | 0.0% | 19.5% | `cKDTree(...)` + `connected_components` — SciPy constructors, which cProfile bills to the caller |
| 2 | `sheet_registration` (service.py:604) | 1 | 0.11 | 2.7% | 0.0% | 5.2% | cv2 morphology/resize over the full sheet, `|=` over the masks |
| 3 | `__init__` (geometry.py:91) | 1 | 0.04 | 0.9% | 1.1% | 1.1% | Delaunay + affine set-up |
| 4 | `<genexpr>` (geometry.py:287) | 1,549 | 0.01 | 0.3% | 0.6% | 0.0% | generator over a few hundred items |
| 5 | `for_display` (geometry.py:276) | 1 | 0.00 | 0.0% | 0.0% | 0.0% | glue |
| 6 | `load_base_graph` (service.py:680) | 1 | 0.00 | 0.0% | 0.6% | 25.9% | glue |
| 7 | `read` (graph_cache.py:31) | 1 | 0.00 | 0.0% | 6.3% | 37.9% | np.load + CSR constructors |
| 8 | `affine_points` (geometry.py:63) | 2 | 0.00 | 0.0% | 0.0% | 0.0% | vectorised |
| 9 | `snapshot` (travel.py:44) | 1 | 0.00 | 0.0% | 0.0% | 0.0% | glue |
| 10 | `key` (graph_cache.py:21) | 1 | 0.00 | 0.0% | 0.6% | 0.0% | SHA-256 over the terrain file |

Largest compiled entries (cProfile): `method 'decompress' of 'zlib.Decompress'` 2.05 s ×2,040; `zlib.crc32` 0.26 s ×2,088; `scipy.sparse._sparsetools.csr_tocsc` 0.11 s ×1; `method 'reduce' of 'numpy.ufunc'` 0.10 s ×37.

Ranked by Python-driven share of wall (py-spy) instead: `read` (graph_cache.py:31) 6.3%; `read_json` (store.py:148) 1.1%; `Registration.__init__` (geometry.py:91) 1.1%.

#### 3a — Legend variant `green` forbidden; base graph from disk cache, legend classes computed from the image

- graph: 915,882 nodes, 6,054,690 stored edges, 196,961 components
- RSS before the call 156 MiB, after 1154 MiB
- inclusive wall timers, unprofiled (median): `legend.apply` 6.38 s, `service.load_base_graph` 4.21 s, `service.ground_legend` 3.01 s, `service.sheet_legend` 2.76 s, `legend.classify` 1.20 s, `service.read_image` 0.16 s, `legend.swatches` 0.13 s, `legend.ground_classes` 0.05 s

| # | function | calls | tottime s | % of Σ tottime | py-spy Python-driven, % of wall | py-spy bulk, % of wall | what the body is |
|---|---|---|---|---|---|---|---|
| 1 | `_edge_changes` (legend.py:247) | 1 | 3.40 | 23.9% | 1.5% | 31.6% | loop over a few hundred edge shapes; fancy indexing over all edges of a shape per pass |
| 2 | `apply` (legend.py:314) | 1 | 0.90 | 6.3% | 0.0% | 11.9% | whole-array look-ups, CSR rebuild |
| 3 | `__post_init__` (graph.py:59) | 1 | 0.62 | 4.4% | 0.2% | 7.4% | `cKDTree(...)` + `connected_components` — SciPy constructors, which cProfile bills to the caller |
| 4 | `classify` (legend.py:49) | 1 | 0.34 | 2.4% | 0.0% | 3.0% | cv2 colour conversion + whole-image masks |
| 5 | `absorb_strokes` (legend.py:106) | 1 | 0.25 | 1.7% | 0.2% | 6.5% | cv2 morphology + whole-image indexing |
| 6 | `sheet_registration` (service.py:604) | 1 | 0.13 | 0.9% | 0.0% | 2.0% | cv2 morphology/resize over the full sheet, `|=` over the masks |
| 7 | `mask` (legend.py:63) | 4 | 0.08 | 0.6% | 0.0% | 1.5% | `> 0` over a full-sheet mask |
| 8 | `swatches` (legend.py:123) | 1 | 0.05 | 0.4% | 0.0% | 0.7% | sampled colour medians |
| 9 | `ground_classes` (legend.py:137) | 1 | 0.05 | 0.3% | 0.0% | 0.2% | whole-image look-up |
| 10 | `__init__` (geometry.py:91) | 1 | 0.04 | 0.3% | 0.0% | 0.2% | Delaunay + affine set-up |

Largest compiled entries (cProfile): `method 'decompress' of 'zlib.Decompress'` 2.87 s ×3,074; `method 'reduce' of 'numpy.ufunc'` 0.78 s ×677; `method 'searchsorted' of 'numpy.ndarray'` 0.55 s ×1; `zlib.crc32` 0.40 s ×3,168; `method 'compress' of 'zlib.Compress'` 0.36 s ×4; `method 'argsort' of 'numpy.ndarray'` 0.35 s ×69; `distanceTransformWithLabels` 0.34 s ×1; `morphologyEx` 0.26 s ×6.

Ranked by Python-driven share of wall (py-spy) instead: `read` (graph_cache.py:31) 2.0%; `_edge_changes` (legend.py:247) 1.5%.

#### 3b — Legend variant again; legend classes from disk cache

- graph: 915,882 nodes, 6,054,690 stored edges, 196,961 components
- RSS before the call 156 MiB, after 1139 MiB
- inclusive wall timers, unprofiled (median): `legend.apply` 6.85 s, `service.load_base_graph` 3.90 s, `service.ground_legend` 0.32 s, `service.sheet_legend` 0.07 s, `legend.ground_classes` 0.06 s

| # | function | calls | tottime s | % of Σ tottime | py-spy Python-driven, % of wall | py-spy bulk, % of wall | what the body is |
|---|---|---|---|---|---|---|---|
| 1 | `_edge_changes` (legend.py:247) | 1 | 3.06 | 29.4% | 1.5% | 42.3% | loop over a few hundred edge shapes; fancy indexing over all edges of a shape per pass |
| 2 | `apply` (legend.py:314) | 1 | 0.77 | 7.4% | 0.3% | 12.6% | whole-array look-ups, CSR rebuild |
| 3 | `__post_init__` (graph.py:59) | 1 | 0.62 | 5.9% | 0.0% | 8.6% | `cKDTree(...)` + `connected_components` — SciPy constructors, which cProfile bills to the caller |
| 4 | `sheet_registration` (service.py:604) | 1 | 0.10 | 1.0% | 0.0% | 1.5% | cv2 morphology/resize over the full sheet, `|=` over the masks |
| 5 | `ground_classes` (legend.py:137) | 1 | 0.05 | 0.5% | 0.0% | 0.3% | whole-image look-up |
| 6 | `__init__` (geometry.py:91) | 1 | 0.04 | 0.4% | 0.5% | 0.3% | Delaunay + affine set-up |
| 7 | `segment_profile` (legend.py:211) | 68 | 0.02 | 0.2% | 0.5% | 0.0% | tiny arrays per call |
| 8 | `segment_pixels` (graph.py:18) | 68 | 0.02 | 0.1% | 0.0% | 0.0% | tiny arrays per call (`np.unique`, `np.arange`, `np.isclose` on < 100 elements): per-call cost only |
| 9 | `<genexpr>` (geometry.py:287) | 1,549 | 0.01 | 0.1% | 0.3% | 0.0% | generator over a few hundred items |
| 10 | `_get_graph` (service.py:657) | 1 | 0.00 | 0.0% | 0.0% | 0.0% | glue |

Largest compiled entries (cProfile): `method 'decompress' of 'zlib.Decompress'` 2.27 s ×2,326; `method 'reduce' of 'numpy.ufunc'` 0.78 s ×657; `method 'searchsorted' of 'numpy.ndarray'` 0.39 s ×1; `method 'argsort' of 'numpy.ndarray'` 0.35 s ×69; `zlib.crc32` 0.31 s ×2,394; `scipy.sparse._sparsetools.csr_tocsc` 0.21 s ×2.

Ranked by Python-driven share of wall (py-spy) instead: `_edge_changes` (legend.py:247) 1.5%; `read` (graph_cache.py:31) 1.5%.

#### 4 — `service.plan_course` (16 controls, 4 teams × 5, `split_coverage`, 5 s limit; graph already in memory)

- run: preparation 4.812 s → solver budget 0.01 s; algorithm `multistart_2opt_relocation_swap`, termination — (no CP-SAT result), proven optimal: False
- run: preparation 4.358 s → solver budget 0.01 s; algorithm `multistart_2opt_relocation_swap`, termination — (no CP-SAT result), proven optimal: False
- run: preparation 4.137 s → solver budget 0.213 s; algorithm `cp_sat_circuit_two_stage`, termination TIME_LIMIT, proven optimal: False
- 16 controls, start = finish = start symbol; status FEASIBLE; 3 of the approach positions chosen automatically; graph preload before the call 3.64 s
- inclusive wall timers, unprofiled (median): `service.plan_matrix` 4.27 s, `RasterGraph.shortest_paths` 3.40 s, `native.shortest_paths` 3.40 s, `service.expand_route` 0.30 s, `service.sheet_registration` 0.05 s, `store.atomic_json` 0.04 s, `store.save_state` 0.01 s, `service.solve` 0.01 s, `optimizer.class_search` 0.01 s, `service.get_graph` 0.01 s

| # | function | calls | tottime s | % of Σ tottime | py-spy Python-driven, % of wall | py-spy bulk, % of wall | what the body is |
|---|---|---|---|---|---|---|---|
| 1 | `expand_route` (graph.py:634) | 4 | 0.09 | 1.2% | 7.0% | 0.5% | Python loop over path nodes with SciPy sparse scalar indexing (`graph.lengths[u, v]`) |
| 2 | `expand` (graph.py:198) | 40 | 0.07 | 1.0% | 0.0% | 0.0% | Python `while` following the predecessor array node by node |
| 3 | `_components` (access.py:29) | 9 | 0.06 | 0.8% | 0.0% | 15.6% | cv2.connectedComponentsWithStats on a crop |
| 4 | `__init__` (geometry.py:91) | 1 | 0.04 | 0.6% | 0.5% | 0.0% | Delaunay + affine set-up |
| 5 | `segment_pixels` (graph.py:18) | 135 | 0.03 | 0.4% | 0.5% | 0.0% | tiny arrays per call (`np.unique`, `np.arange`, `np.isclose` on < 100 elements): per-call cost only |
| 6 | `surface_for_node` (graph.py:94) | 5,902 | 0.02 | 0.3% | 0.0% | 0.0% | accessor called once per path node |
| 7 | `<genexpr>` (geometry.py:287) | 1,549 | 0.01 | 0.2% | 0.0% | 0.0% | generator over a few hundred items |
| 8 | `forward` (geometry.py:138) | 34 | 0.01 | 0.1% | 0.0% | 0.5% | vectorised piecewise-affine transform |
| 9 | `_resolve_symbol` (access.py:441) | 16 | 0.01 | 0.1% | 0.0% | 0.0% | per-control candidate search on small arrays |
| 10 | `plan_matrix` (graph.py:523) | 1 | 0.01 | 0.1% | 0.0% | 0.5% | glue around the kernel call |

`native.shortest_paths` (ctypes call into the C++ kernel, billed by cProfile to this Python wrapper): 3.11 s = 41.4% of Σ tottime; counted under (a).

Largest compiled entries (cProfile): `connectedComponentsWithStats` 0.64 s ×6; `builtins.isinstance` 0.19 s ×96,759; `method 'append' of 'list'` 0.18 s ×89,890; `builtins.len` 0.17 s ×87,068; `numpy.asarray` 0.13 s ×49,279; `scipy.sparse._sparsetools.get_csr_submatrix` 0.13 s ×11,764.

Ranked by Python-driven share of wall (py-spy) instead: `expand_route` (graph.py:634) 7.0%; `read_json` (store.py:148) 1.1%.

## 6. Planning split and memory

### `plan_course`: shortest paths versus solver (unprofiled wall timers, median of the runs)

| map | `plan_course` wall s | `plan_matrix` | of which C++ kernel (18 Dijkstra sources, 2 threads) | `plan_matrix` rest (endpoint resolution, Python + cv2) | `optimizer.solve` | of which local search (Python) | of which CP-SAT | `expand_route` ×4 (Python) | saving plan/state | solver budget s per run |
|---|---|---|---|---|---|---|---|---|---|---|
| szu-3 | 4.59 | 2.27 | **1.76** | 0.51 | 2.02 | 0.17 | 1.86 | 0.19 | 0.04 | 2.038 / 1.891 / 2.013 |
| upload-f4fd… | 4.73 | 4.27 | **3.40** | 0.87 | 0.01 | 0.01 | 0.00 | 0.30 | 0.05 | 0.01 / 0.01 / 0.213 |

- The 5 s limit includes preparation: `solver budget = timeLimitSec − preparation − 0.65 s`. On szu-3 preparation is 2.3–2.5 s, the solver gets ≈ 2.0 s and CP-SAT runs until that deadline (termination `TIME_LIMIT`, no optimality proof). On the large sheet preparation is 4.1–4.8 s, the budget falls to 0.01–0.21 s, and in two of the three runs CP-SAT produced nothing in the time left (the Python local-search result was returned, algorithm `multistart_2opt_relocation_swap`).
- With 16 controls and 4 teams in `split_coverage` the code path is: Python local search (`route_search.class_search`, at most 20 % of the budget), then CP-SAT with 2 workers until the deadline. The dynamic-programming solvers (`subset_tours`, `assign_subsets`) apply only up to 10 controls in this mode (13 for all-visit) and were not exercised by this request. Solver wall time is thus set by the budget, not by the amount of work.
- The C++ kernel runs 18 Dijkstra sources (start, 16 controls, finish) on 2 threads over 456,769 nodes / 3.99 M stored edges (szu-3) and 915,882 nodes / 7.49 M stored edges (large sheet); its distance and predecessor outputs are 18 × n × 12 bytes = 94 MiB and 189 MiB. It is 38 % of `plan_course` wall on szu-3 and 72 % on the large sheet.
- `plan_course` used 8.4–8.5 s of CPU for 4.6–4.7 s of wall on both maps (two threads in the kernel and in CP-SAT).
- Python-level pieces: endpoint resolution inside `plan_matrix` 0.5–0.9 s (of which `cv2.connectedComponentsWithStats` 0.3–0.6 s by cProfile), `expand_route` 0.19–0.30 s (a loop over path nodes doing SciPy sparse scalar indexing; 7,608 and 11,764 `__getitem__` calls), local search ≤ 0.17 s.


### Peak resident memory (MiB)

| map | after imports | 1 recognition, Python process | 1 largest tesseract child (separate process, concurrent) | 2a graph build | 2b graph load | graph held in memory | 3a legend variant | 3b legend variant | 4 planning |
|---|---|---|---|---|---|---|---|---|---|
| szu-3 | 156 | 608 | 423 | 663 | 453 | 409 | 709 | 709 | 572 |
| upload-f4fd… | 156 | 1084 | 827 | 1159 | 758 | 678 | 1252 | 1247 | 1009 |

- Measured on a machine with free RAM (`VmSwap` of the process stayed 0). The server has 892 MiB in total and had 374 MiB available when checked; what the steps do under that limit (swap) was not measured. On the large sheet, recognition, graph build, the legend variant and planning each peak above the server's total RAM in the Python process alone (1,009–1,252 MiB); loading its cached graph peaks at 758 MiB. The szu-3 steps peak at 453–709 MiB.
- Fixed footprint after imports, by library (resident, one process): bare interpreter 12 MiB, + numpy 16, + cv2 16, + scipy 48, + ortools 51, + `dirmap` pipeline modules 11 = 155 MiB (+ 10 for FastAPI/pydantic). Everything above that in the table is working data of the step.
- Tesseract runs as child processes (19 runs for szu-3, 34 for the large sheet) while the parent waits with its arrays resident. The largest child peaked at 423 MiB / 827 MiB when pinned to 2 cores, and at 606 MiB / 1,026 MiB with all 16 threads available. The combined parent + child peak was not measured.
- "Graph held in memory" is the RSS of a process that has loaded one map's graph (`GRAPH_CACHE` keeps one). Planning adds the kernel's output arrays (94 / 189 MiB) and CP-SAT on top of it.
- How each peak divides between NumPy arrays, OpenCV buffers and Python objects was not measured (no tracemalloc run).


## 7. Static inventory (commit 17ac626)

| what | files | raw lines (`wc -l`) | non-blank lines | non-blank, non-comment | bytes |
|---|---|---|---|---|---|
| `dirmap/*.py` | 56 | 18,697 | **16,841** | 15,890 | 994,652 |
| `dirmap/shortest_paths.cpp` | 1 | 69 | 68 | 63 | 2,768 |
| `web/src/*.ts` | 41 | 6,008 | **5,809** | 5,699 | 493,205 |
| `tests/**/*.py` (476 `test_` functions) | 64 | 9,948 | **8,592** | 8,332 | 542,271 |
| `tests/**/*.ts` (browser specs) | 44 | 3,972 | **3,824** | 3,695 | 261,574 |
| `tools/**/*.py` (not deployed) | 40 | 5,636 | 5,157 | 5,039 | 321,791 |

`dirmap/*.py` holds 787 function definitions; its lines are long (406 lines over 120 characters, 53 bytes per line on average). The "≈25k lines" of the brief corresponds to `dirmap/*.py` + `tools/*.py` raw lines (24,333); `dirmap/*.py` alone is 18,697 raw / 16,841 non-blank.

Non-blank lines per `dirmap/*.py` file:

| file | lines | file | lines | file | lines |
|---|---|---|---|---|---|
| `global_registration.py` | 1328 | `optimizer.py` | 292 | `field_checks.py` | 102 |
| `app.py` | 1192 | `accounts.py` | 290 | `elevation_routing.py` | 96 |
| `service.py` | 1107 | `contours.py` | 287 | `schedule.py` | 93 |
| `vision.py` | 883 | `store.py` | 283 | `reference.py` | 90 |
| `sheet.py` | 800 | `live_elevation.py` | 261 | `graph_cache.py` | 88 |
| `network_registration.py` | 683 | `exact.py` | 249 | `canopies.py` | 86 |
| `elevation.py` | 654 | `route_search.py` | 245 | `osm_reference.py` | 86 |
| `graph.py` | 639 | `registration_hints.py` | 230 | `printing.py` | 81 |
| `registration.py` | 579 | `layers.py` | 228 | `image_metadata.py` | 78 |
| `access.py` | 535 | `symbols.py` | 227 | `progress.py` | 78 |
| `elevation_model.py` | 480 | `sites.py` | 210 | `elevation_render.py` | 76 |
| `pose_refinement.py` | 415 | `ocr.py` | 209 | `native.py` | 66 |
| `legend.py` | 354 | `travel.py` | 203 | `images.py` | 65 |
| `groups.py` | 339 | `overprint.py` | 178 | `point_symbols.py` | 57 |
| `travel_model.py` | 322 | `comparisons.py` | 150 | `recognition.py` | 57 |
| `geometry.py` | 319 | `team_planning.py` | 150 | `memory.py` | 31 |
| `photos.py` | 316 | `samples.py` | 143 | `protocol.py` | 6 |
| `stairs.py` | 309 | `hatching.py` | 107 | `__init__.py` | 2 |
| `jobs.py` | 304 | `route_scores.py` | 103 |  |  |

**OpenCV**: 62 distinct `cv2.` callables at 431 call sites in 25 of the 56 files (plus 43 distinct constants at 241 sites). The 15 most used:

| cv2 function | call sites | files |
|---|---|---|
| `morphologyEx` | 39 | 14 |
| `cvtColor` | 33 | 15 |
| `dilate` | 28 | 13 |
| `resize` | 26 | 12 |
| `connectedComponentsWithStats` | 25 | 13 |
| `split` | 23 | 11 |
| `contourArea` | 20 | 8 |
| `convexHull` | 20 | 6 |
| `distanceTransform` | 15 | 6 |
| `findContours` | 14 | 6 |
| `pointPolygonTest` | 11 | 7 |
| `fillPoly` | 11 | 6 |
| `circle` | 11 | 6 |
| `bitwise_and` | 11 | 4 |
| `erode` | 10 | 7 |

The other 47: `addWeighted`, `approxPolyDP`, `arcLength`, `BFMatcher`, `bitwise_not`, `bitwise_or`, `blur`, `boundingRect`, `boxFilter`, `boxPoints`, `connectedComponents`, `convertScaleAbs`, `copyMakeBorder`, `distanceTransformWithLabels`, `divide`, `drawContours`, `estimateAffine2D`, `fillConvexPoly`, `filter2D`, `fitLine`, `flip`, `GaussianBlur`, `getStructuringElement`, `getTextSize`, `HoughCircles`, `HoughLinesP`, `imdecode`, `imencode`, `imread`, `imwrite`, `inpaint`, `isContourConvex`, `line`, `matchTemplate`, `medianBlur`, `minAreaRect`, `minEnclosingCircle`, `minEnclosingTriangle`, `moments`, `polylines`, `putText`, `QRCodeEncoder.create`, `remap`, `rotate`, `setRNGSeed`, `SIFT_create`, `transpose`.

**SciPy**: 22 distinct entry points referenced at 79 sites in 16 files (imports resolved through the AST; methods on the returned objects — `tree.query`, sparse `@`, `.tocsr()`, sparse indexing — are not counted). Sites by subpackage: `scipy.sparse` 39, `scipy.spatial` 25, `scipy.fft` 8, `scipy.ndimage` 4, `scipy.optimize` 3.

| scipy entry point | sites | files |
|---|---|---|
| `scipy.spatial.cKDTree` | 22 | elevation_model.py, global_registration.py, graph.py, layers.py, network_registration.py, pose_refinement.py, registration.py, stairs.py, travel_model.py |
| `scipy.sparse.csr_matrix` | 12 | elevation_routing.py, graph.py, graph_cache.py, legend.py, route_search.py, travel.py |
| `scipy.sparse.coo_matrix` | 8 | elevation_model.py, graph.py, layers.py, travel_model.py |
| `scipy.fft.rfft2` | 4 | global_registration.py |
| `scipy.sparse.csgraph.connected_components` | 3 | elevation_model.py, graph.py, legend.py |
| `scipy.sparse.diags` | 3 | elevation_model.py, travel_model.py |
| `scipy.fft.irfft2` | 3 | global_registration.py |
| `scipy.optimize.least_squares` | 3 | network_registration.py |
| `scipy.ndimage.distance_transform_edt` | 2 | elevation_model.py, elevation_render.py |
| `scipy.sparse.linalg.splu` | 2 | elevation_model.py |
| `scipy.spatial.Delaunay` | 2 | elevation_model.py, geometry.py |
| `scipy.ndimage.gaussian_filter` | 2 | elevation_model.py |
| `scipy.sparse.block_diag` | 2 | layers.py |
| `scipy.sparse.vstack` | 2 | travel_model.py |
| `scipy.sparse.linalg.lsqr` | 2 | travel_model.py |
| `scipy.spatial.QhullError` | 1 | elevation_model.py |
| `scipy.sparse.linalg.cg` | 1 | elevation_model.py |
| `scipy.sparse.linalg.LinearOperator` | 1 | elevation_model.py |
| `scipy.fft.next_fast_len` | 1 | global_registration.py |
| `scipy.sparse.csgraph.dijkstra` | 1 | graph.py |
| `scipy.sparse.csgraph.min_weight_full_bipartite_matching` | 1 | route_search.py |
| `scipy.sparse.csgraph.maximum_bipartite_matching` | 1 | route_search.py |

**OR-Tools**: one file, `dirmap/exact.py` (249 non-blank lines), CP-SAT only (`from ortools.sat.python import cp_model`). About 60 API touch points: one `CpModel`, one `CpSolver`; model building — `model.add` ×14, `new_int_var` ×4, `new_bool_var` ×3, `minimize` ×3, `add_hint` ×2, `add_circuit`, `add_max_equality`, `clear_hints`; solving — `solver.solve`, four parameters (`max_time_in_seconds`, `num_search_workers = 2`, `random_seed`, `cp_model_presolve`), `best_objective_bound` ×4, `value` ×2, `objective_value`, `wall_time`, `status_name`; status constants `OPTIMAL`/`FEASIBLE`/`UNKNOWN` ×15. The dynamic-programming and local-search solvers (`optimizer.py`, `route_search.py`, `route_scores.py`, `schedule.py`, `team_planning.py`; 883 non-blank lines) are plain Python + NumPy.

**NumPy** (for scale; not asked): 122 distinct `np.` functions at 2,286 call sites in 41 files, not counting operators, indexing and `ndarray` methods. Most used: `asarray` 197, `array` 164, `zeros` 119, `ones` 91, `rint` 86, `linalg.norm` 84, `arange` 70, `concatenate` 67, `isfinite` 67, `median` 64.

## 8. Server toolchain (read-only ssh check, 2026-12-02)

在服务器上只读执行 `which cargo rustc c++ g++; free -m | head -2; nproc; python3 --version`：

| item | value |
|---|---|
| `cargo`, `rustc` | **not found** (no Rust toolchain) |
| `c++`, `g++` | `/usr/bin/c++`, `/usr/bin/g++` (the runtime compile of `shortest_paths.cpp` works there) |
| memory | 892 MiB total, 518 used, 69 free, 461 buff/cache, **374 MiB available**; swap line not captured by `head -2` |
| CPUs | `nproc` = 2 |
| `python3 --version` | **Python 3.12.3** — the system interpreter. `deploy/receiver.py` runs under `/usr/bin/python3` and creates service venvs with `sys.executable -m venv`; CI pins Python 3.12. The "Python 3.14" of the brief is the development machine (3.14.4; `requirements.lock` says "Resolved on Python 3.14.4"). Which interpreter the running service uses was not checked (the command was fixed). |

Local machine, for comparison: `cargo`/`rustc` present in `~/.cargo/bin`, `c++`/`g++` present.

## 9. How deployment builds, and what a compiled Rust extension would add

- **Today.** A push to `main` runs `.github/workflows/deploy.yml` on `ubuntu-24.04` with Python 3.12 and Node 24: `pip install -r requirements.lock`, apt tesseract, `pytest tests`, `npm test`, `npm run build`, then `deploy/package.py` writes a tar.gz of plain files with a SHA-256 manifest — root images/PDF, `dirmap/*` restricted by `receiver.allowed_file` to `.py`, `.cpp`, `.json` directly under `dirmap/`, `web/dist/**`, the lock files. `deploy/push.sh` hands it to the restricted receiver on the server. Nothing is compiled in CI.
- **On the server.** `deploy/receiver.py` rejects any path outside that whitelist, then builds or reuses a venv keyed by the lock hash with `pip install --only-binary=:all: -r requirements.lock`; the lock must consist of `name==version` pins only (regex-checked), so every dependency is a prebuilt wheel from PyPI. The one native piece, `shortest_paths.cpp`, travels as source and is compiled on first use by `c++ -O3` into the cache directory, with SciPy as fallback when no compiler is there.
- **A PyO3/maturin extension would add:** (1) a Rust toolchain + `maturin build --release` step in the CI job, producing a wheel for the server's interpreter — CPython 3.12 on x86-64 glibc (or an `abi3` wheel, which would also cover the 3.14 development machine); (2) a way to ship it — either publish the wheel to an index so it can be a `name==version` line in `requirements.lock`, or extend `package.py`, `receiver.allowed_file` and `prepare_runtime` to carry and `pip install` a wheel file (the installed receiver on the server must be updated first, since it is the one that validates the package); (3) the same build for local development (`/tmp/dirmap-python` is a `pip --target` directory on Python 3.14) and for `tests/test_deploy.py`, which unpacks and runs the real backend. Building on the server is not possible as it stands: no `cargo`/`rustc` there (and 374 MiB of available memory).
- The `shortest_paths.cpp` route (ship source, compile at start) cannot be reused for Rust as the server stands, because it relies on a compiler being present there.

## 10. Not measured, and limits of what was

- **Nothing was run on the server.** All timings are from the development laptop pinned to two cores; the server's CPU speed and its behaviour when a step needs more than 892 MiB were not measured.
- **Shared machine.** The unprofiled runs of graph, legend and planning, the first two recognition runs per map and all cProfile runs were taken 13:53–14:13 at load average ≈ 3; the sampling runs, the fresh-process warm runs and the later recognition runs were taken 14:13–14:41 while other sessions ran a browser-test server, pytest and another profiling script (load average 8–9). Wall times carry about ±10 % (large-sheet recognition 50–66 s); shares of memory-bound C calls move by several points (§3).
- **cProfile** figures are single runs and include its own per-call cost; the (a)/(b) split it gives overstates (b) wherever NumPy is used through operators (§0).
- **py-spy** samples the main thread only: time in cv2, CP-SAT and kernel worker threads appears as the main thread waiting inside that library. The numpy per-call / element-loop separation is by symbol name. Short phases have few samples (63 for the szu-3 warm graph load).
- **Recognition is `vision.analyze` only**, as specified. The rest of `process_asset` — registration against the reference map (`global_registration.py`, `network_registration.py`, `registration.py`, `pose_refinement.py`: 3,005 non-blank lines) — was not profiled. The stored states record 37.8 s (szu-3) and 41.0 s (large sheet) for the full pipeline when they were produced.
- **Variants not exercised**: elevation and learned speed (`use_elevation`/`use_travel` were False as specified), multi-level maps (these two states have no surfaces or portals), automatic team count / comparison / continuation flows, the HTTP layer and the job queue, concurrent requests.
- **Solver**: only its time was measured, not solution quality against time; with this request it is budget-bound (§6).
- **No Rust code was written or timed.** The report contains no estimate of what a port would achieve; it only locates where the present implementation spends its time and memory.

## 11. Addendum: steps 2 and 3 at commit `c78b521`

While this work ran, `main` advanced by seven commits, from `17ac626` to `c78b521` (13:58–14:46), and it has moved again since (`26b874a` when this was written; not looked at). None of them touches the files behind steps 1 and 4 (`vision.py`, `ocr.py`, `sheet.py`, `overprint.py`, `stairs.py`, `contours.py`, `graph.py`, `native.py`, `shortest_paths.cpp`, `optimizer.py`, `exact.py`, `route_search.py`); `service.py` changes outside the planning path. Five of them change the code behind steps 2 and 3: `c78b521` writes the graph cache at deflate level 1 instead of NumPy's default level (the compression that is 54–56 % of step 2a above), and four commits (`5866a4f`, `9bcfd48`, `187983c`, `b78d398`) change `legend.py` (step 3). Everything in §1–§6 is `17ac626`. The table repeats steps 2 and 3 at `c78b521` in unprofiled runs only (two per map, pinned to the same two cores, own cache directory), taken at 14:50–14:55 with other sessions' jobs still running, so compare the timers rather than small wall differences. No cProfile or py-spy run was made at `c78b521`.

Notes on the table: the warm rows (2b, 3b) are the second call in the same process for both commits, so they are like for like but differ slightly from the fresh-process figures in §1. Step 3 produces the same graph at both commits (the rule leaves 3,486,450 of 3,987,418 stored edges on szu-3 and 6,054,690 of 7,492,612 on the large sheet); besides the classifier changes, `legend.py` at `c78b521` restricts `_edge_changes` — the first entry of the step-3 tables in §5 — to edges near re-costed or closed ground, and skips the component recount when no edge is removed.


| step | map | `17ac626` wall s (median) | `17ac626` timers s | `17ac626` peak RSS MiB | `c78b521` wall s [runs] | `c78b521` timers s | `c78b521` peak RSS MiB | graph cache file MiB |
|---|---|---|---|---|---|---|---|---|
| 2a | szu-3 | 14.2 | `graph_cache.write` 7.7, `layers.build` 5.9 | 663 | **7.3** [7.2 / 7.3] | `graph_cache.write` 2.2, `layers.build` 4.5 | 658 | 27.97 → 31.81 |
| 2b | szu-3 | 2.0 | `graph_cache.read` 1.4 | 456 | **1.7** [1.7 / 1.7] | `graph_cache.read` 1.2 | 455 |  |
| 3a | szu-3 | 6.9 | `legend.apply` 3.3, `service.sheet_legend` 1.3, `service.load_base_graph` 1.9 | 709 | **4.3** [4.3 / 4.4] | `legend.apply` 1.2, `service.sheet_legend` 1.4, `service.load_base_graph` 1.7 | 641 |  |
| 3b | szu-3 | 5.5 | `legend.apply` 3.6, `service.load_base_graph` 1.8 | 708 | **3.0** [2.9 / 3.1] | `legend.apply` 1.3, `service.load_base_graph` 1.6 | 633 |  |
| 2a | upload-f4fd… | 25.6 | `graph_cache.write` 12.7, `layers.build` 11.5 | 1159 | **16.6** [15.5 / 17.6] | `graph_cache.write` 5.0, `layers.build` 10.4 | 1156 | 63.16 → 70.2 |
| 2b | upload-f4fd… | 4.4 | `graph_cache.read` 3.0 | 762 | **3.8** [3.6 / 3.9] | `graph_cache.read` 2.6 | 762 |  |
| 3a | upload-f4fd… | 13.0 | `legend.apply` 6.4, `service.sheet_legend` 2.8, `service.load_base_graph` 4.2 | 1252 | **11.0** [10.6 / 11.3] | `legend.apply` 3.3, `service.sheet_legend` 3.3, `service.load_base_graph` 4.1 | 1202 |  |
| 3b | upload-f4fd… | 11.1 | `legend.apply` 6.9, `service.load_base_graph` 3.9 | 1251 | **7.5** [7.1 / 7.9] | `legend.apply` 3.4, `service.load_base_graph` 3.7 | 1124 |  |

