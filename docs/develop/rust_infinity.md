---
sidebar_position: 4
title: Use the Rust Infinity Engine and Analyzer
sidebar_label: Rust Infinity Engine and Analyzer
slug: /rust_infinity
sidebar_custom_props: {
  categoryIcon: LucideFlaskConical
}
---

# Use the Rust Infinity Engine and Analyzer

This branch (`verify/rust-infinity`) replaces two C++ dependencies with their
Rust counterparts from [infinitiflow/infinity](https://github.com/infiniflow/infinity):

| Dependency | Replaced by | Where it runs |
|---|---|---|
| C++ text analyzer (`internal/binding/cpp`) | `rust_engine/crates/analyzer-ffi` | every build that tokenizes |
| C++ document engine (`infinity` server) | `rust_engine/crates/embedded-ffi` | the desktop build only |

Both are **static archives with the C ABI they replace**, so the Go code above
them is unchanged: same `RAGAnalyzer_*` symbols, same `inf_embedded_*` entry
points, same ownership rules. This page records what was verified and how to
reproduce it.

:::note
The C++ analyzer is still the default. Nothing here changes an existing build
unless you set `RAGFLOW_ANALYZER=rust`.
:::

## 1 Analyzer: C++ → Rust

### 1.1 What changed in the tree

| File | Role |
|---|---|
| `internal/binding/rag_analyzer.go` | declarations only; the link flags moved out |
| `internal/binding/rag_analyzer_link_cpp.go` | `//go:build cgo && !rust_analyzer` — the C++ archive (unchanged behaviour) |
| `internal/binding/rag_analyzer_link_rust.go` | `//go:build cgo && rust_analyzer` — needs no C++ archive, no pcre2 |

The link flags live in a sibling file because cgo merges the `#cgo` lines of
every file in the package: with both archives present the symbols would collide
(they are the *same* names, deliberately). A cgo preamble is visible only to the
Go file it is declared in, so the declarations stay in `rag_analyzer.go` and the
choice of archive is a build tag.

### 1.2 Build it

```bash
export RAGFLOW_ANALYZER=rust
export RAGFLOW_INFINITY_DIR=~/github.com/infiniflow/infinity   # or its rust_engine/

bash build.sh --rag-analyzer      # build + stage only (no Go)
bash build.sh --cpp               # no-op message: the C++ tokenizer is not built
bash build.sh --all               # full server build, Rust analyzer linked
```

`build.sh` resolves the archive in this order and stages a stripped copy in
`.cache/rag-analyzer/`:

1. `RAGFLOW_RAG_ANALYZER_LIB` — a prebuilt `librag_analyzer.a` (no checkout, no
   cargo needed).
2. `~/ragflow-native-libs/rag-analyzer/lib/librag_analyzer.a` — a pre-seeded
   user cache.
3. The checkout's `target/release/librag_analyzer.a`.
4. Otherwise `cargo build --release -p analyzer-ffi` from the checkout.

The staged path goes on `CGO_LDFLAGS`, so Go relinks whenever it changes. Rust
staticlibs carry `.llvmbc`, which Go 1.27+ refuses in `#cgo LDFLAGS`; staging
strips `llvmbc`/`llvmcmd`/`linker-options` with `objcopy` (same rule as the C++
archive's `.linker-options`).

`pcre2` is not needed with the Rust analyzer: `check_cpp_deps` skips cmake,
clang++ and pcre2 entirely, and `build_go_binaries` does not require the C++
archive to exist.

### 1.3 Verify

`internal/binding/analyzer_parity_test.go` pins the token strings the C++
analyzer produced for a mixed English/Chinese/Slovak/Czech corpus, and
`analyzer_parity_cgo_test.go` runs that corpus through whichever analyzer the
build links. A mismatch is a data-compatibility bug: a token that moves puts
the query term on a posting the document does not share, so the hit disappears
silently.

```bash
bash build.sh --cpp  --test -run 'TestAnalyzerParity|TestAnalyzerCopy' ./internal/binding/
RAGFLOW_ANALYZER=rust bash build.sh --test -run 'TestAnalyzerParity|TestAnalyzerCopy' ./internal/binding/
```

Both pass on this branch. The corpus covers: NFC/stemming/lowercasing (English),
coarse vs fine granularity (Chinese), mixed script and punctuation, and
diacritic folding (Slovak, Czech).

### 1.4 Known divergences

These are inherited from the Rust library, not introduced by this branch:

- **Not provided:** `ThincNER_*`, `ThincParser_*`, `ThincTagger_*` and
  `SPM_Vocab_*`. They are only reachable behind `//go:build cgo_thincner`,
  which no build here enables (`desktop/stage-resources.sh` states the same),
  and `SPM_Vocab_*` is no longer called by the Go tree at all.
- **Accented Latin text: the Rust analyzer is the one that matches Python.**
  Measured on this branch, with `rag_tokenizer.py` as the oracle:

  | Input | C++ (this tree) | Rust and Python |
  |---|---|---|
  | `Príliš žltý kôň` | `pr í li š ž lt ý k ôň` | `príliš žltý kôň` |
  | `naïve café` | `na ï ve caf é` | `naïve café` |

  The C++ copy splits at every non-ASCII character; Python's `\W+` keeps a
  letter with its diacritic in one token, and so does the Rust analyzer. So for
  non-ASCII text the switch **fixes** client-side tokenization, and at the same
  time **changes** the tokens of any dataset that a C++-built client already
  indexed in Elasticsearch. That rebuild is the cost of switching for ES; the
  Infinity path is unaffected because the server tokenizes.

  `internal/binding/analyzer_rust_reference_test.go` asserts the Rust result
  against Python and is gated on `rust_analyzer` (it would encode the C++ bug if
  it ran there).
- **NFC composition:** the Rust analyzer composes input to NFC before
  tokenizing; the C++ build does not. Text that is already NFC is unaffected,
  which is why the two agree on everything above.


## 2 Desktop engine: embedded Infinity server

### 2.1 What already exists

`internal/desktop/infinity.go` starts the engine in-process over a loopback
port. `build.sh` already stages, renames and links the archive
(`prepare_infinity_embedded`), because the desktop link also contains
`liboffice_oxide.a` and `libpdf_oxide.a` — two other Rust staticlibs that define
`rust_eh_personality` and `zstd`. What this branch adds is only the analyzer.
The engine side needs no change beyond pointing it at a checkout.

### 2.2 Build it

```bash
export RAGFLOW_ANALYZER=rust
export RAGFLOW_INFINITY_DIR=~/github.com/infiniflow/infinity

bash build.sh --infinity          # build + stage the engine only
bash build.sh --desktop           # desktop binaries, both Rust archives linked
```

The web bundle must exist (`web/dist/index.html`); otherwise set
`RAGFLOW_SKIP_WEB=1` or build the frontend first.

### 2.3 Verify

```bash
RAGFLOW_GO_TAGS=desktop RAGFLOW_ANALYZER=rust \
  bash build.sh --test -run TestStartBootsEveryBackend ./internal/desktop/
```

This boots every in-process backend, including the embedded engine, against a
temporary data directory. Confirmed on this branch, and the produced binary
contains the engine and analyzer entry points and none of the C++ ones:

```bash
nm bin/ragflow-desktop | grep -c 'T inf_embedded_start_tcp'    # 1
nm bin/ragflow-desktop | grep -c ' T RAGAnalyzer_Tokenize$'    # 1
nm bin/ragflow-desktop | grep -c 'T ThincNER_Create'           # 0
```

## 3 Shipping the archives from GitHub Releases

The release pipeline produces the archives; RAGFlow can consume them the same
way it consumes the C++ tokenizer:

| Asset | Used by |
|---|---|
| `infinity-server-<os>-<arch>` | replacement for the `infinity` server binary |
| `libinfinity_embedded-<os>-<arch>.a` | `RAGFLOW_INFINITY_EMBEDDED_LIB` |
| `librag_analyzer-<os>-<arch>.a` | `RAGFLOW_RAG_ANALYZER_LIB` |

With a prebuilt archive, neither a checkout nor cargo is needed:

```bash
curl -LO https://github.com/infiniflow/infinity/releases/download/<tag>/librag_analyzer-linux-amd64.a
curl -LO https://github.com/infiniflow/infinity/releases/download/<tag>/libinfinity_embedded-linux-amd64.a

RAGFLOW_ANALYZER=rust \
RAGFLOW_RAG_ANALYZER_LIB=$PWD/librag_analyzer-linux-amd64.a \
RAGFLOW_INFINITY_EMBEDDED_LIB=$PWD/libinfinity_embedded-linux-amd64.a \
  bash build.sh --desktop
```

## 4 What is still C++

`build.sh --cpp` and everything under `internal/binding/cpp` remain, because the
`go:build cgo_thincner` NER path uses them. `desktop/stage-resources.sh` confirms
no build in this tree selects that tag, so they are dead weight in a Rust build
but are not removed here: removing them is a separate change (delete the
`cgo_thincner` files and the CMake target together), not part of the switch.
