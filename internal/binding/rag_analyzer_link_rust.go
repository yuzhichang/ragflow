//
//  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
//

// The Rust tokenizer: `infinity/rust_engine/crates/analyzer-ffi`, which exposes
// the same RAGAnalyzer_* C ABI as the C++ archive (same symbols, same struct
// layouts, same malloc/free ownership) and the same dictionaries from
// RAGFLOW_DICT_PATH. build.sh stages the archive into .cache/rag-analyzer/ and
// puts its path in CGO_LDFLAGS, so nothing here names a machine path.
//
// The archive itself is named on the command line rather than here: only
// build.sh knows where it was staged, and Go keys the final link on the flag
// string, so a stable path would let a rebuilt analyzer reuse the cache.
//
// Differences from the C++ archive, both intentional:
//   - pcre2 is not linked: the Rust analyzer carries its own tokenizer and
//     needs no PCRE2.
//   - ThincNER_/ThincParser_/ThincTagger_ and SPM_Vocab_* are not provided;
//     those call sites keep the C++ archive (build tag cgo_thincner) and are
//     not part of the default build.
//
//go:build cgo && rust_analyzer

package rag_analyzer

// #cgo linux LDFLAGS: -lstdc++ -lm -lpthread -ldl
// #cgo darwin LDFLAGS: -lc++ -lm -lpthread
import "C"
