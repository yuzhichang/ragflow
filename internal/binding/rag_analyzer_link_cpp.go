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

// The default link: the in-tree C++ tokenizer archive built by `build.sh
// --cpp`. The Rust analyzer is selected with -tags rust_analyzer (see
// rag_analyzer_link_rust.go) and needs no C++ build at all.
//
//go:build cgo && !rust_analyzer

package rag_analyzer

/*
#cgo linux LDFLAGS: ${SRCDIR}/cpp/cmake-build-release/librag_tokenizer_c_api.a -lstdc++ -lm -lpthread -lpcre2-8

// macOS links the static pcre2 the CMake build stages next to the tokenizer
// archive: cgo cannot search library paths, and naming a Homebrew prefix here
// breaks every host whose Homebrew lives elsewhere.
#cgo darwin LDFLAGS: ${SRCDIR}/cpp/cmake-build-release/librag_tokenizer_c_api.a -lstdc++ -lm -lpthread ${SRCDIR}/cpp/cmake-build-release/libpcre2-8.a

// Windows links the import library of the tokenizer DLL: Go assembles the PE
// image itself, so a statically linked C++ archive never gets MinGW's CRT
// startup and faults once the analyzer allocates its dictionary. The DLL runs
// its own startup, and pcre2/libstdc++ are resolved inside it - nothing but the
// extern "C" entry points crosses the boundary here. The DLL itself has to sit
// beside the executable (see build.sh, which copies it next to the Go binary).
#cgo windows LDFLAGS: ${SRCDIR}/cpp/cmake-build-release/librag_tokenizer_c_api.dll.a
*/
import "C"
