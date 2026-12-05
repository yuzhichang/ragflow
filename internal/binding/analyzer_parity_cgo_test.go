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

//go:build cgo

package rag_analyzer

import (
	"os"
	"testing"
)

// TestAnalyzerParityAgainstCppGolden tokenizes the corpus with whichever
// analyzer this build links (C++ by default, Rust with -tags rust_analyzer) and
// compares against the outputs the C++ archive produced.
//
// Run both ways from one tree:
//
//	bash build.sh --cpp && bash build.sh --test -run TestAnalyzerParity ./internal/binding/
//	RAGFLOW_ANALYZER=rust bash build.sh --test -run TestAnalyzerParity ./internal/binding/
//
// A failure means a dataset indexed by one engine cannot be queried by the
// other for those strings: the term moved, so the posting match is gone. That
// is a data-compatibility bug, not a formatting one.
//
// The dictionary tree is required. It is the same one the runtime uses, so a
// host without it cannot serve full-text queries either; skip only when it is
// genuinely absent, and say so.
func TestAnalyzerParityAgainstCppGolden(t *testing.T) {
	dir := resourceDir()
	if dir == "" {
		t.Skip("no analyzer resource tree (set RAGFLOW_DICT_PATH or install /usr/share/infinity/resource)")
	}
	a, err := NewAnalyzer(dir)
	if err != nil {
		t.Fatalf("NewAnalyzer(%q): %v", dir, err)
	}
	defer a.Close()
	if err := a.Load(); err != nil {
		t.Fatalf("Load(%q): %v", dir, err)
	}

	for _, tc := range analyzerParityCorpus {
		t.Run(tc.language+"/"+tc.text, func(t *testing.T) {
			a.SetLanguage(tc.language)
			coarse, err := a.Tokenize(tc.text)
			if err != nil {
				t.Fatalf("Tokenize: %v", err)
			}
			if coarse != tc.coarse {
				t.Errorf("coarse tokens differ\n  input: %q\n  want: %q\n  got:  %q", tc.text, tc.coarse, coarse)
			}
			fine, err := a.FineGrainedTokenize(coarse)
			if err != nil {
				t.Fatalf("FineGrainedTokenize: %v", err)
			}
			if fine != tc.fine {
				t.Errorf("fine tokens differ\n  coarse: %q\n  want:   %q\n  got:    %q", coarse, tc.fine, fine)
			}
		})
	}
}

// TestAnalyzerCopyKeepsOneDictionarySet is the pooled-analyzer contract: a Copy
// shares the loaded dictionaries (so it is cheap) and carries its own language
// setting, so setting the language on a copy must not leak to the original.
func TestAnalyzerCopyKeepsOneDictionarySet(t *testing.T) {
	dir := resourceDir()
	if dir == "" {
		t.Skip("no analyzer resource tree")
	}
	a, err := NewAnalyzer(dir)
	if err != nil {
		t.Fatalf("NewAnalyzer: %v", err)
	}
	defer a.Close()
	if err := a.Load(); err != nil {
		t.Fatalf("Load: %v", err)
	}
	a.SetLanguage("English")

	clone := a.Copy()
	if clone == nil {
		t.Fatal("Copy returned nil for a handle created by NewAnalyzer")
	}
	defer clone.Close()
	clone.SetLanguage("Slovak")

	orig, err := a.Tokenize("Príliš žltý kôň")
	if err != nil {
		t.Fatalf("original Tokenize: %v", err)
	}
	// English keeps the diacritics and stems; Slovak folds them. Both are
	// accepted here — the assertion is only that the copy's setting did not
	// reach the original, which would make the two strings identical.
	likeCopy, err := clone.Tokenize("Príliš žltý kôň")
	if err != nil {
		t.Fatalf("copy Tokenize: %v", err)
	}
	if orig == likeCopy {
		t.Errorf("copy's language leaked to the original: both %q", orig)
	}
}

// resourceDir is the tree the analyzer loads, resolved the way the server
// resolves it: RAGFLOW_DICT_PATH when set, else the installed bundle. Empty
// means none is available and the parity tests skip rather than assert on a
// missing tree. Implemented with os.Getenv rather than internal/common to keep
// this package free of a dependency it otherwise does not have.
func resourceDir() string {
	if dir := os.Getenv("RAGFLOW_DICT_PATH"); dir != "" {
		return dir
	}
	const installed = "/usr/share/infinity/resource"
	if st, err := os.Stat(installed + "/rag/huqie.trie"); err == nil && !st.IsDir() {
		return installed
	}
	return ""
}
