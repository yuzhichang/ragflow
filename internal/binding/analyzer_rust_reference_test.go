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

//go:build cgo && rust_analyzer

package rag_analyzer

import "testing"

// The cases where the in-tree C++ analyzer and the Rust one disagree, with the
// token string Python's `rag_tokenizer.py` produces (the oracle the Infinity
// server and every Python-computed `content_ltks` follow).
//
// Measured, not assumed:
//
//	input                 C++ (this tree)                        Rust / Python
//	"Príliš žltý kôň"     pr í li š ž lt ý k ôň                  príliš žltý kôň
//	"naïve café"          na ï ve caf é                          naïve café
//
// The C++ build splits at every non-ASCII character; Python's `\W+` and the
// Rust analyzer both keep a letter with its diacritic inside one token. So the
// Rust analyzer agrees with the engine that indexes the text, and the C++ copy
// is the odd one — which is why switching it is a tokenisation *fix* for
// non-ASCII text, and at the same time a token change for any dataset that a
// C++-built client already indexed in Elasticsearch.
//
// This test is gated on rust_analyzer: with the C++ archive the expectations
// below are wrong by construction, and asserting them there would only encode
// the bug.
func TestRustAnalyzerMatchesPythonForAccentedText(t *testing.T) {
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

	for _, tc := range []struct{ text, want string }{
		{"Príliš žltý kôň", "príliš žltý kôň"},
		{"naïve café", "naïve café"},
		{"Hello, world!", "hello world"},
	} {
		got, err := a.Tokenize(tc.text)
		if err != nil {
			t.Fatalf("Tokenize(%q): %v", tc.text, err)
		}
		if got != tc.want {
			t.Errorf("Tokenize(%q)\n  want (Python rag_tokenizer.py): %q\n  got:                           %q",
				tc.text, tc.want, got)
		}
	}
}
