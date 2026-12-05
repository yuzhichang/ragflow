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

package rag_analyzer

// Golden outputs: what the in-tree C++ analyzer produced for the corpus below.
//
// The comparison that matters is not "Rust matches this file" — it is that a
// dataset indexed with one analyzer is queryable with the other, and the
// indexed terms are the token strings. A token that differs by a stem, a
// diacritic or a split point puts the query term on a posting it does not
// share with the document, so the hit disappears silently rather than erroring.
//
// Regenerate with the C++ archive linked (see docs/rust-analyzer-verification.md
// in this branch) whenever the corpus changes. Keeping the expectation in-tree
// means the Rust build is checked without needing the C++ toolchain at all.
var analyzerParityCorpus = []struct {
	language string
	text     string
	coarse   string
	fine     string
}{
	// English: lowercasing, Snowball stemming and the smart-cased 2026 token.
	{"English", "Hello, world!", "hello world", "hello world"},
	{"English", "The quick brown fox jumps over the lazy dog.", "the quick brown fox jump over the lazi dog", "the quick brown fox jump over the lazi dog"},
	{"English", "Infinity is an AI-native database for RAG.", "infin is an ai nativ databas for rag", "infin is an ai nativ databas for rag"},

	// Chinese: coarse keeps the compound, fine splits it.
	{"English", "中华人民共和国", "中华人民共和国", "中华 人民共和国"},

	// Mixed script and punctuation.
	{"English", "Infinity 是 AI-native 数据库，支持全文检索。", "infin 是 ai nativ 数据库 支持 全文检索", "infin 是 ai nativ 数据 库 支持 全文 检索"},

	// Diacritics folding: Slovak and Czech disable stemming and fold
	// diacritics, so the token is the ASCII-folded form in both analyzers.
	{"Slovak", "Príliš žltý kôň", "prilis zlty kon", "prilis zlty kon"},
	{"Czech", "Příliš žlutý kůň", "prilis zluty kun", "prilis zluty kun"},
}
