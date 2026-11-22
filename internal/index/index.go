// Package index is an in-memory, LLM-labelled search index. Each document is
// turned into labels by the LLM; search labels the query the same way and
// returns the documents sharing labels with it.
package index

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"math"
	"slices"
	"sort"
	"strings"
	"sync"

	"github.com/mg52/search52-ai/internal/ai"
)

// Chatter completes a system/user prompt pair. Implemented by ai.LLMClient.
type Chatter interface {
	Complete(ctx context.Context, system, user string) (string, error)
}

// Document is what the caller indexes and gets back from search, unchanged.
type Document struct {
	ID      string `json:"id"`
	Content string `json:"content"`
}

// Result is a search hit: the stored document and its score.
type Result struct {
	Document
	Score float64 `json:"score"`
}

// LabelRange is how many labels the LLM is asked for: Min to Max.
type LabelRange struct{ Min, Max int }

// Options tunes labelling and search. Every field is required: config.Load
// supplies the defaults.
type Options struct {
	// IndexLabels and SearchLabels are how many labels the LLM is asked for when
	// labelling a document and a search query. Of the labels it returns only the
	// first Max are kept (broad categories come first); a shorter list is accepted.
	IndexLabels, SearchLabels LabelRange
	// MaxLabelWords: labels with more words are ignored.
	MaxLabelWords int
	// MinLabelDocs is the fewest documents a label counts as having when weighing
	// a search, so a label that only one or two documents happen to have cannot
	// dominate.
	MinLabelDocs int
	// MaxResults is the most documents Search returns.
	MaxResults int
	// MinRelativeScore drops results scoring less than this fraction of the best
	// result, which trims the long tail of documents that share only generic
	// labels (0 keeps all).
	MinRelativeScore float64
	// SendExistingLabels adds the labels the index already has, most used first,
	// to the LLM prompt so it reuses them instead of inventing synonyms. Every
	// call carries the whole list, so the prompt grows with the index.
	SendExistingLabels bool
}

type Index struct {
	llm  Chatter
	opts Options

	mu      sync.RWMutex
	docs    map[string]Document            // id -> document metadata
	byID    map[string][]string            // id -> labels
	byLabel map[string]map[string]struct{} // label -> document ids
}

func New(llm Chatter, opts Options) *Index {
	return &Index{
		llm:     llm,
		opts:    opts,
		docs:    make(map[string]Document),
		byID:    make(map[string][]string),
		byLabel: make(map[string]map[string]struct{}),
	}
}

// Add labels content with the LLM and stores it under id, replacing any
// existing document with that id. It returns the labels the document got.
func (idx *Index) Add(ctx context.Context, id, content string) ([]string, error) {
	labels, err := idx.labels(ctx, content, idx.opts.IndexLabels)
	if err != nil {
		return nil, err
	}

	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.removeLocked(id)
	idx.docs[id] = Document{ID: id, Content: content}
	idx.byID[id] = labels
	for _, l := range labels {
		if idx.byLabel[l] == nil {
			idx.byLabel[l] = make(map[string]struct{})
		}
		idx.byLabel[l][id] = struct{}{}
	}
	return labels, nil
}

// Remove deletes the document, reporting whether it existed.
func (idx *Index) Remove(id string) bool {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	_, ok := idx.docs[id]
	idx.removeLocked(id)
	return ok
}

func (idx *Index) removeLocked(id string) {
	for _, l := range idx.byID[id] {
		delete(idx.byLabel[l], id)
		if len(idx.byLabel[l]) == 0 {
			delete(idx.byLabel, l)
		}
	}
	delete(idx.byID, id)
	delete(idx.docs, id)
}

// Search labels query with the LLM and returns the documents sharing at least
// one label with it, plus the query's labels. Results are ordered by score,
// then id, and results scoring under Options.MinRelativeScore of the best one
// are dropped (the best result always stays, so a query whose labels all match
// something never comes back empty). Only the first Options.MaxResults remain.
func (idx *Index) Search(ctx context.Context, query string) ([]Result, []string, error) {
	labels, err := idx.labels(ctx, query, idx.opts.SearchLabels)
	if err != nil {
		return nil, nil, err
	}

	results := idx.match(labels)
	slices.SortFunc(results, func(a, b Result) int {
		return cmp.Or(cmp.Compare(b.Score, a.Score), cmp.Compare(a.ID, b.ID))
	})
	if len(results) > 0 {
		cut := results[0].Score * idx.opts.MinRelativeScore
		results = results[:sort.Search(len(results), func(i int) bool { return results[i].Score < cut })]
	}
	return results[:min(len(results), idx.opts.MaxResults)], labels, nil
}

// match scores every document that shares a label with labels.
//
// A rare label counts for more than a common one: each label that is in the
// index is worth total/size, where size is the number of documents with that
// label and total is the sum of those sizes over the labels (not the whole
// index; labels missing from the index count 0). With labels of 100, 200 and
// 150 documents total is 450, so the weights are 4.5, 2.25 and 3. To stop a
// label that only one or two documents happen to have from dominating, size
// counts as at least Options.MinLabelDocs when weighing. A document's score is
// the sum of the weights of the labels it has.
func (idx *Index) match(labels []string) []Result {
	idx.mu.RLock()
	defer idx.mu.RUnlock()

	total := 0
	for _, l := range labels {
		total += len(idx.byLabel[l])
	}
	scores := make(map[string]float64)
	for _, l := range labels {
		weight := float64(total) / float64(max(len(idx.byLabel[l]), idx.opts.MinLabelDocs))
		for id := range idx.byLabel[l] {
			scores[id] += weight
		}
	}
	results := make([]Result, 0, len(scores))
	for id, score := range scores {
		results = append(results, Result{Document: idx.docs[id], Score: math.Round(score*100) / 100})
	}
	return results
}

// labels asks the LLM for the normalized labels of text, r of them.
func (idx *Index) labels(ctx context.Context, text string, r LabelRange) ([]string, error) {
	o := idx.opts
	prompt := ai.Prompt(r.Min, r.Max, o.MaxLabelWords)
	if o.SendExistingLabels {
		prompt = ai.PromptWithLabels(r.Min, r.Max, o.MaxLabelWords, idx.existingLabels())
	}
	raw, err := idx.llm.Complete(ctx, prompt, text)
	if err != nil {
		return nil, err
	}
	labels := parseLabels(raw, o.MaxLabelWords, r.Max)
	if len(labels) == 0 {
		return nil, fmt.Errorf("LLM returned no labels: %q", raw)
	}
	return labels, nil
}

// existingLabels returns every label in the index, most used first (ties by
// name, so the prompt is the same for the same index).
func (idx *Index) existingLabels() []string {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	out := slices.Collect(maps.Keys(idx.byLabel))
	slices.SortFunc(out, func(a, b string) int {
		return cmp.Or(cmp.Compare(len(idx.byLabel[b]), len(idx.byLabel[a])), cmp.Compare(a, b))
	})
	return out
}

var wordSeparators = strings.NewReplacer("_", " ", "-", " ")

// parseLabels reads "label1, label2" (newlines also separate) into
// de-duplicated labels, tolerating the junk models add around them: code
// fences, quotes, bullets, trailing periods and blank entries. Each label is
// lowercased and its spaces, underscores and hyphens become single hyphens
// ("Noise Cancelling" and "noise_cancelling" both give "noise-cancelling").
// Labels of more than maxWords words are dropped, each word loses a plural
// ending (see singular) so "waffles" and "waffle" match, and only the first
// maxLabels labels are kept.
func parseLabels(raw string, maxWords, maxLabels int) []string {
	fields := strings.FieldsFunc(raw, func(r rune) bool { return r == ',' || r == '\n' })
	out := make([]string, 0, len(fields))
	for _, f := range fields {
		f = strings.ToLower(strings.TrimSpace(f))
		if strings.HasPrefix(f, "```") {
			continue // a fence line such as ``` or ```text
		}
		words := strings.Fields(wordSeparators.Replace(strings.Trim(f, " \t\r-*•\"'`."))) // bullets, quotes, trailing period
		if len(words) > maxWords {
			continue
		}
		for i, w := range words {
			words[i] = singular(w)
		}
		if l := strings.Join(words, "-"); l != "" && !slices.Contains(out, l) {
			out = append(out, l)
		}
	}
	return out[:min(len(out), maxLabels)]
}

// singular drops a plural ending: "batteries" -> "battery", "waffles" -> "waffle".
// shortcut: English only and no -es or irregular plurals ("glasses" stays
// "glasse", "mice" stays), fine while both sides are stemmed the same way;
// swap in a real stemmer if odd mismatches show up.
func singular(w string) string {
	switch {
	case len(w) > 4 && strings.HasSuffix(w, "ies"):
		return w[:len(w)-3] + "y"
	case len(w) > 3 && strings.HasSuffix(w, "s") && !strings.HasSuffix(w, "ss") && !strings.HasSuffix(w, "us") && !strings.HasSuffix(w, "is"):
		return w[:len(w)-1]
	}
	return w
}
