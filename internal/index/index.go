// Package index is an in-memory, LLM-labelled search index. Each document is
// turned into labels by the LLM; search labels the query the same way and
// returns the documents sharing labels with it.
package index

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unicode"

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

// Entry is a stored document with the labels it got.
type Entry struct {
	Document
	Labels []string `json:"labels"`
}

var (
	// ErrConflict is returned by Add when a newer Add or a Remove of the same id
	// came in while it was waiting for the LLM; the newer operation wins.
	ErrConflict = errors.New("document was changed or deleted while it was being labelled")
	// ErrNoLabels is returned when nothing usable could be read from the LLM reply.
	ErrNoLabels = errors.New("LLM returned no labels")
)

// Result is a search hit: the stored document and its score.
type Result struct {
	Document
	Score float64 `json:"score"`
}

// Options tunes labelling and search. Every field is required: config.Load
// supplies the defaults.
type Options struct {
	// IndexLabels and SearchLabels are how many labels the LLM is told to give,
	// on average, for a document and for a search query. It is only a hint:
	// every label it returns is kept (LLM_MAX_TOKENS bounds a runaway list).
	IndexLabels, SearchLabels int
	// MaxLabelWords: labels with more words are ignored.
	MaxLabelWords int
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
	byID    map[string][]string            // id -> labels, as shown to callers
	byLabel map[string]map[string]struct{} // labelKey(label) -> document ids
	seq     uint64                         // last ticket handed to an Add
	pending map[string]uint64              // id -> ticket of the newest Add waiting for the LLM
}

func New(llm Chatter, opts Options) *Index {
	return &Index{
		llm:     llm,
		opts:    opts,
		docs:    make(map[string]Document),
		byID:    make(map[string][]string),
		byLabel: make(map[string]map[string]struct{}),
		pending: make(map[string]uint64),
	}
}

// Add labels content with the LLM and stores it under id, replacing any
// existing document with that id. It returns the labels the document got.
// The LLM is called outside the lock, so when another Add or a Remove of the
// same id starts meanwhile, this Add stores nothing and returns ErrConflict.
func (idx *Index) Add(ctx context.Context, id, content string) ([]string, error) {
	idx.mu.Lock()
	idx.seq++
	ticket := idx.seq
	idx.pending[id] = ticket
	idx.mu.Unlock()

	labels, err := idx.labels(ctx, content, idx.opts.IndexLabels)

	idx.mu.Lock()
	defer idx.mu.Unlock()
	newest := idx.pending[id] == ticket
	if newest {
		delete(idx.pending, id)
	}
	if err != nil {
		return nil, err
	}
	if !newest {
		return nil, ErrConflict
	}
	idx.removeLocked(id)
	idx.docs[id] = Document{ID: id, Content: content}
	idx.byID[id] = labels
	for _, l := range labels {
		k := labelKey(l)
		if idx.byLabel[k] == nil {
			idx.byLabel[k] = make(map[string]struct{})
		}
		idx.byLabel[k][id] = struct{}{}
	}
	return labels, nil
}

// Remove deletes the document, reporting whether it existed. An Add of the
// same id still waiting for the LLM is cancelled (it returns ErrConflict).
func (idx *Index) Remove(id string) bool {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	_, ok := idx.docs[id]
	delete(idx.pending, id)
	idx.removeLocked(id)
	return ok
}

// Get returns the document stored under id and its labels.
func (idx *Index) Get(id string) (Entry, bool) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	d, ok := idx.docs[id]
	return Entry{Document: d, Labels: idx.byID[id]}, ok
}

// List returns up to limit documents ordered by id, starting at offset, and how
// many documents the index holds.
// shortcut: sorts every id on each call, fine for an in-memory index of
// moderate size; keep a sorted id list if listing big indexes gets slow.
func (idx *Index) List(offset, limit int) ([]Entry, int) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	ids := slices.Sorted(maps.Keys(idx.docs))
	ids = ids[min(offset, len(ids)):]
	ids = ids[:min(limit, len(ids))]
	out := make([]Entry, len(ids))
	for i, id := range ids {
		out[i] = Entry{Document: idx.docs[id], Labels: idx.byID[id]}
	}
	return out, len(idx.docs)
}

func (idx *Index) removeLocked(id string) {
	for _, l := range idx.byID[id] {
		k := labelKey(l)
		delete(idx.byLabel[k], id)
		if len(idx.byLabel[k]) == 0 {
			delete(idx.byLabel, k)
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
	results = results[:min(len(results), idx.opts.MaxResults)]
	for i := range results {
		results[i].Score = round4(results[i].Score)
	}
	return results, labels, nil
}

// round4 keeps 4 significant digits for display (5/3 -> 1.667), so tiny
// weights in a big index do not round to 0.
func round4(f float64) float64 {
	r, _ := strconv.ParseFloat(strconv.FormatFloat(f, 'g', 4, 64), 64)
	return r
}

// match scores every document that shares a label with labels.
//
// A rare label counts for more than a common one: each query label is worth
// its IDF, ln(1 + (N - n + 0.5) / (n + 0.5)), where N is the number of
// documents in the index and n the number with that label (the BM25 form). A
// document's score is the sum of the IDFs of the query labels it has. A label
// on every document is worth almost nothing (but never exactly 0, so a match
// is never dropped), one on a single document the most: with N = 100 a label
// on 1 document weighs 4.2, on 10 documents 2.3, on all 100 0.005.
// Scores are not rounded here: Search sorts and cuts on the exact values.
func (idx *Index) match(labels []string) []Result {
	idx.mu.RLock()
	defer idx.mu.RUnlock()

	n := float64(len(idx.docs))
	scores := make(map[string]float64)
	for _, l := range labels {
		ids := idx.byLabel[labelKey(l)]
		size := float64(len(ids))
		idf := math.Log(1 + (n-size+0.5)/(size+0.5))
		for id := range ids {
			scores[id] += idf
		}
	}
	results := make([]Result, 0, len(scores))
	for id, score := range scores {
		results = append(results, Result{Document: idx.docs[id], Score: score})
	}
	return results
}

// labels asks the LLM for the normalized labels of text, about avg of them.
func (idx *Index) labels(ctx context.Context, text string, avg int) ([]string, error) {
	o := idx.opts
	prompt := ai.Prompt(avg, o.MaxLabelWords)
	if o.SendExistingLabels {
		prompt = ai.PromptWithLabels(avg, o.MaxLabelWords, idx.existingLabels())
	}
	raw, err := idx.llm.Complete(ctx, prompt, text)
	if err != nil {
		return nil, err
	}
	labels := parseLabels(raw, o.MaxLabelWords)
	if len(labels) == 0 {
		return nil, fmt.Errorf("%w: %q", ErrNoLabels, raw)
	}
	return labels, nil
}

// existingLabels returns every label in the index, most used first (ties by
// name, so the prompt is the same for the same index). Labels sharing a key
// ("watch", "watche") are listed once, by their shortest spelling.
func (idx *Index) existingLabels() []string {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	names := make(map[string]string, len(idx.byLabel))
	for _, labels := range idx.byID {
		for _, l := range labels {
			k := labelKey(l)
			if n, ok := names[k]; !ok || cmp.Or(cmp.Compare(len(l), len(n)), cmp.Compare(l, n)) < 0 {
				names[k] = l
			}
		}
	}
	out := slices.Collect(maps.Values(names))
	slices.SortFunc(out, func(a, b string) int {
		return cmp.Or(cmp.Compare(len(idx.byLabel[labelKey(b)]), len(idx.byLabel[labelKey(a)])), cmp.Compare(a, b))
	})
	return out
}

var (
	wordSeparators = strings.NewReplacer("_", " ", "-", " ")
	// junk is trimmed from both ends of a label: bullets, quotes, brackets of a
	// JSON array or object, markdown and a trailing period.
	junk = " \t\r-*•\"'`.[](){}#"
)

// parseLabels reads "label1, label2" into de-duplicated labels, tolerating the
// ways models format a list:
//   - commas, semicolons, pipes, newlines and " and " all separate labels;
//   - a <think>...</think> block before the answer is skipped;
//   - code fences, bullets, quotes, JSON brackets and trailing periods are
//     dropped, and so are numbering ("1. kitchen", "2) kettle") and anything up
//     to a colon ("Labels: kitchen", `{"labels": [...]}`) or a leading "and "
//     ("a, b, and c");
//   - as a fallback, when that finds no label at all, the reply is read as
//     space separated words ("kitchen kettle electric").
//
// Each label is lowercased and its spaces, underscores and hyphens become single
// hyphens ("Noise Cancelling" and "noise_cancelling" both give
// "noise-cancelling"). Labels of more than maxWords words are dropped, each
// word loses a plural ending (see singular) and labels with the same labelKey
// count as duplicates.
func parseLabels(raw string, maxWords int) []string {
	if i := strings.LastIndex(raw, "</think>"); i >= 0 {
		raw = raw[i+len("</think>"):]
	}
	raw = strings.ReplaceAll(strings.ToLower(raw), " and ", ",") // "kettle and electric"
	isSeparator := func(r rune) bool { return strings.ContainsRune(",;|\n", r) }
	out := collectLabels(strings.FieldsFunc(raw, isSeparator), maxWords)
	if len(out) == 0 {
		out = collectLabels(strings.FieldsFunc(raw, func(r rune) bool { return isSeparator(r) || unicode.IsSpace(r) }), maxWords)
	}
	return out
}

func collectLabels(fields []string, maxWords int) []string {
	out := make([]string, 0, len(fields))
	seen := make(map[string]bool, len(fields))
	for _, f := range fields {
		f = strings.ToLower(strings.TrimSpace(f))
		if strings.HasPrefix(f, "```") {
			continue // a fence line such as ``` or ```text
		}
		if i := strings.LastIndex(f, ":"); i >= 0 {
			f = f[i+1:]
		}
		f = strings.TrimPrefix(strings.Trim(dropNumber(strings.Trim(f, junk)), junk), "and ")
		words := strings.Fields(wordSeparators.Replace(strings.Trim(f, junk)))
		if len(words) > maxWords {
			continue
		}
		for i, w := range words {
			words[i] = singular(w)
		}
		if l := strings.Join(words, "-"); l != "" && !seen[labelKey(l)] {
			seen[labelKey(l)] = true
			out = append(out, l)
		}
	}
	return out
}

// dropNumber removes list numbering such as "1." or "12)" from the front of f.
// Digits not followed by "." or ")" stay, so "4k" and "3d" are kept.
func dropNumber(f string) string {
	i := 0
	for i < len(f) && f[i] >= '0' && f[i] <= '9' {
		i++
	}
	if i > 0 && i < len(f) && (f[i] == '.' || f[i] == ')') {
		return f[i+1:]
	}
	return f
}

// singular drops a plural ending for display: "batteries" -> "battery",
// "waffles" -> "waffle". It guesses wrong on some words ("movies" -> "movy",
// "watches" -> "watche"); matching does not depend on it, see labelKey.
func singular(w string) string {
	switch {
	case len(w) > 4 && strings.HasSuffix(w, "ies"):
		return w[:len(w)-3] + "y"
	case len(w) > 3 && strings.HasSuffix(w, "s") && !strings.HasSuffix(w, "ss") && !strings.HasSuffix(w, "us") && !strings.HasSuffix(w, "is"):
		return w[:len(w)-1]
	}
	return w
}

// labelKey is what labels are matched and de-duplicated by: every word cut to a
// crude stem so that a singular and its plural meet, whatever singular made of
// them. Per word: a plural "s" is dropped (not after s, u or i), then a final
// "e", then a final "y" becomes "i":
// movie/movies/movy -> movi, watch/watches/watche -> watch,
// battery/batteries -> batteri, box/boxes -> box, glass/glasses -> glass.
// shortcut: English rules only; irregular plurals (mice, knives) still miss and
// a few words collide (news/new, sky/ski); swap in a real stemmer if that bites.
func labelKey(label string) string {
	words := strings.Split(label, "-")
	for i, w := range words {
		if len(w) > 3 && strings.HasSuffix(w, "s") && !strings.HasSuffix(w, "ss") && !strings.HasSuffix(w, "us") && !strings.HasSuffix(w, "is") {
			w = w[:len(w)-1]
		}
		if len(w) > 2 && strings.HasSuffix(w, "e") {
			w = w[:len(w)-1]
		}
		if len(w) > 2 && strings.HasSuffix(w, "y") {
			w = w[:len(w)-1] + "i"
		}
		words[i] = w
	}
	return strings.Join(words, "-")
}
