package index

import (
	"context"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/mg52/search52-ai/internal/ai"
)

// fakeLLM answers with the labels registered for the exact input text.
type fakeLLM map[string]string

func (f fakeLLM) Complete(_ context.Context, _, user string) (string, error) {
	out, ok := f[user]
	if !ok {
		return "", fmt.Errorf("unexpected input %q", user)
	}
	return out, nil
}

var testOpts = Options{IndexLabels: 15, SearchLabels: 20, MaxLabelWords: 1, MaxResults: 100, MinRelativeScore: 0.2}

func newTestIndex() *Index {
	return New(fakeLLM{
		"bose earbuds":    "```\nAudio, earphones, audio, , \"Noise Cancelling.\"\n```",
		"sony headphones": "audio, headphones",
		"coffee beans":    "coffee",
		"earbuds query":   "earphones, audio",
		"junk":            " , ",
	}, testOpts)
}

func TestAddSearch(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()
	for id, content := range map[string]string{"a": "bose earbuds", "b": "sony headphones", "c": "coffee beans"} {
		if _, err := idx.Add(ctx, id, content); err != nil {
			t.Fatalf("Add %s: %v", id, err)
		}
	}

	docs, labels, err := idx.Search(ctx, "earbuds query")
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if !reflect.DeepEqual(labels, []string{"earphone", "audio"}) {
		t.Errorf("labels = %v", labels)
	}
	// "a" shares two labels, "b" one, "c" none.
	// 3 docs; audio is on 2 (idf ln(1+1.5/2.5) = 0.470), earphone on 1
	// (ln(1+2.5/1.5) = 0.981): "a" has both, "b" audio only.
	if len(docs) != 2 || docs[0].ID != "a" || docs[1].ID != "b" || docs[0].Content != "bose earbuds" ||
		docs[0].Score != 1.451 || docs[1].Score != 0.47 {
		t.Errorf("docs = %+v", docs)
	}
	if want := []string{"audio", "earphone"}; !reflect.DeepEqual(idx.byID["a"], want) {
		t.Errorf("stored labels = %v, want %v", idx.byID["a"], want)
	}
}

func TestAddReplacesOldLabels(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()
	idx.Add(ctx, "a", "bose earbuds")
	idx.Add(ctx, "a", "coffee beans")

	if len(idx.byLabel[labelKey("earphone")]) != 0 || len(idx.byLabel[labelKey("coffee")]) != 1 {
		t.Errorf("byLabel = %v", idx.byLabel)
	}
}

func TestRemove(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()
	idx.Add(ctx, "a", "bose earbuds")

	if !idx.Remove("a") || idx.Remove("a") {
		t.Fatal("Remove should report true once, then false")
	}
	if len(idx.docs) != 0 || len(idx.byID) != 0 || len(idx.byLabel) != 0 {
		t.Errorf("index not empty: %v %v %v", idx.docs, idx.byID, idx.byLabel)
	}
}

func TestAddLLMFailures(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()
	for _, content := range []string{"junk", "unknown"} {
		if _, err := idx.Add(ctx, "x", content); err == nil {
			t.Errorf("Add(%q): expected error", content)
		}
	}
	if len(idx.docs) != 0 {
		t.Error("failed Add must not store a document")
	}
}

func TestParseLabels(t *testing.T) {
	tests := []struct {
		raw  string
		want []string
	}{
		{"label1, label2", []string{"label1", "label2"}},
		{"  Audio ,SOUND,audio,, ", []string{"audio", "sound"}},
		{"audio\nsound\n", []string{"audio", "sound"}},
		{"```text\naudio, sound\n```", []string{"audio", "sound"}},
		{`"audio", 'sound', ` + "`earphones`.", []string{"audio", "sound", "earphone"}},
		{"- audio\n* sound\n• earphones", []string{"audio", "sound", "earphone"}},
		// more than one word (split by spaces, underscores or hyphens): ignored
		{"Noise Cancelling, noise_cancelling, noise-cancelling, usb-c, kettle", []string{"kettle"}},
		// plural endings are dropped
		{"Waffles, waffle, batteries, wireless speakers", []string{"waffle", "battery"}},
		{"glass, bus, analysis, status", []string{"glass", "bus", "analysis", "status"}},
		{"", []string{}},
		{" , \n", []string{}},
	}
	for _, tc := range tests {
		if got := parseLabels(tc.raw, 1); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("parseLabels(%q) = %q, want %q", tc.raw, got, tc.want)
		}
	}
}

// promptLLM records the system prompt of every call and always answers "audio, earphones".
type promptLLM struct{ systems []string }

func (p *promptLLM) Complete(_ context.Context, system, _ string) (string, error) {
	p.systems = append(p.systems, system)
	return "audio, earphones", nil
}

// Rare labels weigh more. Of 499 docs label1 is on 100 (idf 1.604), label2 on
// 200 (0.914) and label4 on 150 (1.201); the query also has label8, which is
// not in the index and adds nothing. Doc 42 (label2+label4) scores 2.114, doc
// 43 and the other label1 docs 1.604.
func TestSearchScore(t *testing.T) {
	llm := fakeLLM{"q": "label2, label4, label1, label8", "42": "label2, label4", "43": "label1"}
	for i := 0; i < 99; i++ {
		llm[fmt.Sprint("a", i)] = "label1"
	}
	for i := 0; i < 199; i++ {
		llm[fmt.Sprint("b", i)] = "label2"
	}
	for i := 0; i < 149; i++ {
		llm[fmt.Sprint("c", i)] = "label4"
	}
	for i := 0; i < 50; i++ {
		llm[fmt.Sprint("d", i)] = "label3" // not in the query
	}
	idx := New(llm, testOpts)
	ctx := context.Background()
	for id := range llm {
		if id != "q" {
			idx.Add(ctx, id, id)
		}
	}
	res, _, err := idx.Search(ctx, "q")
	if err != nil {
		t.Fatal(err)
	}
	// 449 docs match (doc 42 is in two labels; label3's docs are not in the
	// query), but only the first MaxResults are returned.
	if len(res) != testOpts.MaxResults {
		t.Fatalf("got %d results, want %d", len(res), testOpts.MaxResults)
	}
	got := fmt.Sprintf("%s %v %s %v %s %v", res[0].ID, res[0].Score, res[1].ID, res[1].Score, res[2].ID, res[2].Score)
	if got != "42 2.114 43 1.604 a0 1.604" {
		t.Errorf("got %s", got)
	}
}

// The LLM is told IndexLabels when labelling a document and SearchLabels when
// labelling a query, as an average; every label it returns is kept (labels
// dropped for being too long aside).
func TestLabelCounts(t *testing.T) {
	opts := Options{IndexLabels: 3, SearchLabels: 6, MaxLabelWords: 1}
	llm := &promptLLM{}
	ctx := context.Background()
	idx := New(llm, opts)
	idx.Add(ctx, "a", "x")
	idx.Search(ctx, "x")
	if !strings.Contains(llm.systems[0], "Return about 3 labels on average") || !strings.Contains(llm.systems[1], "Return about 6 labels on average") {
		t.Errorf("prompts lack the label counts:\n%s\n%s", llm.systems[0], llm.systems[1])
	}

	idx = New(fakeLLM{"x": "a, two words, b, c, d, e, f, g, h"}, opts)
	want := []string{"a", "b", "c", "d", "e", "f", "g", "h"}
	if labels, _ := idx.Add(ctx, "a", "x"); !reflect.DeepEqual(labels, want) {
		t.Errorf("document labels = %v, want every one-word label", labels)
	}
	if _, labels, _ := idx.Search(ctx, "x"); !reflect.DeepEqual(labels, want) {
		t.Errorf("query labels = %v, want every one-word label", labels)
	}
}

// Documents share one prompt and queries another that differs only in the label
// count; neither lists existing labels.
func TestPromptPerPurpose(t *testing.T) {
	llm := &promptLLM{}
	idx := New(llm, testOpts)
	ctx := context.Background()
	idx.Add(ctx, "a", "first")
	idx.Add(ctx, "b", "second")
	idx.Search(ctx, "query")
	doc, query := ai.Prompt(testOpts.IndexLabels, 1), ai.Prompt(testOpts.SearchLabels, 1)
	if llm.systems[0] != doc || llm.systems[1] != doc || llm.systems[2] != query {
		t.Errorf("prompts = %q", llm.systems)
	}
}

// Add, Search and Remove running at once must not race (run with -race).
func TestConcurrentAccess(t *testing.T) {
	idx := New(fakeLLM{"doc": "x, y", "q": "x, y"}, testOpts)
	ctx := context.Background()
	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		id := fmt.Sprint("d", i)
		wg.Add(3)
		go func() { defer wg.Done(); idx.Add(ctx, id, "doc") }()
		go func() { defer wg.Done(); idx.Search(ctx, "q") }()
		go func() { defer wg.Done(); idx.Remove(id) }()
	}
	wg.Wait()
}

// Search returns at most Options.MaxResults documents.
func TestSearchLimit(t *testing.T) {
	llm := fakeLLM{"q": "x"}
	for i := 0; i < testOpts.MaxResults+50; i++ {
		llm[fmt.Sprint("d", i)] = "x"
	}
	idx := New(llm, testOpts)
	ctx := context.Background()
	for id := range llm {
		if id != "q" {
			idx.Add(ctx, id, id)
		}
	}
	res, _, err := idx.Search(ctx, "q")
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != testOpts.MaxResults {
		t.Errorf("got %d results, want %d", len(res), testOpts.MaxResults)
	}
}

// Results under MinRelativeScore (20%) of the best score are dropped. Of 11
// documents a is on 2, b on 1 and z on 9, so a weighs ln(1+9.5/2.5) = 1.569,
// b ln(1+10.5/1.5) = 2.079 and z ln(1+2.5/9.5) = 0.234: "top" (a, b) scores
// 3.648, "keep" (a) 1.569 (43%), "drop" and the fillers (z) 0.234 (6%).
func TestRelativeScoreCutoff(t *testing.T) {
	llm := fakeLLM{"top": "a, b", "keep": "a", "drop": "z", "q": "a, b, z"}
	for i := 0; i < 8; i++ {
		llm[fmt.Sprint("f", i)] = "z"
	}
	idx := New(llm, testOpts)
	ctx := context.Background()
	for id := range llm {
		if id != "q" {
			idx.Add(ctx, id, id)
		}
	}
	res, _, err := idx.Search(ctx, "q")
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 2 || res[0].ID != "top" || res[0].Score != 3.648 || res[1].ID != "keep" || res[1].Score != 1.569 {
		t.Errorf("results = %+v, want [top keep]", res)
	}
}

// MaxLabelWords decides which labels are kept.
func TestParseLabelsMaxWords(t *testing.T) {
	raw := "kettle, Noise Cancelling, usb-c-hub"
	for maxWords, want := range map[int][]string{
		1: {"kettle"},
		2: {"kettle", "noise-cancelling"},
		3: {"kettle", "noise-cancelling", "usb-c-hub"},
	} {
		if got := parseLabels(raw, maxWords); !reflect.DeepEqual(got, want) {
			t.Errorf("parseLabels(%q, %d) = %q, want %q", raw, maxWords, got, want)
		}
	}
}

// MinRelativeScore 0 keeps every match, however low its score.
func TestSearchNoCutoff(t *testing.T) {
	llm := fakeLLM{"top": "a, b, c, d, e, f", "drop": "a", "q": "a, b, c, d, e, f"}
	idx := New(llm, Options{IndexLabels: 15, SearchLabels: 20, MaxLabelWords: 1, MaxResults: 100})
	ctx := context.Background()
	idx.Add(ctx, "top", "top")
	idx.Add(ctx, "drop", "drop")
	res, _, err := idx.Search(ctx, "q")
	if err != nil || len(res) != 2 {
		t.Fatalf("results = %+v, err %v; want both documents", res, err)
	}
}

// recordLLM answers by exact input and records every system prompt.
type recordLLM struct {
	answers map[string]string
	systems []string
}

func (r *recordLLM) Complete(_ context.Context, system, user string) (string, error) {
	r.systems = append(r.systems, system)
	return r.answers[user], nil
}

// With SendExistingLabels the prompt carries every label already in the index,
// most used first (ties by name); without it the prompt never does.
func TestSendExistingLabels(t *testing.T) {
	answers := map[string]string{"a": "rare, common", "b": "common, other", "c": "common", "q": "common"}
	ctx := context.Background()

	on := &recordLLM{answers: answers}
	idx := New(on, Options{IndexLabels: 15, SearchLabels: 20, MaxLabelWords: 1, MaxResults: 100, SendExistingLabels: true})
	idx.Add(ctx, "a", "a")
	idx.Add(ctx, "b", "b")
	idx.Add(ctx, "c", "c")
	idx.Search(ctx, "q")
	// The first document sees an empty index, later ones see the labels so far.
	if !strings.Contains(on.systems[0], "(none yet)") {
		t.Errorf("first prompt should say the index is empty:\n%s", on.systems[0])
	}
	if !strings.Contains(on.systems[1], "most used first:\ncommon, rare\n") { // 1 doc each: by name
		t.Errorf("second prompt lacks the labels:\n%s", on.systems[1])
	}
	if !strings.Contains(on.systems[2], "most used first:\ncommon, other, rare\n") { // common has 2 docs
		t.Errorf("third prompt not ordered by doc count:\n%s", on.systems[2])
	}
	if !strings.Contains(on.systems[3], "most used first:\ncommon, other, rare\n") { // the search query too
		t.Errorf("search prompt lacks the labels:\n%s", on.systems[3])
	}

	off := &recordLLM{answers: answers}
	idx = New(off, Options{IndexLabels: 15, SearchLabels: 20, MaxLabelWords: 1})
	idx.Add(ctx, "a", "a")
	idx.Add(ctx, "b", "b")
	idx.Search(ctx, "q")
	want := []string{ai.Prompt(15, 1), ai.Prompt(15, 1), ai.Prompt(20, 1)} // two documents, then the query
	for i, s := range off.systems {
		if s != want[i] {
			t.Errorf("prompt %d without the flag must be the plain prompt:\n%s", i, s)
		}
	}
}

// A singular and its plural get the same key, whatever singular made of them,
// so they match each other.
func TestLabelKey(t *testing.T) {
	for _, pair := range [][2]string{
		{"movie", "movies"}, {"cookie", "cookies"}, {"hoodie", "hoodies"}, {"watch", "watches"},
		{"box", "boxes"}, {"glass", "glasses"}, {"battery", "batteries"}, {"key", "keys"},
		{"bus", "buses"}, {"shoe", "shoes"}, {"noise-cancelling", "noise-cancellings"},
	} {
		a, b := labelKey(singular(pair[0])), labelKey(singular(pair[1]))
		if a != b {
			t.Errorf("%s -> %s but %s -> %s", pair[0], a, pair[1], b)
		}
	}
}

func TestSearchMatchesPlural(t *testing.T) {
	idx := New(fakeLLM{"doc": "movies, hoodies, watches", "q": "movie, watch"}, testOpts)
	ctx := context.Background()
	idx.Add(ctx, "a", "doc")
	res, _, err := idx.Search(ctx, "q")
	if err != nil || len(res) != 1 || res[0].ID != "a" {
		t.Fatalf("results = %+v, err %v; want doc a", res, err)
	}
	if got := idx.existingLabels(); !reflect.DeepEqual(got, []string{"hoody", "movy", "watche"}) {
		t.Errorf("existingLabels = %v", got)
	}
}

// The ways models format a label list beyond plain "a, b, c".
func TestParseLabelsFormats(t *testing.T) {
	want := []string{"kitchen", "kettle", "electric"}
	for _, raw := range []string{
		"1. kitchen\n2. kettle\n3. electric",
		"1) Kitchen\n2) Kettle\n3) Electric.",
		"Labels: kitchen, kettle, electric",
		"Here are the labels:\nkitchen; kettle; electric",
		"kitchen | kettle | electric",
		`["kitchen", "kettle", "electric"]`,
		`{"labels": ["kitchen", "kettle", "electric"]}`,
		"<think>\nthe user wants labels, maybe kitchen, appliance</think>\nkitchen, kettle, electric",
		"kitchen, kettle and electric",
		"kitchen, kettle, and electric",
		"**kitchen**, #kettle, (electric)",
		"kitchen kettle electric", // fallback: space separated
		"kitchen, kettles, kettle, electric",
	} {
		if got := parseLabels(raw, 1); !reflect.DeepEqual(got, want) {
			t.Errorf("parseLabels(%q) = %q, want %q", raw, got, want)
		}
	}
	if got := parseLabels("4k, 3d, 10. tv", 1); !reflect.DeepEqual(got, []string{"4k", "3d", "tv"}) {
		t.Errorf("numbers that are not list numbering must stay: %q", got)
	}
	// The fallback only runs when the normal split finds nothing.
	if got := parseLabels("kitchen, noise cancelling", 1); !reflect.DeepEqual(got, []string{"kitchen"}) {
		t.Errorf("got %q", got)
	}
}

// blockLLM answers "x" once release is closed, telling started when it is called.
type blockLLM struct{ started, release chan struct{} }

func (b blockLLM) Complete(context.Context, string, string) (string, error) {
	b.started <- struct{}{}
	<-b.release
	return "x", nil
}

// A Remove or a newer Add while an Add waits for the LLM wins: the waiting Add
// stores nothing and returns ErrConflict.
func TestAddLosesToLaterRemove(t *testing.T) {
	llm := blockLLM{make(chan struct{}), make(chan struct{})}
	idx := New(llm, testOpts)
	errc := make(chan error)
	go func() { _, err := idx.Add(context.Background(), "a", "doc"); errc <- err }()
	<-llm.started
	idx.Remove("a")
	close(llm.release)
	if err := <-errc; err != ErrConflict {
		t.Fatalf("err = %v, want ErrConflict", err)
	}
	if _, ok := idx.Get("a"); ok || len(idx.pending) != 0 {
		t.Errorf("removed document came back or pending leaked: %v", idx.pending)
	}

	llm = blockLLM{make(chan struct{}), make(chan struct{})}
	idx = New(llm, testOpts)
	go func() { _, err := idx.Add(context.Background(), "a", "old"); errc <- err }()
	<-llm.started
	go func() { _, err := idx.Add(context.Background(), "a", "new"); errc <- err }()
	<-llm.started
	close(llm.release)
	errs := []error{<-errc, <-errc}
	if !slices.Contains(errs, ErrConflict) || !slices.Contains(errs, nil) {
		t.Fatalf("errs = %v, want one nil and one ErrConflict", errs)
	}
	if e, _ := idx.Get("a"); e.Content != "new" {
		t.Errorf("content = %q, want the newer Add", e.Content)
	}
}

func TestGetList(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()
	idx.Add(ctx, "b", "sony headphones")
	idx.Add(ctx, "a", "coffee beans")
	idx.Add(ctx, "c", "bose earbuds")
	if e, ok := idx.Get("b"); !ok || e.Content != "sony headphones" || !reflect.DeepEqual(e.Labels, []string{"audio", "headphone"}) {
		t.Errorf("Get = %+v %v", e, ok)
	}
	if _, ok := idx.Get("zz"); ok {
		t.Error("Get of a missing id must report false")
	}
	page, total := idx.List(1, 5)
	if total != 3 || len(page) != 2 || page[0].ID != "b" || page[1].ID != "c" {
		t.Errorf("List(1, 5) = %+v, %d", page, total)
	}
	if page, _ := idx.List(10, 5); len(page) != 0 {
		t.Errorf("List past the end = %+v", page)
	}
}

// The scoring example: 5 documents, query labels audio (d1, d2, d3), earphone
// (d2) and speaker (d2, d3, d4). audio and speaker weigh ln(1+2.5/3.5) = 0.539,
// earphone ln(1+4.5/1.5) = 1.386, and a document sums the labels it has.
func TestScoreIsSumOfIDF(t *testing.T) {
	llm := fakeLLM{"q": "audio, earphone, speaker", "d1": "audio", "d2": "audio, earphone, speaker", "d3": "audio, speaker", "d4": "speaker", "d5": "kitchen"}
	idx := New(llm, Options{IndexLabels: 15, SearchLabels: 15, MaxLabelWords: 1, MaxResults: 100})
	ctx := context.Background()
	for _, id := range []string{"d1", "d2", "d3", "d4", "d5"} {
		idx.Add(ctx, id, id)
	}
	res, _, err := idx.Search(ctx, "q")
	if err != nil {
		t.Fatal(err)
	}
	got := fmt.Sprint(res[0].ID, res[0].Score, " ", res[1].ID, res[1].Score, " ", res[2].ID, res[2].Score, " ", res[3].ID, res[3].Score, " ", len(res))
	if want := "d22.464 d31.078 d10.539 d40.539 4"; got != want { // d5 shares nothing
		t.Errorf("got %s, want %s", got, want)
	}
}
