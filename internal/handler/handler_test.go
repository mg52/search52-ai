package handler

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mg52/search52-ai/internal/index"
)

// fakeLLM labels every text by its first word, e.g. "audio gear" -> ["audio"].
type fakeLLM struct{}

func (fakeLLM) Complete(_ context.Context, _, user string) (string, error) {
	return strings.Fields(user)[0], nil
}

func do(t *testing.T, method, path, body string) *httptest.ResponseRecorder {
	t.Helper()
	h := New(index.New(fakeLLM{}, index.Options{IndexLabels: 15, SearchLabels: 20, MaxLabelWords: 1, MaxResults: 100}), testHandlerOpts)
	return doWith(t, h, method, path, body)
}

func doWith(t *testing.T, h *Handler, method, path, body string) *httptest.ResponseRecorder {
	t.Helper()
	w := httptest.NewRecorder()
	h.Routes().ServeHTTP(w, httptest.NewRequest(method, path, strings.NewReader(body)))
	return w
}

func TestCreateDocumentValidation(t *testing.T) {
	for _, body := range []string{`{"content": "audio gear"}`, `{"id": "a"}`, `not json`} {
		if w := do(t, "POST", "/documents", body); w.Code != http.StatusBadRequest {
			t.Errorf("body %q: status = %d, want 400", body, w.Code)
		}
	}
}

func TestIndexSearchDelete(t *testing.T) {
	h := New(index.New(fakeLLM{}, index.Options{IndexLabels: 15, SearchLabels: 20, MaxLabelWords: 1, MaxResults: 100}), testHandlerOpts)
	if w := doWith(t, h, "POST", "/documents", `{"id": "a", "content": "audio gear"}`); w.Code != http.StatusCreated {
		t.Fatalf("create: %d %s", w.Code, w.Body)
	}
	w := doWith(t, h, "POST", "/documents/batch", `{"documents": [{"id": "b", "content": "audio cable"}, {"id": "c", "content": "coffee beans"}, {"content": "no id"}]}`)
	if w.Code != http.StatusCreated || !strings.Contains(w.Body.String(), `"indexed":2`) || !strings.Contains(w.Body.String(), `"failed":1`) {
		t.Fatalf("batch: %d %s", w.Code, w.Body)
	}

	w = doWith(t, h, "POST", "/search", `{"q": "audio please"}`)
	var resp struct {
		Documents []struct{ ID, Content string }
	}
	json.Unmarshal(w.Body.Bytes(), &resp)
	if len(resp.Documents) != 2 || resp.Documents[0].ID != "a" || resp.Documents[0].Content != "audio gear" || resp.Documents[1].ID != "b" {
		t.Fatalf("search: %d %s", w.Code, w.Body)
	}

	if w := doWith(t, h, "DELETE", "/documents/a", ""); w.Code != http.StatusNoContent {
		t.Errorf("delete: %d", w.Code)
	}
	if w := doWith(t, h, "DELETE", "/documents/a", ""); w.Code != http.StatusNotFound {
		t.Errorf("second delete: %d, want 404", w.Code)
	}
}

func TestSearchRequiresQuery(t *testing.T) {
	if w := do(t, "POST", "/search", `{"q": ""}`); w.Code != http.StatusBadRequest {
		t.Errorf("status = %d, want 400", w.Code)
	}
}

var testHandlerOpts = Options{MaxBodyBytes: 1 << 20, MaxBatchDocuments: 100}

// failLLM fails like an upstream API whose error body must not reach the client.
type failLLM struct{}

func (failLLM) Complete(context.Context, string, string) (string, error) {
	return "", errors.New("API error 401: secret-upstream-detail")
}

func TestGuards(t *testing.T) {
	for _, body := range []string{`{"id": " ", "content": "audio"}`, `{"id": "a", "content": " \n\t"}`} {
		if w := do(t, "POST", "/documents", body); w.Code != http.StatusBadRequest {
			t.Errorf("blank field %s: status = %d, want 400", body, w.Code)
		}
	}
	if w := do(t, "POST", "/search", `{"q": "   "}`); w.Code != http.StatusBadRequest {
		t.Errorf("blank q: status = %d, want 400", w.Code)
	}

	h := New(index.New(fakeLLM{}, index.Options{IndexLabels: 5, SearchLabels: 5, MaxLabelWords: 1, MaxResults: 10}),
		Options{MaxBodyBytes: 100, MaxBatchDocuments: 2})
	if w := doWith(t, h, "POST", "/documents", `{"id": "a", "content": "`+strings.Repeat("x", 200)+`"}`); w.Code != http.StatusRequestEntityTooLarge {
		t.Errorf("big body: status = %d, want 413", w.Code)
	}
	if w := doWith(t, h, "POST", "/documents/batch", `{"documents": [{"id":"a","content":"b"},{"id":"b","content":"b"},{"id":"c","content":"b"}]}`); w.Code != http.StatusRequestEntityTooLarge {
		t.Errorf("big batch: status = %d, want 413", w.Code)
	}
}

func TestUpstreamFailure(t *testing.T) {
	h := New(index.New(failLLM{}, index.Options{IndexLabels: 5, SearchLabels: 5, MaxLabelWords: 1, MaxResults: 10}), testHandlerOpts)
	for _, c := range []struct{ method, path, body string }{
		{"POST", "/documents", `{"id": "a", "content": "audio"}`},
		{"POST", "/documents/batch", `{"documents": [{"id": "a", "content": "audio"}]}`},
		{"POST", "/search", `{"q": "audio"}`},
	} {
		w := doWith(t, h, c.method, c.path, c.body)
		if w.Code != http.StatusBadGateway || strings.Contains(w.Body.String(), "secret") {
			t.Errorf("%s: %d %s; want 502 without the upstream body", c.path, w.Code, w.Body)
		}
	}
	// Only invalid documents: the client's fault.
	if w := doWith(t, h, "POST", "/documents/batch", `{"documents": [{"id": "a"}]}`); w.Code != http.StatusBadRequest {
		t.Errorf("invalid batch: %d, want 400", w.Code)
	}
}

func TestGetAndListDocuments(t *testing.T) {
	h := New(index.New(fakeLLM{}, index.Options{IndexLabels: 5, SearchLabels: 5, MaxLabelWords: 1, MaxResults: 10}), testHandlerOpts)
	doWith(t, h, "POST", "/documents/batch", `{"documents": [{"id": "b", "content": "audio cable"}, {"id": "a", "content": "coffee beans"}]}`)

	w := doWith(t, h, "GET", "/documents/b", "")
	if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"labels":["audio"]`) || !strings.Contains(w.Body.String(), `"content":"audio cable"`) {
		t.Errorf("get: %d %s", w.Code, w.Body)
	}
	if w := doWith(t, h, "GET", "/documents/zz", ""); w.Code != http.StatusNotFound {
		t.Errorf("get missing: %d, want 404", w.Code)
	}

	var list struct {
		Total     int
		Documents []struct{ ID string }
	}
	w = doWith(t, h, "GET", "/documents?offset=1&limit=1", "")
	json.Unmarshal(w.Body.Bytes(), &list)
	if w.Code != http.StatusOK || list.Total != 2 || len(list.Documents) != 1 || list.Documents[0].ID != "b" {
		t.Errorf("list: %d %s", w.Code, w.Body)
	}
	for _, q := range []string{"limit=0", "limit=5000", "offset=-1", "limit=x"} {
		if w := doWith(t, h, "GET", "/documents?"+q, ""); w.Code != http.StatusBadRequest {
			t.Errorf("list ?%s: %d, want 400", q, w.Code)
		}
	}
}
