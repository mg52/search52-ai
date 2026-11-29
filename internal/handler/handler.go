package handler

import (
	"encoding/json"
	"errors"
	"log"
	"net/http"
	"strconv"
	"strings"

	"github.com/mg52/search52-ai/internal/index"
)

// Options are the request guards. Both fields are required: config.Load
// supplies the defaults.
type Options struct {
	// MaxBodyBytes is the largest request body accepted (413 above it).
	MaxBodyBytes int64
	// MaxBatchDocuments is the most documents one batch request may carry.
	MaxBatchDocuments int
}

type Handler struct {
	idx  *index.Index
	opts Options
}

func New(idx *index.Index, opts Options) *Handler {
	return &Handler{idx: idx, opts: opts}
}

func (h *Handler) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /documents", h.createDocument)
	mux.HandleFunc("POST /documents/batch", h.batchDocuments)
	mux.HandleFunc("GET /documents", h.listDocuments)
	mux.HandleFunc("GET /documents/{id}", h.getDocument)
	mux.HandleFunc("DELETE /documents/{id}", h.deleteDocument)
	mux.HandleFunc("POST /search", h.search)
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		jsonResponse(w, map[string]string{"status": "ok"}, http.StatusOK)
	})
	return http.MaxBytesHandler(mux, h.opts.MaxBodyBytes)
}

type documentReq struct {
	ID      string `json:"id"`
	Content string `json:"content"`
}

func (d documentReq) validate() string {
	if strings.TrimSpace(d.ID) == "" {
		return "id is required"
	}
	if strings.TrimSpace(d.Content) == "" {
		return "content is required"
	}
	return ""
}

// decode reads the JSON body into v, answering 413 or 400 itself when it can't.
func decode(w http.ResponseWriter, r *http.Request, v any) bool {
	err := json.NewDecoder(r.Body).Decode(v)
	var tooBig *http.MaxBytesError
	switch {
	case errors.As(err, &tooBig):
		jsonError(w, "request body too large", http.StatusRequestEntityTooLarge)
	case err != nil:
		jsonError(w, "invalid request body", http.StatusBadRequest)
	default:
		return true
	}
	return false
}

// failure turns an index error into what the client may see. The full error can
// hold the LLM's reply or its API error body, so it is only logged.
func failure(err error) (string, int) {
	switch {
	case errors.Is(err, index.ErrConflict):
		return err.Error(), http.StatusConflict
	case errors.Is(err, index.ErrNoLabels):
		return index.ErrNoLabels.Error(), http.StatusBadGateway
	}
	return "LLM call failed", http.StatusBadGateway
}

func (h *Handler) createDocument(w http.ResponseWriter, r *http.Request) {
	var req documentReq
	if !decode(w, r, &req) {
		return
	}
	if msg := req.validate(); msg != "" {
		jsonError(w, msg, http.StatusBadRequest)
		return
	}
	labels, err := h.idx.Add(r.Context(), req.ID, req.Content)
	if err != nil {
		log.Printf("handler: add %s: %v", req.ID, err)
		msg, status := failure(err)
		jsonError(w, "labeling failed: "+msg, status)
		return
	}
	jsonResponse(w, map[string]any{"id": req.ID, "content": req.Content, "labels": labels}, http.StatusCreated)
}

type batchError struct {
	ID    string `json:"id"`
	Error string `json:"error"`
}

// batchDocuments indexes many documents in one request. Individual failures
// are collected and reported without aborting the rest of the batch. When
// nothing is indexed the status says why: 400 if every document was invalid,
// otherwise the status of the last LLM failure (502, or 409).
func (h *Handler) batchDocuments(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Documents []documentReq `json:"documents"`
	}
	if !decode(w, r, &req) {
		return
	}
	if len(req.Documents) == 0 {
		jsonError(w, "documents is required", http.StatusBadRequest)
		return
	}
	if len(req.Documents) > h.opts.MaxBatchDocuments {
		jsonError(w, "too many documents, at most "+strconv.Itoa(h.opts.MaxBatchDocuments)+" per batch", http.StatusRequestEntityTooLarge)
		return
	}

	indexed := 0
	errs := []batchError{}
	failStatus := http.StatusBadRequest
	for _, d := range req.Documents {
		if msg := d.validate(); msg != "" {
			errs = append(errs, batchError{ID: d.ID, Error: msg})
			continue
		}
		if _, err := h.idx.Add(r.Context(), d.ID, d.Content); err != nil {
			log.Printf("handler: batch add %s: %v", d.ID, err)
			var msg string
			msg, failStatus = failure(err)
			errs = append(errs, batchError{ID: d.ID, Error: msg})
			continue
		}
		indexed++
	}

	status := http.StatusCreated
	if indexed == 0 {
		status = failStatus
	}
	jsonResponse(w, map[string]any{"indexed": indexed, "failed": len(errs), "errors": errs}, status)
}

func (h *Handler) getDocument(w http.ResponseWriter, r *http.Request) {
	e, ok := h.idx.Get(r.PathValue("id"))
	if !ok {
		jsonError(w, "document not found", http.StatusNotFound)
		return
	}
	jsonResponse(w, e, http.StatusOK)
}

// listDocuments pages through the documents by id: ?offset=0&limit=100.
func (h *Handler) listDocuments(w http.ResponseWriter, r *http.Request) {
	offset, ok1 := queryInt(r, "offset", 0, 0)
	limit, ok2 := queryInt(r, "limit", 100, 1)
	if !ok1 || !ok2 || limit > 1000 {
		jsonError(w, "offset must be >= 0 and limit 1 to 1000", http.StatusBadRequest)
		return
	}
	docs, total := h.idx.List(offset, limit)
	jsonResponse(w, map[string]any{"total": total, "offset": offset, "limit": limit, "documents": docs}, http.StatusOK)
}

// queryInt reads an integer query parameter of at least lo, or def when absent.
func queryInt(r *http.Request, name string, def, lo int) (int, bool) {
	v := r.URL.Query().Get(name)
	if v == "" {
		return def, true
	}
	n, err := strconv.Atoi(v)
	return n, err == nil && n >= lo
}

func (h *Handler) deleteDocument(w http.ResponseWriter, r *http.Request) {
	if !h.idx.Remove(r.PathValue("id")) {
		jsonError(w, "document not found", http.StatusNotFound)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (h *Handler) search(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Q string `json:"q"`
	}
	if !decode(w, r, &req) {
		return
	}
	if strings.TrimSpace(req.Q) == "" {
		jsonError(w, "q is required", http.StatusBadRequest)
		return
	}
	docs, labels, err := h.idx.Search(r.Context(), req.Q)
	if err != nil {
		log.Printf("handler: search error: %v", err)
		msg, status := failure(err)
		jsonError(w, "search failed: "+msg, status)
		return
	}
	jsonResponse(w, map[string]any{"labels": labels, "documents": docs}, http.StatusOK)
}

func jsonResponse(w http.ResponseWriter, data any, status int) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(data)
}

func jsonError(w http.ResponseWriter, msg string, status int) {
	jsonResponse(w, map[string]string{"error": msg}, status)
}
