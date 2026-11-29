package main

import (
	"context"
	"errors"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/mg52/search52-ai/internal/ai"
	"github.com/mg52/search52-ai/internal/config"
	"github.com/mg52/search52-ai/internal/handler"
	"github.com/mg52/search52-ai/internal/index"
)

func main() {
	cfg, err := config.Load()
	if err != nil {
		log.Fatalf("config: %v", err)
	}

	llm := ai.NewLLMClient(cfg.LLMBaseURL, cfg.LLMAPIKey, cfg.LLMModel)
	llm.Timeout = cfg.LLMTimeout
	llm.MaxAttempts = cfg.LLMMaxAttempts
	llm.ReasoningEffort = cfg.LLMReasoningEffort
	llm.Temperature = cfg.LLMTemperature
	llm.MaxTokens = cfg.LLMMaxTokens

	idx := index.New(llm, index.Options{
		IndexLabels:        cfg.AvgLLMLabelForIndex,
		SearchLabels:       cfg.AvgLLMLabelForSearch,
		MaxLabelWords:      cfg.LLMMaxLabelWords,
		SendExistingLabels: cfg.LLMSendExistingLabels,
		MinRelativeScore:   cfg.MinRelativeScore,
		MaxResults:         cfg.MaxResults,
	})

	srv := &http.Server{
		Addr:    ":" + cfg.Port,
		Handler: handler.New(idx, handler.Options{MaxBodyBytes: int64(cfg.MaxBodyBytes), MaxBatchDocuments: cfg.MaxBatchDocuments}).Routes(),
		// Slow or stalled clients can't hold connections open. There is no
		// WriteTimeout on purpose: a request waits for LLM calls, which
		// LLM_TIMEOUT x LLM_MAX_ATTEMPTS already bounds per document.
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       time.Minute,
		IdleTimeout:       2 * time.Minute,
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	errc := make(chan error, 1)
	go func() { errc <- srv.ListenAndServe() }()
	log.Printf("listening on %s", srv.Addr)

	select {
	case err := <-errc:
		log.Fatalf("server: %v", err)
	case <-ctx.Done():
	}
	log.Printf("shutting down, waiting up to %s for running requests", cfg.ShutdownTimeout)
	sctx, cancel := context.WithTimeout(context.Background(), cfg.ShutdownTimeout)
	defer cancel()
	if err := srv.Shutdown(sctx); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Printf("shutdown: %v", err)
	}
}
