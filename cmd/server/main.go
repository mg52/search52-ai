package main

import (
	"log"
	"net/http"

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
		IndexLabels:        index.LabelRange{Min: cfg.LLMMinLabelsForIndex, Max: cfg.LLMMaxLabelsForIndex},
		SearchLabels:       index.LabelRange{Min: cfg.LLMMinLabelsForSearch, Max: cfg.LLMMaxLabelsForSearch},
		MaxLabelWords:      cfg.LLMMaxLabelWords,
		SendExistingLabels: cfg.LLMSendExistingLabels,
		MinLabelDocs:       cfg.MinLabelDocs,
		MinRelativeScore:   cfg.MinRelativeScore,
		MaxResults:         cfg.MaxResults,
	})

	addr := ":" + cfg.Port
	log.Printf("listening on %s", addr)
	if err := http.ListenAndServe(addr, handler.New(idx).Routes()); err != nil {
		log.Fatalf("server: %v", err)
	}
}
