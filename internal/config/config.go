package config

import (
	"cmp"
	"errors"
	"fmt"
	"os"
	"strconv"
	"time"
)

// Config is read from environment variables by Load. Each field names its
// variable; README.md has the same table. Everything the LLM is asked or
// configured to do starts with LLM_.
type Config struct {
	// PORT: HTTP port the server listens on.
	Port string
	// MAX_BODY_BYTES: largest request body accepted; bigger ones get 413.
	MaxBodyBytes int
	// MAX_BATCH_DOCUMENTS: most documents one /documents/batch request may carry.
	// The batch is labelled one LLM call at a time, so this also bounds how long
	// one request can run.
	MaxBatchDocuments int
	// SHUTDOWN_TIMEOUT: on SIGINT/SIGTERM, how long requests still running may
	// take to finish before the server exits anyway.
	ShutdownTimeout time.Duration

	// LLM_BASE_URL (required): base URL of the OpenAI-compatible chat endpoint,
	// e.g. http://localhost:11434/v1 for Ollama.
	LLMBaseURL string
	// LLM_MODEL (required): chat model name, e.g. qwen3.5:9b.
	LLMModel string
	// LLM_API_KEY (optional): sent as a bearer token; omit for unauthenticated
	// endpoints (Ollama accepts any value).
	LLMAPIKey string
	// LLM_TIMEOUT: time limit for one LLM call attempt, as a Go duration
	// ("90s", "10m"). Local reasoning models can be slow, so keep it generous.
	LLMTimeout time.Duration
	// LLM_MAX_ATTEMPTS: how many times an LLM call is tried in total. Only
	// transient failures (network errors, 5xx, 408, 429) are retried, with
	// exponential backoff; 1 disables retries.
	LLMMaxAttempts int
	// LLM_REASONING_EFFORT: value of the "reasoning_effort" request field.
	// "none" turns off chain-of-thought on reasoning models (Qwen3/3.5 via Ollama,
	// OpenAI o-series), which only adds latency for this task. Set it to an empty
	// string to leave the field out, for endpoints that reject it.
	LLMReasoningEffort string
	// LLM_TEMPERATURE: sampling temperature (0 to 2). 0 keeps the labels as
	// repeatable as the model allows, so the same text gets the same labels.
	LLMTemperature float64
	// LLM_MAX_TOKENS: most tokens one LLM reply may have, sent as "max_tokens".
	// A label list is short (about 3 tokens per label), so this is a safety net:
	// it stops a model that never ends the list from running for minutes. If a
	// reply is cut off, its last, possibly half written label is dropped. Keep it
	// well above AVG_LLM_LABEL_FOR_INDEX x 6.
	LLMMaxTokens int
	// AVG_LLM_LABEL_FOR_INDEX: how many labels the LLM is told to give, on
	// average, for a document being indexed (fewer for a short text, more for a
	// detailed one). Only a hint: every label it returns is stored.
	AvgLLMLabelForIndex int
	// AVG_LLM_LABEL_FOR_SEARCH: the same for a search query. Queries are short,
	// and every extra query label can pull in unrelated documents, so keep it low.
	AvgLLMLabelForSearch int
	// LLM_MAX_LABEL_WORDS: most words in one label. With 1 the LLM is asked for
	// single words and any longer label is ignored. Words are split on spaces,
	// underscores and hyphens.
	LLMMaxLabelWords int
	// LLM_SEND_EXISTING_LABELS: true or false. When true, every labelling call (for
	// documents and for search queries) also gets the labels the index already
	// has, most used first, and the LLM is told to reuse them instead of inventing
	// synonyms. That makes the vocabulary more consistent but the prompt grows with
	// the index (it carries every label), so each call gets slower and costlier.
	LLMSendExistingLabels bool

	// MIN_RELATIVE_SCORE: search results scoring less than this fraction of the
	// best result are dropped (0 to 1; 0.4 = under 40% of the top score). The best
	// result always stays. 0 keeps every match.
	MinRelativeScore float64
	// MAX_RESULTS: most documents one search returns, best first.
	MaxResults int
}

// Load reads the configuration and reports every invalid or missing variable at once.
func Load() (*Config, error) {
	c := &Config{
		Port:                 cmp.Or(os.Getenv("PORT"), "8080"),
		MaxBodyBytes:         1 << 20,
		MaxBatchDocuments:    100,
		ShutdownTimeout:      30 * time.Second,
		LLMBaseURL:           os.Getenv("LLM_BASE_URL"),
		LLMModel:             os.Getenv("LLM_MODEL"),
		LLMAPIKey:            os.Getenv("LLM_API_KEY"),
		LLMTimeout:           10 * time.Minute,
		LLMMaxAttempts:       3,
		LLMReasoningEffort:   "none",
		LLMMaxTokens:         300,
		AvgLLMLabelForIndex:  8,
		AvgLLMLabelForSearch: 4,
		LLMMaxLabelWords:     1,
		MinRelativeScore:     0.4,
		MaxResults:           100,
	}
	if v, ok := os.LookupEnv("LLM_REASONING_EFFORT"); ok {
		c.LLMReasoningEffort = v // empty is allowed: it omits the field
	}
	err := errors.Join(
		required("LLM_BASE_URL", c.LLMBaseURL),
		required("LLM_MODEL", c.LLMModel),
		positiveInt("MAX_BODY_BYTES", &c.MaxBodyBytes),
		positiveInt("MAX_BATCH_DOCUMENTS", &c.MaxBatchDocuments),
		duration("SHUTDOWN_TIMEOUT", &c.ShutdownTimeout),
		duration("LLM_TIMEOUT", &c.LLMTimeout),
		positiveInt("LLM_MAX_ATTEMPTS", &c.LLMMaxAttempts),
		number("LLM_TEMPERATURE", &c.LLMTemperature, 0, 2),
		positiveInt("LLM_MAX_TOKENS", &c.LLMMaxTokens),
		positiveInt("AVG_LLM_LABEL_FOR_INDEX", &c.AvgLLMLabelForIndex),
		positiveInt("AVG_LLM_LABEL_FOR_SEARCH", &c.AvgLLMLabelForSearch),
		positiveInt("LLM_MAX_LABEL_WORDS", &c.LLMMaxLabelWords),
		boolean("LLM_SEND_EXISTING_LABELS", &c.LLMSendExistingLabels),
		number("MIN_RELATIVE_SCORE", &c.MinRelativeScore, 0, 1),
		positiveInt("MAX_RESULTS", &c.MaxResults),
	)
	if err != nil {
		return nil, err
	}
	return c, nil
}

func required(name, value string) error {
	if value == "" {
		return fmt.Errorf("%s is required", name)
	}
	return nil
}

// parse stores the variable name in dst when it is set. A value that does not
// convert, or that valid rejects, is an error saying what was expected.
func parse[T any](name string, dst *T, convert func(string) (T, error), valid func(T) bool, want string) error {
	v := os.Getenv(name)
	if v == "" {
		return nil
	}
	n, err := convert(v)
	if err != nil || !valid(n) {
		return fmt.Errorf("%s must be %s, got %q", name, want, v)
	}
	*dst = n
	return nil
}

func positiveInt(name string, dst *int) error {
	return parse(name, dst, strconv.Atoi, func(n int) bool { return n > 0 }, "a positive integer")
}

func duration(name string, dst *time.Duration) error {
	return parse(name, dst, time.ParseDuration, func(d time.Duration) bool { return d > 0 }, "a positive duration like 90s or 10m")
}

func number(name string, dst *float64, lo, hi float64) error {
	return parse(name, dst, func(s string) (float64, error) { return strconv.ParseFloat(s, 64) },
		func(f float64) bool { return f >= lo && f <= hi }, fmt.Sprintf("a number from %g to %g", lo, hi))
}

func boolean(name string, dst *bool) error {
	return parse(name, dst, strconv.ParseBool, func(bool) bool { return true }, "true or false")
}
