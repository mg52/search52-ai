package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// LLMClient calls an OpenAI-compatible /chat/completions endpoint.
type LLMClient struct {
	baseURL string
	apiKey  string
	model   string
	http    *http.Client

	// Timeout limits one attempt. Chat completions can run far longer than
	// embeddings, especially against local/self-hosted reasoning models whose
	// generation time is large and highly variable, so the default is generous.
	Timeout time.Duration
	// MaxAttempts is how many times a call is tried in total; only transient
	// failures (network, 5xx, 408, 429) are retried, with exponential backoff.
	MaxAttempts int
	// ReasoningEffort is sent as "reasoning_effort". "none" switches off
	// chain-of-thought output on reasoning models (OpenAI o-series, Qwen3/3.5
	// via Ollama): the labelling prompt is a fixed task, so reasoning tokens
	// only add latency. Empty omits the field, for endpoints that reject it.
	ReasoningEffort string
	// Temperature is the sampling temperature. 0 makes the labels as repeatable
	// as the model allows, which matters because documents and queries must end
	// up with the same label vocabulary. It is always sent, 0 included.
	Temperature float64
	// MaxTokens limits the length of one reply, sent as "max_tokens" (<= 0 omits
	// it). A label list is short, so this mostly stops a model that never ends the
	// list (a repetition loop) from running for minutes.
	MaxTokens int
}

// NewLLMClient returns a client with the defaults: 10 minute timeout, 3
// attempts, reasoning effort "none", temperature 0, 300 max tokens. Set the
// exported fields to change them. A trailing "/" on baseURL is ignored.
func NewLLMClient(baseURL, apiKey, model string) *LLMClient {
	return &LLMClient{
		baseURL:         strings.TrimRight(baseURL, "/"),
		apiKey:          apiKey,
		model:           model,
		http:            &http.Client{},
		Timeout:         10 * time.Minute,
		MaxAttempts:     3,
		ReasoningEffort: "none",
		MaxTokens:       300,
	}
}

type chatRequest struct {
	Model           string        `json:"model"`
	Messages        []chatMessage `json:"messages"`
	ReasoningEffort string        `json:"reasoning_effort,omitempty"`
	// No omitempty: temperature 0 must be sent, or the server uses its own default.
	Temperature float64 `json:"temperature"`
	MaxTokens   int     `json:"max_tokens,omitempty"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
}

// Complete sends a system/user message pair and returns the model's raw text
// response, retrying transient failures with exponential backoff.
func (c *LLMClient) Complete(ctx context.Context, system, user string) (string, error) {
	req := chatRequest{
		Model: c.model,
		Messages: []chatMessage{
			{Role: "system", Content: system},
			{Role: "user", Content: user},
		},
		ReasoningEffort: c.ReasoningEffort,
		Temperature:     c.Temperature,
		MaxTokens:       c.MaxTokens,
	}
	var resp chatResponse
	err := retry(ctx, c.MaxAttempts, func() error {
		ctx, cancel := context.WithTimeout(ctx, c.Timeout)
		defer cancel()
		return c.post(ctx, req, &resp)
	})
	if err != nil {
		return "", err
	}
	if len(resp.Choices) == 0 {
		return "", fmt.Errorf("empty choices in LLM response")
	}
	content := resp.Choices[0].Message.Content
	if resp.Choices[0].FinishReason == "length" {
		// Cut off by MaxTokens: the last label may be half written, so drop
		// everything after the last separator parseLabels knows (or the last
		// space, for a space separated reply).
		i := strings.LastIndexAny(content, ",;|\n")
		if i < 0 {
			i = strings.LastIndexAny(content, " \t")
		}
		content = content[:max(i, 0)]
	}
	return content, nil
}

// post sends body as JSON to the chat endpoint and decodes the reply into out.
func (c *LLMClient) post(ctx context.Context, body, out any) error {
	data, err := json.Marshal(body)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/chat/completions", bytes.NewReader(data))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}

	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 2048)) // enough for a log line
		return &apiError{status: resp.StatusCode, body: string(b), retryAfter: retryAfter(resp.Header.Get("Retry-After"))}
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

type apiError struct {
	status     int
	body       string
	retryAfter time.Duration // from the Retry-After header, 0 when absent
}

// retryAfter reads a Retry-After header: seconds or an HTTP date.
func retryAfter(v string) time.Duration {
	if s, err := strconv.Atoi(v); err == nil {
		return time.Duration(max(s, 0)) * time.Second
	}
	if t, err := http.ParseTime(v); err == nil {
		return max(time.Until(t), 0)
	}
	return 0
}

func (e *apiError) Error() string {
	return fmt.Sprintf("API error %d: %s", e.status, e.body)
}

// retryable reports whether an attempt is worth repeating: network failures
// and transient statuses (5xx, 408, 429) are; other 4xx responses (bad
// request, auth, missing model) will fail identically every time.
func retryable(err error) bool {
	var ae *apiError
	if errors.As(err, &ae) {
		return ae.status >= 500 || ae.status == http.StatusRequestTimeout || ae.status == http.StatusTooManyRequests
	}
	return true
}

// maxRetryWait caps the wait between two attempts. A server whose Retry-After
// asks for longer is not retried: the caller would hang for too long.
const maxRetryWait = time.Minute

// retry calls fn up to attempts times (at least once), waiting 1s, 2s, 4s...
// (at most maxRetryWait) between tries, or what the server's Retry-After says,
// and stops early on success or an error that is not retryable.
func retry(ctx context.Context, attempts int, fn func() error) error {
	for i := 0; ; i++ {
		err := fn()
		if err == nil || !retryable(err) || i+1 >= attempts {
			return err
		}
		wait := min(time.Second<<min(i, 10), maxRetryWait)
		if ae := (*apiError)(nil); errors.As(err, &ae) && ae.retryAfter > 0 {
			if ae.retryAfter > maxRetryWait {
				return err
			}
			wait = ae.retryAfter
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(wait):
		}
	}
}
