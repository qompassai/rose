package server

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strconv"
	"sync"
	"time"

	"github.com/gin-gonic/gin"
)

// Ops request accounting.
//
// Every inference request to the generation routes is recorded — model,
// credential label, status, token counts, time to first token, latency —
// in a bounded in-memory log the ops console serves. The log is the
// monitor's per-request table (Strata review mechanism 5: telemetry as a
// table, every metric captioned with what it does not say).
//
// Honesty rules, enforced by construction:
//   - A metric the runner did not report is recorded as nil and renders
//     as "unavailable". Nothing is estimated, interpolated, or zero-
//     filled: zero is a measurement, nil is the absence of one.
//   - Filters are exact equality on typed values. There is no query
//     language, so there is nothing for a filter value to inject into.

const (
	// MaxOpsRequestLogEntries bounds the in-memory request log. When
	// full, the oldest entries are dropped.
	MaxOpsRequestLogEntries = 1024

	// MaxOpsRequestQueryLimit bounds one console request-log query.
	MaxOpsRequestQueryLimit = 1024

	defaultOpsRequestQueryLimit = 100

	// maxOpsMetricCaptureBytes bounds how much response body the
	// accounting middleware retains to extract usage metrics. Metrics
	// ride in the final chunk of a streamed response or the single
	// object of a plain one; if neither survives in the retained tail,
	// the metrics are recorded as unavailable.
	maxOpsMetricCaptureBytes = 64 << 10

	// maxOpsModelCaptureBytes bounds how much request body the
	// accounting middleware reads to learn the requested model. The
	// body is always restored in full for the handler; only the
	// bounded prefix is parsed, so a model field beyond the prefix is
	// recorded as unnamed rather than guessed.
	maxOpsModelCaptureBytes = 256 << 10
)

// OpsRequestRecord is one accounted request. Pointer fields are nil
// when the runner reported nothing for that metric.
type OpsRequestRecord struct {
	Time             time.Time `json:"time"`
	Route            string    `json:"route"`
	Method           string    `json:"method"`
	Model            string    `json:"model"` // the model the response named, else the model the request asked for; empty when neither named one
	KeyID            string    `json:"key_id,omitempty"`
	KeyLabel         string    `json:"key_label"`
	Status           int       `json:"status"`
	PromptTokens     *int      `json:"prompt_tokens"`
	CompletionTokens *int      `json:"completion_tokens"`
	CachedTokens     *int      `json:"cached_tokens"`
	TTFTMillis       *int64    `json:"ttft_ms"`
	LatencyMillis    int64     `json:"latency_ms"`
}

func opsDisplayInt(p *int) string {
	if p == nil {
		return "unavailable"
	}
	return strconv.Itoa(*p)
}

func opsDisplayInt64(p *int64) string {
	if p == nil {
		return "unavailable"
	}
	return strconv.FormatInt(*p, 10)
}

// PromptTokensDisplay renders the count, or "unavailable".
func (r OpsRequestRecord) PromptTokensDisplay() string { return opsDisplayInt(r.PromptTokens) }

// CompletionTokensDisplay renders the count, or "unavailable".
func (r OpsRequestRecord) CompletionTokensDisplay() string {
	return opsDisplayInt(r.CompletionTokens)
}

// CachedTokensDisplay renders the count, or "unavailable".
func (r OpsRequestRecord) CachedTokensDisplay() string { return opsDisplayInt(r.CachedTokens) }

// TTFTDisplay renders the milliseconds, or "unavailable".
func (r OpsRequestRecord) TTFTDisplay() string { return opsDisplayInt64(r.TTFTMillis) }

// ModelDisplay renders the model name, or "unavailable".
func (r OpsRequestRecord) ModelDisplay() string {
	if r.Model == "" {
		return "unavailable"
	}
	return r.Model
}

// opsMetricCaptions is the caption law: every metric the console shows
// carries one line stating what the metric does not say. Captions are
// served with the data so every surface (HTML, JSON, CLI) shows the
// same honesty text.
var opsMetricCaptions = map[string]string{
	"prompt_tokens":     "Prompt tokens are the prompt as the runner tokenized it; the count does not say how much of it the model used well.",
	"completion_tokens": "Completion tokens count what was generated; the count does not say the answer was right or complete.",
	"cached_tokens":     "Cached tokens were served from the runner's prompt cache instead of being reprocessed; reuse does not say the cached context was still the right context.",
	"ttft_ms":           "Time to first token is when the first response byte left this server; it does not say how long the full answer took.",
	"latency_ms":        "Latency runs from request arrival to the final byte on this server, queue wait included; network time to the client is not in it.",
	"queue_depth":       "Queue depth counts requests waiting for a runner on this server; it does not predict how long any of them will wait.",
	"queue_oldest_wait": "Oldest wait is how long the longest-waiting queued request has waited so far; it is not an estimate of the wait still to come.",
	"status":            "Status is the HTTP status this server returned; a 200 does not say the completion was good, only that it was served.",
	"key_label":         "Key label names the credential that made the request; 'none' means no credential was required or presented.",
}

// OpsMetricCaptions returns the caption for every metric the ops
// console reports, keyed by the JSON field name of the metric.
func OpsMetricCaptions() map[string]string {
	out := make(map[string]string, len(opsMetricCaptions))
	for k, v := range opsMetricCaptions {
		out[k] = v
	}
	return out
}

// OpsRequestFilter selects records by exact equality. Empty fields
// match everything; Status, Since, and Until are nil when unused.
type OpsRequestFilter struct {
	Model  string
	KeyID  string
	Status *int
	Since  *time.Time
	Until  *time.Time
	Limit  int
}

type opsRequestLog struct {
	mu      sync.Mutex
	entries []OpsRequestRecord // oldest first
}

func (l *opsRequestLog) add(rec OpsRequestRecord) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.entries = append(l.entries, rec)
	if len(l.entries) > MaxOpsRequestLogEntries {
		kept := make([]OpsRequestRecord, MaxOpsRequestLogEntries)
		copy(kept, l.entries[len(l.entries)-MaxOpsRequestLogEntries:])
		l.entries = kept
	}
}

// query returns matching records, newest first, bounded by the filter's
// limit (defaulted and clamped here so every caller is bounded).
func (l *opsRequestLog) query(f OpsRequestFilter) []OpsRequestRecord {
	limit := f.Limit
	if limit <= 0 {
		limit = defaultOpsRequestQueryLimit
	}
	if limit > MaxOpsRequestQueryLimit {
		limit = MaxOpsRequestQueryLimit
	}

	l.mu.Lock()
	defer l.mu.Unlock()
	out := make([]OpsRequestRecord, 0, min(limit, len(l.entries)))
	for i := len(l.entries) - 1; i >= 0 && len(out) < limit; i-- {
		e := l.entries[i]
		if f.Model != "" && e.Model != f.Model {
			continue
		}
		if f.KeyID != "" && e.KeyID != f.KeyID {
			continue
		}
		if f.Status != nil && e.Status != *f.Status {
			continue
		}
		if f.Since != nil && e.Time.Before(*f.Since) {
			continue
		}
		if f.Until != nil && e.Time.After(*f.Until) {
			continue
		}
		out = append(out, e)
	}
	return out
}

// opsLog returns the server's request log, creating it on first use so
// a zero Server (as tests build) works.
func (s *Server) opsLog() *opsRequestLog {
	s.opsMu.Lock()
	defer s.opsMu.Unlock()
	if s.opsRequests == nil {
		s.opsRequests = &opsRequestLog{}
	}
	return s.opsRequests
}

// opsAccountedRoutes is the set of inference routes the accounting
// middleware records: the same routes the debug request logger wraps.
var opsAccountedRoutes = map[string]bool{
	"/api/generate":        true,
	"/api/chat":            true,
	"/v1/chat/completions": true,
	"/v1/completions":      true,
	"/v1/responses":        true,
	"/v1/messages":         true,
}

// opsAccountingMiddleware records every accounted request, including
// requests the credentials middleware refuses — it is registered
// before that middleware and reads the credential attribution from the
// gin context after the handler chain returns.
func (s *Server) opsAccountingMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		if !opsAccountedRoutes[c.Request.URL.Path] {
			c.Next()
			return
		}

		start := time.Now()
		requestedModel := opsRequestedModel(c)
		w := &opsCaptureWriter{ResponseWriter: c.Writer}
		c.Writer = w
		c.Next()

		status := w.status
		if status == 0 {
			status = http.StatusOK
		}
		rec := OpsRequestRecord{
			Time:          start.UTC(),
			Route:         c.Request.URL.Path,
			Method:        c.Request.Method,
			KeyLabel:      opsNoKeyLabel,
			Status:        status,
			LatencyMillis: time.Since(start).Milliseconds(),
		}
		if v, ok := c.Get(opsKeyLabelContextKey); ok {
			if label, ok := v.(string); ok && label != "" {
				rec.KeyLabel = label
			}
		}
		if v, ok := c.Get(opsKeyIDContextKey); ok {
			if id, ok := v.(string); ok {
				rec.KeyID = id
			}
		}
		usage := extractOpsUsage(w.tail)
		rec.Model = usage.model
		if rec.Model == "" {
			rec.Model = requestedModel
		}
		rec.PromptTokens = usage.promptTokens
		rec.CompletionTokens = usage.completionTokens
		rec.CachedTokens = usage.cachedTokens
		// TTFT is a token metric: it is recorded only when the
		// response actually reported usage. A response that carried
		// no usage (an error, a refusal) produced no token, so its
		// first byte is not presented as one.
		if !w.firstWrite.IsZero() && usage.reported() {
			ms := w.firstWrite.Sub(start).Milliseconds()
			rec.TTFTMillis = &ms
		}

		s.opsLog().add(rec)
	}
}

// opsCaptureWriter wraps the response writer to observe status, first
// byte time, and a bounded tail of the body for usage extraction. The
// embedded writer's other interfaces (Flusher, Hijacker) pass through.
type opsCaptureWriter struct {
	gin.ResponseWriter
	status     int
	firstWrite time.Time
	tail       []byte
}

func (w *opsCaptureWriter) WriteHeader(status int) {
	if w.status == 0 {
		w.status = status
	}
	w.ResponseWriter.WriteHeader(status)
}

func (w *opsCaptureWriter) Write(b []byte) (int, error) {
	if w.status == 0 {
		w.status = http.StatusOK
	}
	if w.firstWrite.IsZero() {
		w.firstWrite = time.Now()
	}
	n, err := w.ResponseWriter.Write(b)
	if n > 0 {
		w.capture(b[:n])
	}
	return n, err
}

func (w *opsCaptureWriter) capture(b []byte) {
	if len(b) >= maxOpsMetricCaptureBytes {
		w.tail = append(w.tail[:0], b[len(b)-maxOpsMetricCaptureBytes:]...)
		return
	}
	w.tail = append(w.tail, b...)
	if len(w.tail) > maxOpsMetricCaptureBytes {
		kept := make([]byte, maxOpsMetricCaptureBytes)
		copy(kept, w.tail[len(w.tail)-maxOpsMetricCaptureBytes:])
		w.tail = kept
	}
}

// opsUsage is the metric set extracted from one response. Fields are
// nil when the response carried no such metric.
type opsUsage struct {
	model            string
	promptTokens     *int
	completionTokens *int
	cachedTokens     *int
}

// reported says whether the response carried any usage at all.
func (u opsUsage) reported() bool {
	return u.model != "" || u.promptTokens != nil ||
		u.completionTokens != nil || u.cachedTokens != nil
}

// opsRequestedModel reads the model field from the request body, if
// it names one within the bounded prefix. The body is restored in
// full for the handler in all cases; an unreadable or unnamed body
// yields "".
func opsRequestedModel(c *gin.Context) string {
	if c.Request.Body == nil {
		return ""
	}
	prefix, err := io.ReadAll(io.LimitReader(c.Request.Body, maxOpsModelCaptureBytes+1))
	if err != nil {
		return ""
	}
	// Restore the body for the handler without buffering the rest:
	// the handler reads the prefix back, then the unread remainder.
	c.Request.Body = io.NopCloser(io.MultiReader(bytes.NewReader(prefix), c.Request.Body))
	if len(prefix) > maxOpsModelCaptureBytes {
		prefix = prefix[:maxOpsModelCaptureBytes]
	}
	var wire struct {
		Model string `json:"model"`
	}
	if err := json.Unmarshal(prefix, &wire); err != nil {
		return ""
	}
	return wire.Model
}

// opsUsageWire covers the three response dialects Rose serves: the
// native metrics fields, the OpenAI usage object, and the Anthropic
// usage object.
type opsUsageWire struct {
	Model                 string `json:"model"`
	PromptEvalCount       *int   `json:"prompt_eval_count"`
	EvalCount             *int   `json:"eval_count"`
	PromptEvalCachedCount *int   `json:"prompt_eval_cached_count"`
	Usage                 *struct {
		PromptTokens         *int `json:"prompt_tokens"`
		CompletionTokens     *int `json:"completion_tokens"`
		InputTokens          *int `json:"input_tokens"`
		OutputTokens         *int `json:"output_tokens"`
		CacheReadInputTokens *int `json:"cache_read_input_tokens"`
		PromptTokensDetails  *struct {
			CachedTokens *int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
	} `json:"usage"`
}

func firstOpsInt(values ...*int) *int {
	for _, v := range values {
		if v != nil {
			return v
		}
	}
	return nil
}

// extractOpsUsage reads usage metrics from the last JSON object in the
// captured tail: the only object for a plain response, the final chunk
// for a streamed one. Anything unparseable yields an empty usage —
// unavailable, never invented.
func extractOpsUsage(tail []byte) opsUsage {
	candidate := lastOpsJSONCandidate(tail)
	if candidate == nil {
		return opsUsage{}
	}
	var wire opsUsageWire
	if err := json.Unmarshal(candidate, &wire); err != nil {
		return opsUsage{}
	}

	u := opsUsage{model: wire.Model}
	switch {
	case wire.PromptEvalCount != nil || wire.EvalCount != nil:
		u.promptTokens = wire.PromptEvalCount
		u.completionTokens = wire.EvalCount
		u.cachedTokens = wire.PromptEvalCachedCount
	case wire.Usage != nil:
		u.promptTokens = firstOpsInt(wire.Usage.PromptTokens, wire.Usage.InputTokens)
		u.completionTokens = firstOpsInt(wire.Usage.CompletionTokens, wire.Usage.OutputTokens)
		var detailCached *int
		if wire.Usage.PromptTokensDetails != nil {
			detailCached = wire.Usage.PromptTokensDetails.CachedTokens
		}
		u.cachedTokens = firstOpsInt(wire.Usage.CacheReadInputTokens, detailCached)
	}
	return u
}

// lastOpsJSONCandidate returns the last line of the tail that looks
// like a JSON object (an SSE "data:" prefix is stripped), or the whole
// trimmed tail when it is a single object.
func lastOpsJSONCandidate(tail []byte) []byte {
	lines := bytes.Split(bytes.TrimSpace(tail), []byte("\n"))
	for i := len(lines) - 1; i >= 0; i-- {
		line := bytes.TrimSpace(lines[i])
		line = bytes.TrimSpace(bytes.TrimPrefix(line, []byte("data:")))
		if len(line) > 0 && line[0] == '{' {
			return line
		}
	}
	trimmed := bytes.TrimSpace(tail)
	if len(trimmed) > 0 && trimmed[0] == '{' {
		return trimmed
	}
	return nil
}
