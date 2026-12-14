package server

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
)

const (
	opsTestLoopback = "127.0.0.1:49152"
	opsTestRemote   = "192.0.2.10:49152"
)

// setupOpsTestServer builds the real route table with the key store
// pointed at a throwaway file, so no test touches the operator's keys.
func setupOpsTestServer(t *testing.T) (http.Handler, *Server, *opsKeyStore) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "ops_keys.json")
	t.Setenv("ROSE_OPS_KEYS_FILE", path)
	t.Setenv("ROSE_API_TOKEN", "")

	s := &Server{}
	handler, err := s.GenerateRoutes()
	if err != nil {
		t.Fatalf("GenerateRoutes: %v", err)
	}
	return handler, s, opsKeyStoreFor(path)
}

func doOpsRequest(handler http.Handler, method, target, remoteAddr string, headers map[string]string, body string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, target, strings.NewReader(body))
	req.RemoteAddr = remoteAddr
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	return rec
}

func bearer(key string) map[string]string {
	return map[string]string{"Authorization": "Bearer " + key}
}

func TestOpsConsoleLoopbackOnlyByDefault(t *testing.T) {
	handler, _, _ := setupOpsTestServer(t)

	if rec := doOpsRequest(handler, http.MethodGet, "/ops/api/status", opsTestRemote, nil, ""); rec.Code != http.StatusUnauthorized {
		t.Fatalf("remote console access: got status %d, want 401", rec.Code)
	}
	if rec := doOpsRequest(handler, http.MethodGet, "/ops/api/status", opsTestLoopback, nil, ""); rec.Code != http.StatusOK {
		t.Fatalf("loopback console access: got status %d, want 200 (body %s)", rec.Code, rec.Body)
	}
	if rec := doOpsRequest(handler, http.MethodGet, "/ops", opsTestLoopback, nil, ""); rec.Code != http.StatusOK {
		t.Fatalf("loopback console page: got status %d, want 200", rec.Code)
	}
	if rec := doOpsRequest(handler, http.MethodGet, "/ops", opsTestRemote, nil, ""); rec.Code != http.StatusUnauthorized {
		t.Fatalf("remote console page: got status %d, want 401", rec.Code)
	}
}

func TestOpsConsoleAdminKey(t *testing.T) {
	handler, _, store := setupOpsTestServer(t)

	adminKey, _, err := store.issue("operator", true)
	if err != nil {
		t.Fatalf("issue admin: %v", err)
	}
	userKey, _, err := store.issue("client", false)
	if err != nil {
		t.Fatalf("issue user: %v", err)
	}

	if rec := doOpsRequest(handler, http.MethodGet, "/ops/api/status", opsTestRemote, bearer(adminKey), ""); rec.Code != http.StatusOK {
		t.Fatalf("remote console with admin key: got %d, want 200", rec.Code)
	}
	if rec := doOpsRequest(handler, http.MethodGet, "/ops/api/status", opsTestRemote, bearer(userKey), ""); rec.Code != http.StatusUnauthorized {
		t.Fatalf("remote console with non-admin key: got %d, want 401", rec.Code)
	}
	if rec := doOpsRequest(handler, http.MethodGet, "/ops/api/status", opsTestRemote, bearer("rose_bogus"), ""); rec.Code != http.StatusUnauthorized {
		t.Fatalf("remote console with bogus key: got %d, want 401", rec.Code)
	}
	// A forwarded header must not mint a loopback peer.
	rec := doOpsRequest(handler, http.MethodGet, "/ops/api/status", opsTestRemote, map[string]string{"X-Forwarded-For": "127.0.0.1"}, "")
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("remote console with spoofed X-Forwarded-For: got %d, want 401", rec.Code)
	}
}

func TestOpsInferenceAuthLifecycle(t *testing.T) {
	handler, _, store := setupOpsTestServer(t)

	// No keys issued: the API is open, exactly as before this feature.
	if rec := doOpsRequest(handler, http.MethodGet, "/api/version", opsTestRemote, nil, ""); rec.Code != http.StatusOK {
		t.Fatalf("no keys, no credential: got %d, want 200", rec.Code)
	}

	plaintext, info, err := store.issue("client", false)
	if err != nil {
		t.Fatalf("issue: %v", err)
	}

	if rec := doOpsRequest(handler, http.MethodGet, "/api/version", opsTestRemote, nil, ""); rec.Code != http.StatusUnauthorized {
		t.Fatalf("key issued, no credential: got %d, want 401", rec.Code)
	}
	if rec := doOpsRequest(handler, http.MethodGet, "/api/version", opsTestRemote, bearer(plaintext), ""); rec.Code != http.StatusOK {
		t.Fatalf("key issued, bearer key: got %d, want 200", rec.Code)
	}
	if rec := doOpsRequest(handler, http.MethodGet, "/api/version", opsTestRemote, map[string]string{"X-Api-Key": plaintext}, ""); rec.Code != http.StatusOK {
		t.Fatalf("key issued, x-api-key: got %d, want 200", rec.Code)
	}
	if rec := doOpsRequest(handler, http.MethodGet, "/api/version", opsTestRemote, bearer("rose_wrong"), ""); rec.Code != http.StatusUnauthorized {
		t.Fatalf("key issued, wrong key: got %d, want 401", rec.Code)
	}

	if _, err := store.revoke(info.ID); err != nil {
		t.Fatalf("revoke: %v", err)
	}
	if rec := doOpsRequest(handler, http.MethodGet, "/api/version", opsTestRemote, bearer(plaintext), ""); rec.Code != http.StatusUnauthorized {
		t.Fatalf("revoked key: got %d, want 401", rec.Code)
	}
	// Revoking the only key must not reopen the API: while a key
	// record exists, anonymous requests stay refused.
	if rec := doOpsRequest(handler, http.MethodGet, "/api/version", opsTestRemote, nil, ""); rec.Code != http.StatusUnauthorized {
		t.Fatalf("after revoking the only key, no credential: got %d, want 401", rec.Code)
	}
}

func TestOpsKeysIssueEndpointShowsPlaintextOnce(t *testing.T) {
	handler, _, _ := setupOpsTestServer(t)

	rec := doOpsRequest(handler, http.MethodPost, "/ops/api/keys", opsTestLoopback,
		map[string]string{"Content-Type": "application/json"}, `{"label":"ci"}`)
	if rec.Code != http.StatusCreated {
		t.Fatalf("issue endpoint: got %d, want 201 (body %s)", rec.Code, rec.Body)
	}
	var issued struct {
		Key  string     `json:"key"`
		Info OpsKeyInfo `json:"info"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &issued); err != nil {
		t.Fatalf("decode issue response: %v", err)
	}
	if !strings.HasPrefix(issued.Key, "rose_") || issued.Info.Label != "ci" {
		t.Fatalf("unexpected issue response: %+v", issued)
	}

	rec = doOpsRequest(handler, http.MethodGet, "/ops/api/keys", opsTestLoopback, nil, "")
	if rec.Code != http.StatusOK {
		t.Fatalf("list endpoint: got %d, want 200", rec.Code)
	}
	if strings.Contains(rec.Body.String(), issued.Key) {
		t.Fatal("list endpoint leaks the plaintext key")
	}

	// Key management from a non-loopback peer without an admin key is refused.
	rec = doOpsRequest(handler, http.MethodPost, "/ops/api/keys", opsTestRemote,
		map[string]string{"Content-Type": "application/json"}, `{"label":"remote"}`)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("remote issue: got %d, want 401", rec.Code)
	}
}

func TestOpsRequestsFilterIsLiteral(t *testing.T) {
	handler, s, _ := setupOpsTestServer(t)

	now := time.Now().UTC()
	s.opsLog().add(OpsRequestRecord{Time: now, Route: "/api/chat", Model: "a'b", KeyLabel: "none", Status: 200})
	s.opsLog().add(OpsRequestRecord{Time: now, Route: "/api/chat", Model: "other", KeyLabel: "none", Status: 500})

	query := func(target string) (int, int) {
		rec := doOpsRequest(handler, http.MethodGet, target, opsTestLoopback, nil, "")
		var wire struct {
			Requests []OpsRequestRecord `json:"requests"`
		}
		if rec.Code == http.StatusOK {
			if err := json.Unmarshal(rec.Body.Bytes(), &wire); err != nil {
				t.Fatalf("decode %s: %v", target, err)
			}
		}
		return rec.Code, len(wire.Requests)
	}

	if code, n := query("/ops/api/requests?model=" + url.QueryEscape("a'b")); code != 200 || n != 1 {
		t.Fatalf("exact model filter: got code=%d n=%d, want 200/1", code, n)
	}
	// The classic injection string is just a literal model name here:
	// it matches nothing, and it must not error or match everything.
	if code, n := query("/ops/api/requests?model=" + url.QueryEscape("' OR '1'='1")); code != 200 || n != 0 {
		t.Fatalf("injection-shaped filter: got code=%d n=%d, want 200/0", code, n)
	}
	if code, n := query("/ops/api/requests?status=500"); code != 200 || n != 1 {
		t.Fatalf("status filter: got code=%d n=%d, want 200/1", code, n)
	}
	if code, _ := query("/ops/api/requests?status=200%20OR%201=1"); code != http.StatusBadRequest {
		t.Fatalf("malformed status filter: got code=%d, want 400", code)
	}
	if code, _ := query("/ops/api/requests?since=not-a-time"); code != http.StatusBadRequest {
		t.Fatalf("malformed since filter: got code=%d, want 400", code)
	}
}

func TestOpsAccountingMiddlewareRecordsUsage(t *testing.T) {
	gin.SetMode(gin.TestMode)
	s := &Server{}
	r := gin.New()
	r.Use(s.opsAccountingMiddleware())
	r.POST("/api/generate", func(c *gin.Context) {
		c.Header("Content-Type", "application/x-ndjson")
		c.String(http.StatusOK, "{\"model\":\"m\",\"response\":\"hi\"}\n")
		c.String(http.StatusOK, "{\"model\":\"m\",\"done\":true,\"prompt_eval_count\":11,\"eval_count\":7,\"prompt_eval_cached_count\":4}\n")
	})

	req := httptest.NewRequest(http.MethodPost, "/api/generate", strings.NewReader(`{"model":"m"}`))
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("handler status: got %d", rec.Code)
	}

	records := s.opsLog().query(OpsRequestFilter{})
	if len(records) != 1 {
		t.Fatalf("accounted records: got %d, want 1", len(records))
	}
	got := records[0]
	if got.Model != "m" || got.Status != 200 || got.KeyLabel != "none" {
		t.Fatalf("unexpected record: %+v", got)
	}
	if got.PromptTokens == nil || *got.PromptTokens != 11 ||
		got.CompletionTokens == nil || *got.CompletionTokens != 7 ||
		got.CachedTokens == nil || *got.CachedTokens != 4 {
		t.Fatalf("usage not extracted: %+v", got)
	}
	if got.TTFTMillis == nil {
		t.Fatal("ttft not recorded")
	}
}

func TestOpsAccountingErrorResponseHasNoInventedMetrics(t *testing.T) {
	gin.SetMode(gin.TestMode)
	s := &Server{}
	r := gin.New()
	r.Use(s.opsAccountingMiddleware())
	var handlerBody string
	r.POST("/api/generate", func(c *gin.Context) {
		body, _ := io.ReadAll(c.Request.Body)
		handlerBody = string(body)
		c.JSON(http.StatusNotFound, gin.H{"error": "model not found"})
	})

	const sent = `{"model":"wanted","prompt":"hi"}`
	req := httptest.NewRequest(http.MethodPost, "/api/generate", strings.NewReader(sent))
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)
	if rec.Code != http.StatusNotFound {
		t.Fatalf("handler status: got %d", rec.Code)
	}
	if handlerBody != sent {
		t.Fatalf("handler body was not restored in full: got %q, want %q", handlerBody, sent)
	}

	records := s.opsLog().query(OpsRequestFilter{})
	if len(records) != 1 {
		t.Fatalf("accounted records: got %d, want 1", len(records))
	}
	got := records[0]
	// The response named no model, so the record falls back to the
	// model the request asked for — a fact, not an estimate.
	if got.Model != "wanted" {
		t.Fatalf("model: got %q, want the requested model", got.Model)
	}
	// The response carried no usage: tokens and TTFT stay
	// unavailable rather than reading as zero measurements.
	if got.PromptTokens != nil || got.CompletionTokens != nil || got.CachedTokens != nil {
		t.Fatalf("error response gained token metrics: %+v", got)
	}
	if got.TTFTMillis != nil {
		t.Fatalf("error response gained a ttft: %+v", got)
	}
	// The model filter finds the failed request by its asked-for name.
	if n := len(s.opsLog().query(OpsRequestFilter{Model: "wanted"})); n != 1 {
		t.Fatalf("model filter: got %d records, want 1", n)
	}
}

func TestExtractOpsUsage(t *testing.T) {
	tests := []struct {
		name                             string
		body                             string
		model                            string
		prompt, completion, cached       int
		promptOK, completionOK, cachedOK bool
	}{
		{
			name:  "native single object",
			body:  `{"model":"n","prompt_eval_count":3,"eval_count":5,"prompt_eval_cached_count":2}`,
			model: "n", prompt: 3, completion: 5, cached: 2,
			promptOK: true, completionOK: true, cachedOK: true,
		},
		{
			name:  "openai usage",
			body:  `{"model":"o","usage":{"prompt_tokens":10,"completion_tokens":6,"prompt_tokens_details":{"cached_tokens":8}}}`,
			model: "o", prompt: 10, completion: 6, cached: 8,
			promptOK: true, completionOK: true, cachedOK: true,
		},
		{
			name:  "anthropic usage",
			body:  `{"model":"a","usage":{"input_tokens":9,"output_tokens":4,"cache_read_input_tokens":1}}`,
			model: "a", prompt: 9, completion: 4, cached: 1,
			promptOK: true, completionOK: true, cachedOK: true,
		},
		{
			name:  "no metrics anywhere",
			body:  `{"model":"x","response":"hello"}`,
			model: "x",
		},
		{
			name: "garbage",
			body: "this is not json at all",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			u := extractOpsUsage([]byte(tc.body))
			if u.model != tc.model {
				t.Fatalf("model: got %q, want %q", u.model, tc.model)
			}
			check := func(name string, got *int, want int, ok bool) {
				if !ok {
					if got != nil {
						t.Fatalf("%s: got %d, want unavailable", name, *got)
					}
					return
				}
				if got == nil || *got != want {
					t.Fatalf("%s: got %v, want %d", name, got, want)
				}
			}
			check("prompt", u.promptTokens, tc.prompt, tc.promptOK)
			check("completion", u.completionTokens, tc.completion, tc.completionOK)
			check("cached", u.cachedTokens, tc.cached, tc.cachedOK)
		})
	}
}

func TestOpsQueueStats(t *testing.T) {
	sched := InitScheduler(context.Background())

	m1 := &LlmRequest{model: &Model{Name: "m1", ModelPath: "/models/m1.gguf"}}
	m1b := &LlmRequest{model: &Model{Name: "m1", ModelPath: "/models/m1.gguf"}}
	m2 := &LlmRequest{model: &Model{Name: "m2", ModelPath: "/models/m2.gguf"}}

	sched.notePendingEnqueue(m1)
	sched.notePendingEnqueue(m1b)
	sched.notePendingEnqueue(m2)

	stats := sched.QueueStats(time.Now())
	if len(stats) != 2 || stats[0].Model != "m1" || stats[0].Pending != 2 || stats[1].Model != "m2" || stats[1].Pending != 1 {
		t.Fatalf("queue stats: %+v", stats)
	}

	sched.notePendingDequeue(m1)
	stats = sched.QueueStats(time.Now())
	if len(stats) != 2 || stats[0].Pending != 1 {
		t.Fatalf("queue stats after dequeue: %+v", stats)
	}

	sched.notePendingDequeue(m1b)
	sched.notePendingDequeue(m2)
	if stats := sched.QueueStats(time.Now()); len(stats) != 0 {
		t.Fatalf("queue stats after drain: %+v", stats)
	}
}

func TestOpsWarnings(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ops_keys.json")
	t.Setenv("ROSE_OPS_KEYS_FILE", path)
	t.Setenv("ROSE_API_TOKEN", "")

	loopback := &Server{addr: &net.TCPAddr{IP: net.ParseIP("127.0.0.1"), Port: 11434}}
	for _, w := range loopback.opsWarnings() {
		if strings.Contains(w, "bound beyond localhost") {
			t.Fatalf("loopback bind produced an exposure warning: %q", w)
		}
	}

	exposed := &Server{addr: &net.TCPAddr{IP: net.IPv4zero, Port: 11434}}
	warnings := exposed.opsWarnings()
	joined := strings.Join(warnings, "\n")
	for _, want := range []string{"No API key is configured", "bound beyond localhost", "No admin API key exists"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("warnings %q missing %q", joined, want)
		}
	}

	// Issuing a key clears the no-key warning; an admin key clears the
	// admin warning too.
	if _, _, err := opsKeyStoreFor(path).issue("operator", true); err != nil {
		t.Fatalf("issue: %v", err)
	}
	joined = strings.Join(exposed.opsWarnings(), "\n")
	if strings.Contains(joined, "No API key is configured") || strings.Contains(joined, "No admin API key exists") {
		t.Fatalf("warnings after admin key issued: %q", joined)
	}
	if !strings.Contains(joined, "bound beyond localhost") {
		t.Fatalf("exposure warning must persist while bound beyond localhost: %q", joined)
	}
}
