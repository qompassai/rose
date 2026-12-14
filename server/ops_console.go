package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"html/template"
	"io"
	"log/slog"
	"net"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/qompassai/rose/envconfig"
)

// The ops console: Rose's operator surface for its served APIs (Strata
// review mechanisms 4 and 6, built estate-native). It provides API-key
// management, per-model request queues, a filterable request log, and
// per-client connection recipes, as a server-rendered page plus the
// JSON API the `rose ops` CLI consumes. Access is guarded by
// opsConsoleMiddleware: loopback peers and admin keys only.
//
// Risk copy is part of the surface, not decoration: every state that
// widens exposure (no credential configured, a bind beyond localhost,
// no admin key) produces a one-sentence warning that the console page,
// the status JSON, and the server startup log all carry.

func (s *Server) registerOpsRoutes(r *gin.Engine) {
	g := r.Group("/ops", s.opsConsoleMiddleware())
	g.GET("", s.opsConsolePageHandler)
	g.GET("/", s.opsConsolePageHandler)
	g.GET("/api/status", s.opsStatusHandler)
	g.GET("/api/queues", s.opsQueuesHandler)
	g.GET("/api/requests", s.opsRequestsHandler)
	g.GET("/api/keys", s.opsKeysListHandler)
	g.POST("/api/keys", s.opsKeysIssueHandler)
	g.POST("/api/keys/:id/revoke", s.opsKeysRevokeHandler)
	g.GET("/api/recipes", s.opsRecipesHandler)
}

// opsWarnings returns the exposure warnings that apply to the current
// configuration, in the order an operator should meet them. An empty
// result means no warning state holds.
func (s *Server) opsWarnings() []string {
	warnings := []string{}

	authRequired := envconfig.APIToken() != ""
	hasAdmin := false
	if store, err := defaultOpsKeyStore(); err == nil {
		if infos, err := store.list(); err == nil {
			// Authentication is on while any key record exists (see
			// ops_auth.go); an admin counts only while its key is
			// active.
			if len(infos) > 0 {
				authRequired = true
			}
			for _, k := range infos {
				if k.Admin && k.RevokedAt == nil {
					hasAdmin = true
				}
			}
		}
	}

	if !authRequired {
		warnings = append(warnings, "No API key is configured: any device that can reach this server can use your models. Issue one with `rose ops key issue --label <name>`.")
	}

	if tcpAddr, ok := s.addr.(*net.TCPAddr); ok && !tcpAddr.IP.IsLoopback() {
		warnings = append(warnings, fmt.Sprintf("This server is bound beyond localhost (%s): other devices on the network can reach it. The ops console itself accepts only loopback connections and admin keys.", s.addr.String()))
		if !hasAdmin {
			warnings = append(warnings, "No admin API key exists: the ops console can only be reached from this machine. Issue one with `rose ops key issue --label <name> --admin` before administering this server from elsewhere.")
		}
	}

	return warnings
}

// logOpsStartupWarnings writes the current warnings to the server log
// at startup, so exposure states are visible even to an operator who
// never opens the console.
func (s *Server) logOpsStartupWarnings() {
	for _, warning := range s.opsWarnings() {
		slog.Warn("ops: " + warning)
	}
}

func (s *Server) opsAuthRequired() (bool, []OpsKeyInfo, error) {
	infos, err := ListOpsKeys()
	if err != nil {
		return false, nil, err
	}
	// Authentication is on while any key record exists, revoked
	// records included (see ops_auth.go).
	required := envconfig.APIToken() != "" || len(infos) > 0
	return required, infos, nil
}

func (s *Server) opsQueueStats() []ModelQueueStat {
	if s.sched == nil {
		return []ModelQueueStat{}
	}
	return s.sched.QueueStats(time.Now())
}

// OldestWaitDisplay renders the oldest wait in milliseconds, or
// "unavailable" when nothing is waiting.
func (q ModelQueueStat) OldestWaitDisplay() string {
	if q.Pending == 0 {
		return "unavailable"
	}
	return strconv.FormatInt(q.OldestWaitMillis, 10)
}

type opsStatusResponse struct {
	Bind         string            `json:"bind"`
	AuthRequired bool              `json:"auth_required"`
	Warnings     []string          `json:"warnings"`
	Keys         []OpsKeyInfo      `json:"keys"`
	Queues       []ModelQueueStat  `json:"queues"`
	Captions     map[string]string `json:"captions"`
}

func (s *Server) opsStatusHandler(c *gin.Context) {
	required, infos, err := s.opsAuthRequired()
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "api key store unavailable"})
		return
	}
	bind := ""
	if s.addr != nil {
		bind = s.addr.String()
	}
	c.JSON(http.StatusOK, opsStatusResponse{
		Bind:         bind,
		AuthRequired: required,
		Warnings:     s.opsWarnings(),
		Keys:         infos,
		Queues:       s.opsQueueStats(),
		Captions:     OpsMetricCaptions(),
	})
}

func (s *Server) opsQueuesHandler(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"queues":   s.opsQueueStats(),
		"captions": OpsMetricCaptions(),
	})
}

func (s *Server) opsRequestsHandler(c *gin.Context) {
	filter, err := parseOpsRequestFilter(c)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	c.JSON(http.StatusOK, gin.H{
		"requests": s.opsLog().query(filter),
		"captions": OpsMetricCaptions(),
	})
}

// parseOpsRequestFilter parses the request-log filters strictly: a
// malformed value is a 400, never a silent match-everything. Well-formed
// values are matched literally, by exact equality.
func parseOpsRequestFilter(c *gin.Context) (OpsRequestFilter, error) {
	q := c.Request.URL.Query()
	f := OpsRequestFilter{Model: q.Get("model"), KeyID: q.Get("key")}

	if v := q.Get("status"); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 100 || n > 599 {
			return f, errors.New("invalid status filter: want an HTTP status code")
		}
		f.Status = &n
	}
	if v := q.Get("since"); v != "" {
		t, err := time.Parse(time.RFC3339, v)
		if err != nil {
			return f, errors.New("invalid since filter: want an RFC 3339 timestamp")
		}
		f.Since = &t
	}
	if v := q.Get("until"); v != "" {
		t, err := time.Parse(time.RFC3339, v)
		if err != nil {
			return f, errors.New("invalid until filter: want an RFC 3339 timestamp")
		}
		f.Until = &t
	}
	if v := q.Get("limit"); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 {
			return f, errors.New("invalid limit filter: want a positive integer")
		}
		f.Limit = n
	}
	return f, nil
}

func (s *Server) opsKeysListHandler(c *gin.Context) {
	infos, err := ListOpsKeys()
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "api key store unavailable"})
		return
	}
	c.JSON(http.StatusOK, gin.H{"keys": infos})
}

type opsKeyIssueRequest struct {
	Label string `json:"label"`
	Admin bool   `json:"admin"`
}

func (s *Server) opsKeysIssueHandler(c *gin.Context) {
	var req opsKeyIssueRequest
	dec := json.NewDecoder(io.LimitReader(c.Request.Body, 4096))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "invalid key issue request"})
		return
	}

	plaintext, info, err := IssueOpsKey(req.Label, req.Admin)
	switch {
	case errors.Is(err, ErrOpsKeyStoreFull):
		c.JSON(http.StatusConflict, gin.H{"error": ErrOpsKeyStoreFull.Error()})
		return
	case errors.Is(err, ErrOpsKeyInvalidLabel):
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	case err != nil:
		slog.Error("ops key issue failed", "error", err)
		c.JSON(http.StatusInternalServerError, gin.H{"error": "api key store unavailable"})
		return
	}

	// The plaintext is in this response only. It is never stored,
	// logged, or shown again.
	c.JSON(http.StatusCreated, gin.H{
		"key":  plaintext,
		"info": info,
		"note": "This key is shown once, here. The server stores only its digest and cannot show it again.",
	})
}

func (s *Server) opsKeysRevokeHandler(c *gin.Context) {
	info, err := RevokeOpsKey(c.Param("id"))
	switch {
	case errors.Is(err, ErrOpsKeyNotFound):
		c.JSON(http.StatusNotFound, gin.H{"error": ErrOpsKeyNotFound.Error()})
	case errors.Is(err, ErrOpsKeyAlreadyRevoked):
		c.JSON(http.StatusConflict, gin.H{"error": ErrOpsKeyAlreadyRevoked.Error()})
	case err != nil:
		slog.Error("ops key revoke failed", "error", err)
		c.JSON(http.StatusInternalServerError, gin.H{"error": "api key store unavailable"})
	default:
		c.JSON(http.StatusOK, info)
	}
}

// OpsRecipe is a copy-paste connection recipe for one credential. The
// key value itself never appears: recipes carry the placeholder <key>
// for the value the operator saved at issue time.
type OpsRecipe struct {
	KeyID        string   `json:"key_id,omitempty"`
	KeyLabel     string   `json:"key_label"`
	Admin        bool     `json:"admin"`
	BaseURL      string   `json:"base_url"`
	AuthHeader   string   `json:"auth_header"`
	OpenAIEnv    []string `json:"openai_env"`
	AnthropicEnv []string `json:"anthropic_env"`
	Curl         string   `json:"curl"`
	Note         string   `json:"note"`
}

func opsRecipeFor(info OpsKeyInfo, base string) OpsRecipe {
	return OpsRecipe{
		KeyID:      info.ID,
		KeyLabel:   info.Label,
		Admin:      info.Admin,
		BaseURL:    base,
		AuthHeader: "Authorization: Bearer <key>",
		OpenAIEnv: []string{
			"OPENAI_BASE_URL=" + base + "/v1",
			"OPENAI_API_KEY=<key>",
		},
		AnthropicEnv: []string{
			"ANTHROPIC_BASE_URL=" + base,
			"ANTHROPIC_API_KEY=<key>",
			"ANTHROPIC_AUTH_TOKEN=<key>",
		},
		Curl: "curl " + base + "/v1/models -H \"Authorization: Bearer <key>\"",
		Note: "Replace <key> with the key value saved at issue time. The server stores only the key's digest and cannot show the value again.",
	}
}

// BuildOpsRecipes returns one recipe per active key, or a single
// no-credential recipe explaining the unauthenticated state when no
// key is active.
func BuildOpsRecipes() ([]OpsRecipe, error) {
	infos, err := ListOpsKeys()
	if err != nil {
		return nil, err
	}
	base := strings.TrimSuffix(envconfig.ConnectableHost().String(), "/")

	recipes := []OpsRecipe{}
	for _, info := range infos {
		if info.RevokedAt != nil {
			continue
		}
		recipes = append(recipes, opsRecipeFor(info, base))
	}
	if len(recipes) == 0 {
		recipe := opsRecipeFor(OpsKeyInfo{Label: "no key issued"}, base)
		recipe.Note = "No API key has been issued: while ROSE_API_TOKEN is also unset, this server accepts requests without a credential. Issue a key with `rose ops key issue --label <name>`; the recipe then uses that key."
		recipes = append(recipes, recipe)
	}
	return recipes, nil
}

func (s *Server) opsRecipesHandler(c *gin.Context) {
	recipes, err := BuildOpsRecipes()
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "api key store unavailable"})
		return
	}
	c.JSON(http.StatusOK, gin.H{"recipes": recipes})
}

type opsConsolePageData struct {
	Bind         string
	AuthRequired bool
	Warnings     []string
	Keys         []OpsKeyInfo
	Queues       []ModelQueueStat
	Requests     []OpsRequestRecord
	Recipes      []OpsRecipe
	Captions     map[string]string
}

func (s *Server) opsConsolePageHandler(c *gin.Context) {
	required, infos, err := s.opsAuthRequired()
	if err != nil {
		c.String(http.StatusInternalServerError, "api key store unavailable")
		return
	}
	recipes, err := BuildOpsRecipes()
	if err != nil {
		c.String(http.StatusInternalServerError, "api key store unavailable")
		return
	}
	bind := ""
	if s.addr != nil {
		bind = s.addr.String()
	}
	data := opsConsolePageData{
		Bind:         bind,
		AuthRequired: required,
		Warnings:     s.opsWarnings(),
		Keys:         infos,
		Queues:       s.opsQueueStats(),
		Requests:     s.opsLog().query(OpsRequestFilter{Limit: 25}),
		Recipes:      recipes,
		Captions:     OpsMetricCaptions(),
	}
	c.Header("Content-Type", "text/html; charset=utf-8")
	if err := opsConsolePageTemplate.Execute(c.Writer, data); err != nil {
		slog.Error("ops console page render failed", "error", err)
	}
}

var opsConsolePageTemplate = template.Must(template.New("opsConsole").Parse(opsConsolePageHTML))

const opsConsolePageHTML = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Rose ops console</title>
<style>
body { font-family: system-ui, sans-serif; margin: 2rem; max-width: 72rem; }
table { border-collapse: collapse; margin: 0.5rem 0 0.25rem; }
th, td { border: 1px solid #999; padding: 0.25rem 0.5rem; text-align: left; font-size: 0.9rem; }
.warn { border-left: 0.35rem solid #b00; padding: 0.4rem 0.6rem; background: rgba(180, 0, 0, 0.07); }
.caption { color: #555; font-size: 0.85rem; margin: 0.15rem 0 1rem; }
pre { background: rgba(127, 127, 127, 0.12); padding: 0.5rem; overflow-x: auto; }
</style>
</head>
<body>
<h1>Rose ops console</h1>
<p>Serving address: {{.Bind}}. API authentication required: {{.AuthRequired}}.</p>
{{range .Warnings}}<p class="warn"><strong>Warning:</strong> {{.}}</p>
{{end}}
<h2>Model queues</h2>
{{if .Queues}}
<table>
<tr><th>Model</th><th>Waiting</th><th>Oldest wait (ms)</th></tr>
{{range .Queues}}<tr><td>{{.Model}}</td><td>{{.Pending}}</td><td>{{.OldestWaitDisplay}}</td></tr>
{{end}}</table>
<p class="caption">{{index .Captions "queue_depth"}} {{index .Captions "queue_oldest_wait"}}</p>
{{else}}<p>No requests are waiting for a runner.</p>
{{end}}
<h2>Recent requests</h2>
{{if .Requests}}
<table>
<tr><th>Time (UTC)</th><th>Route</th><th>Model</th><th>Key</th><th>Status</th><th>Prompt tokens</th><th>Completion tokens</th><th>Cached tokens</th><th>TTFT (ms)</th><th>Latency (ms)</th></tr>
{{range .Requests}}<tr><td>{{.Time.Format "2006-01-02 15:04:05"}}</td><td>{{.Route}}</td><td>{{.ModelDisplay}}</td><td>{{.KeyLabel}}</td><td>{{.Status}}</td><td>{{.PromptTokensDisplay}}</td><td>{{.CompletionTokensDisplay}}</td><td>{{.CachedTokensDisplay}}</td><td>{{.TTFTDisplay}}</td><td>{{.LatencyMillis}}</td></tr>
{{end}}</table>
<p class="caption">{{index .Captions "prompt_tokens"}}</p>
<p class="caption">{{index .Captions "completion_tokens"}}</p>
<p class="caption">{{index .Captions "cached_tokens"}}</p>
<p class="caption">{{index .Captions "ttft_ms"}} {{index .Captions "latency_ms"}}</p>
<p class="caption">{{index .Captions "status"}} {{index .Captions "key_label"}}</p>
{{else}}<p>No inference requests recorded since this server started. The request log is held in memory; restarting the server clears it.</p>
{{end}}
<h2>API keys</h2>
{{if .Keys}}
<table>
<tr><th>ID</th><th>Label</th><th>Admin</th><th>Created (UTC)</th><th>Last used (UTC)</th><th>State</th></tr>
{{range .Keys}}<tr><td>{{.ID}}</td><td>{{.Label}}</td><td>{{.Admin}}</td><td>{{.CreatedAt.Format "2006-01-02 15:04:05"}}</td><td>{{if .LastUsedAt}}{{.LastUsedAt.Format "2006-01-02 15:04:05"}}{{else}}never{{end}}</td><td>{{if .RevokedAt}}revoked{{else}}active{{end}}</td></tr>
{{end}}</table>
{{else}}<p>No API keys have been issued.</p>
{{end}}
<p>Issue, list, and revoke keys with <code>rose ops key</code> or the console API (<code>POST /ops/api/keys</code>, <code>POST /ops/api/keys/:id/revoke</code>). A key is shown once, at issue; the server stores only its digest.</p>
<h2>Connect a client</h2>
{{range .Recipes}}
<h3>{{.KeyLabel}}</h3>
<p>Base URL: <code>{{.BaseURL}}</code><br>Auth header: <code>{{.AuthHeader}}</code></p>
<p>OpenAI-compatible clients:</p>
<pre>{{range .OpenAIEnv}}{{.}}
{{end}}</pre>
<p>Anthropic-compatible clients:</p>
<pre>{{range .AnthropicEnv}}{{.}}
{{end}}</pre>
<p>Check the connection:</p>
<pre>{{.Curl}}</pre>
<p class="caption">{{.Note}}</p>
{{end}}
</body>
</html>
`
