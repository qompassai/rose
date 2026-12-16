package server

import (
	"log/slog"
	"net/http"
	"os"
	"path/filepath"

	"github.com/qompassai/rose/envconfig"
	"github.com/qompassai/rose/internal/proxy"
	"github.com/qompassai/rose/internal/xdg"
)

const (
	codexDesktopChatGPTURL  = "https://chatgpt.com/backend-api/codex"
	codexDesktopOpenAIURL   = "https://api.openai.com/v1"
	codexDesktopLogFilename = "codex-proxy.log"
)

// codexActivityLogPath returns the Codex proxy activity log path in
// the logs directory under Rose's XDG state home.
func codexActivityLogPath(home string) string {
	stateHome, err := xdg.StateHome()
	if err != nil {
		stateHome = filepath.Join(home, ".local", "state", "rose")
	}
	return filepath.Join(stateHome, "logs", codexDesktopLogFilename)
}

func newCodexDesktopProxy() (http.Handler, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		slog.Warn("failed to find home directory for Codex proxy", "error", err)
		home = os.TempDir()
	}

	return proxy.NewCodexDesktop(proxy.CodexDesktopConfig{
		OllamaURL:          envconfig.ConnectableHost().String(),
		ChatGPTURL:         codexDesktopChatGPTURL,
		OpenAIURL:          codexDesktopOpenAIURL,
		RoutingCatalogPath: filepath.Join(home, ".codex", proxy.CodexDesktopRoutingCatalogFilename),
		ActivityLogPath:    codexActivityLogPath(home),
		Logger:             slog.Default(),
	})
}
