// Package xdg resolves Rose's per-class home directories following the
// XDG Base Directory specification: each class resolves env-first
// ($XDG_CONFIG_HOME, $XDG_DATA_HOME, $XDG_STATE_HOME, $XDG_CACHE_HOME)
// and falls back to the specification's default under the user's home
// (~/.config, ~/.local/share, ~/.local/state, ~/.cache), suffixed with
// "rose". A relative XDG value is ignored, as the specification
// requires absolute paths. There is deliberately no ROSE_HOME override:
// the XDG variables are the override mechanism, and Rose's env surface
// stays ROSE_* for Rose settings, not for home resolution.
package xdg

import (
	"fmt"
	"os"
	"path/filepath"
)

func home(envKey string, fallback ...string) (string, error) {
	if v := os.Getenv(envKey); v != "" && filepath.IsAbs(v) {
		return filepath.Join(v, "rose"), nil
	}
	userHome, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("resolve home directory: %w", err)
	}
	parts := append([]string{userHome}, fallback...)
	parts = append(parts, "rose")
	return filepath.Join(parts...), nil
}

// ConfigHome returns the directory holding Rose configuration and
// key material: $XDG_CONFIG_HOME/rose, else ~/.config/rose.
func ConfigHome() (string, error) { return home("XDG_CONFIG_HOME", ".config") }

// DataHome returns the directory holding Rose data (models, backups):
// $XDG_DATA_HOME/rose, else ~/.local/share/rose.
func DataHome() (string, error) { return home("XDG_DATA_HOME", ".local", "share") }

// StateHome returns the directory holding Rose state (history, logs):
// $XDG_STATE_HOME/rose, else ~/.local/state/rose.
func StateHome() (string, error) { return home("XDG_STATE_HOME", ".local", "state") }

// CacheHome returns the directory holding Rose caches:
// $XDG_CACHE_HOME/rose, else ~/.cache/rose.
func CacheHome() (string, error) { return home("XDG_CACHE_HOME", ".cache") }
