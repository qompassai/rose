package xdg

import (
	"path/filepath"
	"testing"
)

func TestConfigHomeEnvFirst(t *testing.T) {
	base := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", base)
	got, err := ConfigHome()
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(base, "rose"); got != want {
		t.Errorf("ConfigHome() = %q, want %q", got, want)
	}
}

func TestHomesFallbackToHomeDefaults(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CONFIG_HOME", "")
	t.Setenv("XDG_DATA_HOME", "")
	t.Setenv("XDG_STATE_HOME", "")
	t.Setenv("XDG_CACHE_HOME", "")
	cases := []struct {
		name string
		fn   func() (string, error)
		want string
	}{
		{"config", ConfigHome, filepath.Join(home, ".config", "rose")},
		{"data", DataHome, filepath.Join(home, ".local", "share", "rose")},
		{"state", StateHome, filepath.Join(home, ".local", "state", "rose")},
		{"cache", CacheHome, filepath.Join(home, ".cache", "rose")},
	}
	for _, tc := range cases {
		got, err := tc.fn()
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if got != tc.want {
			t.Errorf("%s home = %q, want %q", tc.name, got, tc.want)
		}
	}
}

func TestRelativeXDGValueIgnored(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CONFIG_HOME", "relative/path")
	got, err := ConfigHome()
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(home, ".config", "rose"); got != want {
		t.Errorf("ConfigHome() = %q, want %q", got, want)
	}
}
