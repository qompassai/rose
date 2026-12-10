package ml

import (
	"os"
	"path/filepath"
	"testing"
)

func TestFindLibOllamaPath(t *testing.T) {
	root := t.TempDir()

	tests := []struct {
		name   string
		search libOllamaPathSearch
		dirs   []string
		want   string
	}{
		{
			name: "darwin release layout",
			search: libOllamaPathSearch{
				executable: filepath.Join(root, "darwin-app", "Rose.app", "Contents", "Resources", "rose"),
				goos:       "darwin",
				goarch:     "arm64",
			},
			dirs: []string{filepath.Join(root, "darwin-app", "Rose.app", "Contents", "Resources")},
			want: filepath.Join(root, "darwin-app", "Rose.app", "Contents", "Resources"),
		},
		{
			name: "darwin standard install layout",
			search: libOllamaPathSearch{
				executable: filepath.Join(root, "darwin-install", "bin", "rose"),
				goos:       "darwin",
				goarch:     "arm64",
			},
			dirs: []string{filepath.Join(root, "darwin-install", "lib", "rose")},
			want: filepath.Join(root, "darwin-install", "lib", "rose"),
		},
		{
			name: "windows release layout",
			search: libOllamaPathSearch{
				executable: filepath.Join(root, "windows-release", "rose.exe"),
				goos:       "windows",
				goarch:     "amd64",
			},
			dirs: []string{filepath.Join(root, "windows-release", "lib", "rose")},
			want: filepath.Join(root, "windows-release", "lib", "rose"),
		},
		{
			name: "windows standard install layout",
			search: libOllamaPathSearch{
				executable: filepath.Join(root, "windows-install", "bin", "rose.exe"),
				goos:       "windows",
				goarch:     "amd64",
			},
			dirs: []string{filepath.Join(root, "windows-install", "lib", "rose")},
			want: filepath.Join(root, "windows-install", "lib", "rose"),
		},
		{
			name: "linux standard install layout",
			search: libOllamaPathSearch{
				executable: filepath.Join(root, "linux-install", "bin", "rose"),
				goos:       "linux",
				goarch:     "amd64",
			},
			dirs: []string{filepath.Join(root, "linux-install", "lib", "rose")},
			want: filepath.Join(root, "linux-install", "lib", "rose"),
		},
		{
			name: "local linux underscore dist layout",
			search: libOllamaPathSearch{
				executable: filepath.Join(root, "linux-dev", "rose"),
				goos:       "linux",
				goarch:     "amd64",
			},
			dirs: []string{filepath.Join(root, "linux-dev", "dist", "linux_amd64", "lib", "rose")},
			want: filepath.Join(root, "linux-dev", "dist", "linux_amd64", "lib", "rose"),
		},
		{
			name: "mlx-only standard install layout",
			search: libOllamaPathSearch{
				executable: filepath.Join(root, "mlx-install", "bin", "rose"),
				goos:       "linux",
				goarch:     "amd64",
			},
			dirs: []string{filepath.Join(root, "mlx-install", "lib", "rose")},
			want: filepath.Join(root, "mlx-install", "lib", "rose"),
		},
		{
			name: "darwin local build layout before executable directory fallback",
			search: libOllamaPathSearch{
				executable: filepath.Join(root, "darwin-dev", "rose"),
				goos:       "darwin",
				goarch:     "arm64",
			},
			dirs: []string{filepath.Join(root, "darwin-dev", "build", "lib", "rose")},
			want: filepath.Join(root, "darwin-dev", "build", "lib", "rose"),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			for _, dir := range tt.dirs {
				if err := os.MkdirAll(dir, 0o755); err != nil {
					t.Fatal(err)
				}
			}

			got := findLibOllamaPath(tt.search)
			if got != tt.want {
				t.Fatalf("findLibOllamaPath() = %q, want %q; candidates: %v", got, tt.want, libOllamaPathCandidates(tt.search))
			}
		})
	}
}

// TestFindLibOllamaPathIgnoresForeignWorkingDir is the regression test
// for the PLE Stage B discovery failure (2026-12-10): library-path
// resolution is rooted at the executable only, so a serve launched
// from an unrelated working directory resolves the same bundled
// library root as one launched from the tree.
func TestFindLibOllamaPathIgnoresForeignWorkingDir(t *testing.T) {
	root := t.TempDir()

	installLib := filepath.Join(root, "install", "lib", "rose")
	if err := os.MkdirAll(installLib, 0o755); err != nil {
		t.Fatal(err)
	}
	foreign := filepath.Join(root, "foreign")
	if err := os.MkdirAll(filepath.Join(foreign, "build", "lib", "rose"), 0o755); err != nil {
		t.Fatal(err)
	}

	prev, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(foreign); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = os.Chdir(prev) }()

	got := findLibOllamaPath(libOllamaPathSearch{
		executable: filepath.Join(root, "install", "bin", "rose"),
		goos:       "linux",
		goarch:     "amd64",
	})
	if got != installLib {
		t.Fatalf("findLibOllamaPath() = %q, want %q; candidates: %v", got, installLib, libOllamaPathCandidates(libOllamaPathSearch{executable: filepath.Join(root, "install", "bin", "rose"), goos: "linux", goarch: "amd64"}))
	}

	// A bare executable must fall back to its own directory, never to
	// a layout that exists only under the working directory.
	bareDir := filepath.Join(root, "bare")
	if err := os.MkdirAll(bareDir, 0o755); err != nil {
		t.Fatal(err)
	}
	got = findLibOllamaPath(libOllamaPathSearch{
		executable: filepath.Join(bareDir, "rose"),
		goos:       "linux",
		goarch:     "amd64",
	})
	if got != bareDir {
		t.Fatalf("findLibOllamaPath() = %q, want executable-directory fallback %q", got, bareDir)
	}
}
