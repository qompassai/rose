package llm

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
)

func TestLlamaCppBinaryCandidates(t *testing.T) {
	root := t.TempDir()

	tests := []struct {
		name      string
		search    llamaCppBinarySearch
		want      []string
		wantFirst string
	}{
		{
			name: "linux production layout",
			search: llamaCppBinarySearch{
				executable: filepath.Join(root, "linux", "bin", "rose"),
				goos:       "linux",
				goarch:     "amd64",
			},
			want:      []string{filepath.Join(root, "linux", "lib", "rose", "llama-server")},
			wantFirst: filepath.Join(root, "linux", "lib", "rose", "llama-server"),
		},
		{
			name: "windows production layout",
			search: llamaCppBinarySearch{
				executable: filepath.Join(root, "windows", "rose.exe"),
				goos:       "windows",
				goarch:     "amd64",
			},
			want:      []string{filepath.Join(root, "windows", "lib", "rose", "llama-server.exe")},
			wantFirst: filepath.Join(root, "windows", "lib", "rose", "llama-server.exe"),
		},
		{
			name: "darwin production layout",
			search: llamaCppBinarySearch{
				executable: filepath.Join(root, "Rose.app", "Contents", "Resources", "rose"),
				goos:       "darwin",
				goarch:     "arm64",
			},
			want:      []string{filepath.Join(root, "Rose.app", "Contents", "Resources", "llama-server")},
			wantFirst: filepath.Join(root, "Rose.app", "Contents", "Resources", "llama-server"),
		},
		{
			name: "darwin standard install layout",
			search: llamaCppBinarySearch{
				executable: filepath.Join(root, "darwin", "bin", "rose"),
				goos:       "darwin",
				goarch:     "arm64",
			},
			want: []string{filepath.Join(root, "darwin", "lib", "rose", "llama-server")},
		},
		{
			name: "windows standard install layout",
			search: llamaCppBinarySearch{
				executable: filepath.Join(root, "windows", "bin", "rose.exe"),
				goos:       "windows",
				goarch:     "amd64",
			},
			want: []string{filepath.Join(root, "windows", "lib", "rose", "llama-server.exe")},
		},
		{
			name: "local per-architecture dist layout",
			search: llamaCppBinarySearch{
				executable: filepath.Join(root, "dist", "darwin-arm64", "rose"),
				goos:       "darwin",
				goarch:     "arm64",
			},
			want: []string{filepath.Join(root, "dist", "darwin-arm64", "lib", "rose", "llama-server")},
		},
		{
			name: "local top-level executable on linux",
			search: llamaCppBinarySearch{
				executable: filepath.Join(root, "rose"),
				goos:       "linux",
				goarch:     "amd64",
			},
			want: []string{
				filepath.Join(root, "build", "lib", "rose", "llama-server"),
				filepath.Join(root, "dist", "linux-amd64", "lib", "rose", "llama-server"),
				filepath.Join(root, "dist", "linux_amd64", "lib", "rose", "llama-server"),
			},
		},
		{
			name: "local top-level executable on windows",
			search: llamaCppBinarySearch{
				executable: filepath.Join(root, "rose.exe"),
				goos:       "windows",
				goarch:     "amd64",
			},
			want: []string{
				filepath.Join(root, "build", "lib", "rose", "llama-server.exe"),
				filepath.Join(root, "dist", "windows-amd64", "lib", "rose", "llama-server.exe"),
			},
		},
		{
			name: "local top-level executable on darwin",
			search: llamaCppBinarySearch{
				executable: filepath.Join(root, "rose"),
				goos:       "darwin",
				goarch:     "arm64",
			},
			want: []string{
				filepath.Join(root, "build", "lib", "rose", "llama-server"),
				filepath.Join(root, "dist", "darwin-arm64", "lib", "rose", "llama-server"),
				filepath.Join(root, "dist", "darwin", "llama-server"),
			},
		},
		{
			name: "explicit lib path stays first",
			search: llamaCppBinarySearch{
				libOllamaPath: filepath.Join(root, "install", "lib", "rose"),
				executable:    filepath.Join(root, "app", "rose"),
				goos:          "linux",
				goarch:        "amd64",
			},
			want: []string{filepath.Join(root, "install", "lib", "rose", "llama-server")},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			candidates := llamaCppBinaryCandidates("llama-server", tt.search)
			if tt.wantFirst != "" && candidates[0] != tt.wantFirst {
				t.Fatalf("first candidate = %q, want %q; all candidates: %v", candidates[0], tt.wantFirst, candidates)
			}
			if tt.search.libOllamaPath != "" && candidates[0] != tt.want[0] {
				t.Fatalf("first candidate = %q, want %q; all candidates: %v", candidates[0], tt.want[0], candidates)
			}
			for _, want := range tt.want {
				if !slices.Contains(candidates, want) {
					t.Fatalf("missing candidate %q; all candidates: %v", want, candidates)
				}
			}
		})
	}
}

func TestLlamaCppBinarySearchPrefersPlatformBuildOutput(t *testing.T) {
	root := t.TempDir()
	cpuDir := filepath.Join(root, "build", "llama-server-cpu", "bin")
	cudaDir := filepath.Join(root, "build", "llama-server-cuda", "bin")
	for _, dir := range []string{cpuDir, cudaDir} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	name := llamaCppBinaryName("llama-quantize", runtime.GOOS)
	cpuBin := filepath.Join(cpuDir, name)
	cudaBin := filepath.Join(cudaDir, name)
	for _, path := range []string{cpuBin, cudaBin} {
		if err := os.WriteFile(path, nil, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	got, _, err := findLlamaCppBinary("llama-quantize", llamaCppBinarySearch{executable: filepath.Join(root, "rose")})
	if err != nil {
		t.Fatal(err)
	}
	if got != cudaBin {
		t.Fatalf("findLlamaCppBinary = %q, want %q", got, cudaBin)
	}
}

// TestLlamaCppBinarySearchIgnoresForeignWorkingDir is the regression
// test for the PLE Stage B discovery failure (2026-12-10): a rose serve
// restarted with its working directory outside the tree reported
// "llama-server binary not found" even though the bundled server sat in
// the executable's own build tree. Discovery is rooted at the
// executable only; a foreign working directory — even one containing a
// complete decoy layout — must neither redirect nor rescue it.
func TestLlamaCppBinarySearchIgnoresForeignWorkingDir(t *testing.T) {
	name := llamaCppBinaryName("llama-server", runtime.GOOS)

	// The executable's own tree, with the bundled server in its local
	// build layout.
	exeTree := t.TempDir()
	exe := filepath.Join(exeTree, "rose")
	want := filepath.Join(exeTree, "build", "lib", "rose", name)
	if err := os.MkdirAll(filepath.Dir(want), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(want, nil, 0o755); err != nil {
		t.Fatal(err)
	}

	// A foreign working directory carrying a decoy server in the same
	// layout shape.
	foreign := t.TempDir()
	decoy := filepath.Join(foreign, "build", "lib", "rose", name)
	if err := os.MkdirAll(filepath.Dir(decoy), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(decoy, nil, 0o755); err != nil {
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

	search := llamaCppBinarySearch{executable: exe, goos: runtime.GOOS, goarch: runtime.GOARCH}
	for _, candidate := range llamaCppBinaryCandidates("llama-server", search) {
		if strings.HasPrefix(candidate, foreign+string(filepath.Separator)) {
			t.Fatalf("candidate %q is rooted at the foreign working directory; all candidates: %v", candidate, llamaCppBinaryCandidates("llama-server", search))
		}
	}
	got, _, err := findLlamaCppBinary("llama-server", search)
	if err != nil {
		t.Fatal(err)
	}
	if got != want {
		t.Fatalf("findLlamaCppBinary = %q, want the executable-tree server %q", got, want)
	}

	// The production search must not feed the process working
	// directory into discovery at all: run from inside the decoy tree,
	// the default search (whose executable is this test binary, far
	// from any bundled layout) must not surface the decoy.
	if _, _, err := findLlamaCppBinary("llama-server", defaultLlamaCppBinarySearch()); err == nil {
		t.Fatal("default search found a llama-server via the foreign working directory")
	}

	// A bare executable outside any layout must not be rescued by the
	// working directory's decoy.
	bare := filepath.Join(t.TempDir(), "rose")
	if _, _, err := findLlamaCppBinary("llama-server", llamaCppBinarySearch{executable: bare, goos: runtime.GOOS, goarch: runtime.GOARCH}); err == nil {
		t.Fatal("findLlamaCppBinary succeeded for a bare executable from a foreign working directory; the working directory must not feed discovery")
	}
}
