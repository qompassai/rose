package llm

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"

	"github.com/qompassai/rose/ml"
)

type llamaCppBinarySearch struct {
	libOllamaPath string
	executable    string
	goos          string
	goarch        string
}

func defaultLlamaCppBinarySearch() llamaCppBinarySearch {
	executable, _ := os.Executable()
	if executable != "" {
		if eval, err := filepath.EvalSymlinks(executable); err == nil {
			executable = eval
		}
	}

	return llamaCppBinarySearch{
		libOllamaPath: ml.LibOllamaPath,
		executable:    executable,
		goos:          runtime.GOOS,
		goarch:        runtime.GOARCH,
	}
}

func findLlamaCppBinary(name string, search llamaCppBinarySearch) (string, []string, error) {
	candidates := llamaCppBinaryCandidates(name, search)
	for _, path := range candidates {
		if _, err := os.Stat(path); err == nil {
			return path, candidates, nil
		}
	}

	return "", candidates, os.ErrNotExist
}

// llamaCppBinaryCandidates lists the locations searched for a bundled
// llama.cpp binary. Every candidate is rooted at the rose executable's
// own tree (its install layout, its local build/dist layouts, or its
// build outputs) or at ml.LibOllamaPath, which is itself resolved from
// the executable. The process working directory is deliberately never
// consulted: a serve launched from an unrelated directory must find the
// same binary as one launched from the tree (PLE Stage B, 2026-12-10 —
// a restart whose cwd was outside the tree failed with "llama-server
// binary not found" while the identical binary worked from the tree).
func llamaCppBinaryCandidates(name string, search llamaCppBinarySearch) []string {
	goos := search.goos
	if goos == "" {
		goos = runtime.GOOS
	}
	goarch := search.goarch
	if goarch == "" {
		goarch = runtime.GOARCH
	}

	suffix := llamaCppBinaryName(name, goos)
	seen := map[string]bool{}
	var candidates []string
	add := func(dir string) {
		if dir == "" {
			return
		}
		path := filepath.Clean(filepath.Join(dir, suffix))
		if !seen[path] {
			seen[path] = true
			candidates = append(candidates, path)
		}
	}

	add(search.libOllamaPath)

	addPackagedLayoutDirs := func(base string) {
		if base == "" {
			return
		}
		switch goos {
		case "darwin":
			// macOS tarballs and apps colocate llama.cpp helpers with rose.
			add(base)
			// Per-architecture local dist output keeps helpers under lib/rose.
			add(filepath.Join(base, "lib", "rose"))
			// Standard CMake installs put rose in bin/ and helpers in ../lib/rose/.
			add(filepath.Join(base, "..", "lib", "rose"))
		case "linux":
			// Linux packages install rose in bin/ and helpers in ../lib/rose/.
			add(filepath.Join(base, "..", "lib", "rose"))
		case "windows":
			// Windows packages keep rose.exe at top level with lib/ as a peer.
			add(filepath.Join(base, "lib", "rose"))
			// Standard CMake installs put rose.exe in bin/ and helpers in ../lib/rose/.
			add(filepath.Join(base, "..", "lib", "rose"))
		default:
			add(filepath.Join(base, "lib", "rose"))
			add(filepath.Join(base, "..", "lib", "rose"))
		}
	}

	addLocalLayoutDirs := func(base string) {
		if base == "" {
			return
		}
		add(filepath.Join(base, "build", "lib", "rose"))
		add(filepath.Join(base, "dist", goos+"-"+goarch, "lib", "rose"))
		if goos+"_"+goarch != goos+"-"+goarch {
			add(filepath.Join(base, "dist", goos+"_"+goarch, "lib", "rose"))
		}
		if goos == "darwin" {
			add(filepath.Join(base, "dist", "darwin"))
		}
	}

	addBuildOutputDirs := func(base string) {
		if base == "" {
			return
		}
		matches, _ := filepath.Glob(filepath.Join(base, "build", "llama-server-*", "bin"))
		slices.SortFunc(matches, func(a, b string) int {
			if rank := llamaCppBuildOutputRank(a) - llamaCppBuildOutputRank(b); rank != 0 {
				return rank
			}
			return strings.Compare(a, b)
		})
		for _, m := range matches {
			add(m)
		}
	}

	if search.executable != "" {
		exeDir := filepath.Dir(search.executable)
		addPackagedLayoutDirs(exeDir)
		addLocalLayoutDirs(exeDir)
		addBuildOutputDirs(exeDir)
	}

	return candidates
}

func llamaCppBinaryName(name, goos string) string {
	if goos == "windows" && filepath.Ext(name) == "" {
		return name + ".exe"
	}
	return name
}

func llamaCppBuildOutputRank(path string) int {
	if strings.Contains(path, "llama-server-darwin") ||
		strings.Contains(path, "llama-server-cuda") ||
		strings.Contains(path, "llama-server-rocm") {
		return 0
	}
	return 1
}
