package ml

import (
	"os"
	"path/filepath"
	"runtime"
)

type libOllamaPathSearch struct {
	executable string
	goos       string
	goarch     string
}

// LibOllamaPath is the root used to find bundled llama.cpp and MLX runtime
// libraries. GPU-specific libraries live in backend subdirectories such as
// cuda_v12, rocm_v7_2, vulkan, and mlx_cuda_v13.
//
// The path is resolved from the rose executable's own tree only. The
// process working directory is deliberately never consulted: library
// discovery must not change with the directory a serve happens to be
// launched from (PLE Stage B, 2026-12-10).
var LibOllamaPath = func() string {
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	if eval, err := filepath.EvalSymlinks(exe); err == nil {
		exe = eval
	}

	return findLibOllamaPath(libOllamaPathSearch{
		executable: exe,
		goos:       runtime.GOOS,
		goarch:     runtime.GOARCH,
	})
}()

func findLibOllamaPath(search libOllamaPathSearch) string {
	candidates := libOllamaPathCandidates(search)
	for _, path := range candidates {
		if libOllamaPathExists(path) {
			return path
		}
	}

	if search.executable != "" {
		return filepath.Dir(search.executable)
	}
	return ""
}

func libOllamaPathCandidates(search libOllamaPathSearch) []string {
	goos := search.goos
	if goos == "" {
		goos = runtime.GOOS
	}
	goarch := search.goarch
	if goarch == "" {
		goarch = runtime.GOARCH
	}

	seen := map[string]bool{}
	var candidates []string
	add := func(path string) {
		if path == "" {
			return
		}
		path = filepath.Clean(path)
		if !seen[path] {
			seen[path] = true
			candidates = append(candidates, path)
		}
	}

	if search.executable != "" {
		exeDir := filepath.Dir(search.executable)
		switch goos {
		case "darwin":
			// Local dist output and standard installs keep helpers under lib/rose.
			add(filepath.Join(exeDir, "lib", "rose"))
			add(filepath.Join(exeDir, "..", "lib", "rose"))
		case "linux":
			add(filepath.Join(exeDir, "..", "lib", "rose"))
			add(filepath.Join(exeDir, "lib", "rose"))
		case "windows":
			add(filepath.Join(exeDir, "lib", "rose"))
			add(filepath.Join(exeDir, "..", "lib", "rose"))
		default:
			add(filepath.Join(exeDir, "lib", "rose"))
			add(filepath.Join(exeDir, "..", "lib", "rose"))
		}
		addLocalLibOllamaPaths(add, exeDir, goos, goarch)
		if goos == "darwin" {
			// macOS release artifacts colocate native helpers with rose.
			add(exeDir)
		}
	}

	return candidates
}

func addLocalLibOllamaPaths(add func(string), base, goos, goarch string) {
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

func libOllamaPathExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.IsDir()
}
