package llm

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// writePLETestFile writes content to a fresh file in dir and returns
// its path and manifest-form digest.
func writePLETestFile(t *testing.T, dir, name, content string) (string, string) {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	digest, err := hashFileSHA256(path)
	if err != nil {
		t.Fatal(err)
	}
	return path, digest
}

func TestAppendPLEArgs(t *testing.T) {
	base := []string{"--model", "main.gguf", "--port", "1234"}

	t.Run("no table leaves params unchanged", func(t *testing.T) {
		got := appendPLEArgs(slices.Clone(base), "")
		if !slices.Equal(got, base) {
			t.Fatalf("expected params unchanged, got %v", got)
		}
	})

	t.Run("table appends the ple route with the CPU pin", func(t *testing.T) {
		got := appendPLEArgs(slices.Clone(base), "/models/table.gguf")
		want := append(slices.Clone(base),
			"--ple", "/models/table.gguf",
			"-ot", "per_layer_token_embd=CPU")
		if !slices.Equal(got, want) {
			t.Fatalf("expected %v, got %v", want, got)
		}
	})
}

func TestVerifySplitTableArtefacts(t *testing.T) {
	dir := t.TempDir()
	mainPath, mainDigest := writePLETestFile(t, dir, "main.gguf", "main model bytes")
	tablePath, tableDigest := writePLETestFile(t, dir, "table.gguf", "ple table bytes")

	valid := LlamaServerConfig{
		PLETablePath:     tablePath,
		PLETableDigest:   tableDigest,
		ModelLayerDigest: mainDigest,
	}

	t.Run("no table configured is not a split-table profile", func(t *testing.T) {
		if err := verifySplitTableArtefacts(mainPath, LlamaServerConfig{}); err != nil {
			t.Fatalf("expected nil, got %v", err)
		}
	})

	t.Run("both artefacts pinned and intact", func(t *testing.T) {
		if err := verifySplitTableArtefacts(mainPath, valid); err != nil {
			t.Fatalf("expected nil, got %v", err)
		}
	})

	t.Run("bare hex pins are accepted", func(t *testing.T) {
		cfg := valid
		cfg.PLETableDigest = strings.TrimPrefix(tableDigest, "sha256:")
		cfg.ModelLayerDigest = strings.TrimPrefix(mainDigest, "sha256:")
		if err := verifySplitTableArtefacts(mainPath, cfg); err != nil {
			t.Fatalf("expected nil, got %v", err)
		}
	})

	t.Run("missing table is a named refusal", func(t *testing.T) {
		cfg := valid
		cfg.PLETablePath = filepath.Join(dir, "no-such-table.gguf")
		err := verifySplitTableArtefacts(mainPath, cfg)
		if !errors.Is(err, ErrPLEMissingArtefact) {
			t.Fatalf("expected ErrPLEMissingArtefact, got %v", err)
		}
	})

	t.Run("missing main model is a named refusal", func(t *testing.T) {
		err := verifySplitTableArtefacts(filepath.Join(dir, "no-such-main.gguf"), valid)
		if !errors.Is(err, ErrPLEMissingArtefact) {
			t.Fatalf("expected ErrPLEMissingArtefact, got %v", err)
		}
	})

	t.Run("tampered table fails its pin", func(t *testing.T) {
		tamperedPath, _ := writePLETestFile(t, dir, "tampered.gguf", "ple table bytes, altered")
		cfg := valid
		cfg.PLETablePath = tamperedPath
		err := verifySplitTableArtefacts(mainPath, cfg)
		if !errors.Is(err, ErrPLEDigestMismatch) {
			t.Fatalf("expected ErrPLEDigestMismatch, got %v", err)
		}
	})

	t.Run("swapped main model fails its pin", func(t *testing.T) {
		otherPath, _ := writePLETestFile(t, dir, "other.gguf", "a different main model")
		err := verifySplitTableArtefacts(otherPath, valid)
		if !errors.Is(err, ErrPLEDigestMismatch) {
			t.Fatalf("expected ErrPLEDigestMismatch, got %v", err)
		}
	})

	t.Run("table without a pin is refused, never served unpinned", func(t *testing.T) {
		cfg := valid
		cfg.PLETableDigest = ""
		err := verifySplitTableArtefacts(mainPath, cfg)
		if !errors.Is(err, ErrPLEUnpinnedArtefact) {
			t.Fatalf("expected ErrPLEUnpinnedArtefact, got %v", err)
		}
	})

	t.Run("pin without a table is refused", func(t *testing.T) {
		cfg := LlamaServerConfig{PLETableDigest: tableDigest}
		err := verifySplitTableArtefacts(mainPath, cfg)
		if !errors.Is(err, ErrPLEUnpinnedArtefact) {
			t.Fatalf("expected ErrPLEUnpinnedArtefact, got %v", err)
		}
	})

	t.Run("directory in place of the table is refused", func(t *testing.T) {
		cfg := valid
		cfg.PLETablePath = dir
		err := verifySplitTableArtefacts(mainPath, cfg)
		if !errors.Is(err, ErrPLEMissingArtefact) {
			t.Fatalf("expected ErrPLEMissingArtefact, got %v", err)
		}
	})
}

func TestSplitTableStagedName(t *testing.T) {
	accepted := []string{
		"Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
		"model.gguf",
		"my model-00001-of-00002.gguf",
	}
	for _, name := range accepted {
		if got, err := splitTableStagedName(name); err != nil || got != name {
			t.Errorf("expected %q accepted unchanged, got %q, err %v", name, got, err)
		}
	}

	// The staging path is built from this manifest string, so every
	// name that could escape the staging directory — traversal,
	// nested paths, absolute paths, dot entries — is refused.
	refused := []string{
		"",
		".",
		"..",
		"../evil.gguf",
		`..\evil.gguf`,
		"sub/model.gguf",
		`sub\model.gguf`,
		"/abs/model.gguf",
		"sub/../model.gguf",
		"model.gguf/",
		"./model.gguf",
		"evil\x00.gguf",
	}
	for _, name := range refused {
		if _, err := splitTableStagedName(name); !errors.Is(err, ErrPLEUnsafeModelName) {
			t.Errorf("expected %q refused with ErrPLEUnsafeModelName, got %v", name, err)
		}
	}
}

func TestStageSplitTableMainModel(t *testing.T) {
	dir := t.TempDir()
	blobPath, _ := writePLETestFile(t, dir, "sha256-d37d1909", "main model bytes")
	const recorded = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"

	countEntries := func() int {
		entries, err := os.ReadDir(dir)
		if err != nil {
			t.Fatal(err)
		}
		return len(entries)
	}

	t.Run("stages a hardlink under the recorded name beside the blob", func(t *testing.T) {
		staged, stageDir, err := stageSplitTableMainModel(blobPath, recorded)
		if err != nil {
			t.Fatal(err)
		}
		defer os.RemoveAll(stageDir)

		if filepath.Dir(stageDir) != dir {
			t.Fatalf("staging directory %q is not beside the blob in %q", stageDir, dir)
		}
		if filepath.Dir(staged) != stageDir || filepath.Base(staged) != recorded {
			t.Fatalf("staged path %q is not the recorded name inside the staging directory", staged)
		}
		blobInfo, err := os.Stat(blobPath)
		if err != nil {
			t.Fatal(err)
		}
		stagedInfo, err := os.Stat(staged)
		if err != nil {
			t.Fatal(err)
		}
		if !os.SameFile(blobInfo, stagedInfo) {
			t.Fatal("staged file is not a hardlink to the blob")
		}
		content, err := os.ReadFile(staged)
		if err != nil {
			t.Fatal(err)
		}
		if string(content) != "main model bytes" {
			t.Fatalf("staged content %q, want the blob's bytes", content)
		}
	})

	t.Run("a traversal name is refused and stages nothing", func(t *testing.T) {
		before := countEntries()
		if _, _, err := stageSplitTableMainModel(blobPath, "../../evil.gguf"); !errors.Is(err, ErrPLEUnsafeModelName) {
			t.Fatalf("expected ErrPLEUnsafeModelName, got %v", err)
		}
		if after := countEntries(); after != before {
			t.Fatalf("refused staging left artefacts behind: %d entries before, %d after", before, after)
		}
		if _, err := os.Stat(filepath.Join(filepath.Dir(dir), "evil.gguf")); !os.IsNotExist(err) {
			t.Fatalf("traversal name escaped the staging directory: stat err %v", err)
		}
	})

	t.Run("a missing blob fails closed as a staging refusal", func(t *testing.T) {
		before := countEntries()
		missing := filepath.Join(dir, "sha256-no-such-blob")
		if _, _, err := stageSplitTableMainModel(missing, recorded); !errors.Is(err, ErrPLEStageArtefact) {
			t.Fatalf("expected ErrPLEStageArtefact, got %v", err)
		}
		if after := countEntries(); after != before {
			t.Fatalf("failed staging left its directory behind: %d entries before, %d after", before, after)
		}
	})
}
