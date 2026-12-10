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
