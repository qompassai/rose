package llm

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

// Split-table (PLE) serving support.
//
// A split-table model pairs a main GGUF with a per-layer embedding
// (PLE) table GGUF. llama-server loads the table via --ple and keeps
// its tensor in host RAM while the main model follows the normal GPU
// placement path. The pair is the profile: serving the main model
// without its table would serve a different model than the profile
// names, so both artefacts are verified against the manifest digest
// pins before the process starts, and any failure is a named refusal.
// There is no fallback path that serves without the table.

const (
	// pleHashBufferBytes bounds the streaming buffer used when hashing
	// a pinned artefact. The artefacts are tens of GiB; the hash is
	// streamed, never held in memory.
	pleHashBufferBytes = 1 << 20
	// pleTensorName is the GGUF tensor a PLE table carries and the
	// llama.cpp override-tensor key used to pin it to host RAM.
	pleTensorName = "per_layer_token_embd"
)

var (
	// ErrPLEMissingArtefact reports a split-table artefact named by
	// the profile that does not exist on disk.
	ErrPLEMissingArtefact = errors.New("split-table profile refused: artefact missing")
	// ErrPLEDigestMismatch reports an artefact whose SHA-256 does not
	// equal the profile's manifest pin.
	ErrPLEDigestMismatch = errors.New("split-table profile refused: artefact digest mismatch")
	// ErrPLEUnpinnedArtefact reports a split-table profile that names
	// an artefact without the digest pin the profile must carry, or a
	// pin without the artefact it pins.
	ErrPLEUnpinnedArtefact = errors.New("split-table profile refused: artefact has no digest pin")
	// ErrPLEUnsafeModelName reports a split-table profile whose
	// manifest-recorded main model filename cannot serve as a
	// staging name: it is empty or not a plain filename. The staging
	// path is built from this manifest string, so anything that
	// could escape the staging directory is refused outright.
	ErrPLEUnsafeModelName = errors.New("split-table profile refused: manifest model filename is not a plain filename")
	// ErrPLEStageArtefact reports a split-table profile whose main
	// model could not be staged under its recorded filename.
	// Staging is a hardlink into a runner-owned directory on the
	// blob's own filesystem; any failure is a refusal — the artefact
	// is never copied, and the blob path (whose name collapses the
	// split derivation this staging restores) is never passed in
	// its place.
	ErrPLEStageArtefact = errors.New("split-table profile refused: could not stage main model under its recorded filename")
)

// appendPLEArgs adds the split-table launch flags for a profile whose
// PLE table lives at pleTablePath: --ple loads the table, and the
// tensor override pins it to host RAM (the recipe's placement; the
// main model keeps the caller's GPU placement). A profile without a
// table gets its params back unchanged.
func appendPLEArgs(params []string, pleTablePath string) []string {
	if pleTablePath == "" {
		return params
	}
	return append(params,
		"--ple", pleTablePath,
		"-ot", pleTensorName+"=CPU",
	)
}

// verifySplitTableArtefacts checks both artefacts of a split-table
// profile against their manifest pins before llama-server starts: the
// PLE table against config.PLETableDigest and the main model file
// against config.ModelLayerDigest. A profile with no table configured
// is not a split-table profile and verifies trivially. Any failure is
// a named refusal; the caller must not start the process.
func verifySplitTableArtefacts(modelPath string, config LlamaServerConfig) error {
	if config.PLETablePath == "" {
		if config.PLETableDigest != "" {
			return fmt.Errorf("%w: ple table digest pinned but no table path configured",
				ErrPLEUnpinnedArtefact)
		}
		return nil
	}
	if err := verifyPinnedArtefact("ple table", config.PLETablePath, config.PLETableDigest); err != nil {
		return err
	}
	return verifyPinnedArtefact("main model", modelPath, config.ModelLayerDigest)
}

// verifyPinnedArtefact stats and SHA-256-hashes the artefact at path
// and compares the digest with the profile's pin. Digests are accepted
// in manifest form ("sha256:<hex>") or as bare hex.
func verifyPinnedArtefact(role, path, pin string) error {
	if pin == "" {
		return fmt.Errorf("%w: %s at %s", ErrPLEUnpinnedArtefact, role, path)
	}
	info, err := os.Stat(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("%w: %s at %s", ErrPLEMissingArtefact, role, path)
		}
		return fmt.Errorf("split-table profile: stat %s at %s: %w", role, path, err)
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("%w: %s at %s is not a regular file", ErrPLEMissingArtefact, role, path)
	}
	digest, err := hashFileSHA256(path)
	if err != nil {
		return fmt.Errorf("split-table profile: hash %s at %s: %w", role, path, err)
	}
	if digest != normalizeDigest(pin) {
		return fmt.Errorf("%w: %s at %s: pinned %s, actual %s",
			ErrPLEDigestMismatch, role, path, normalizeDigest(pin), digest)
	}
	return nil
}

// hashFileSHA256 streams the file at path through SHA-256 with a
// bounded buffer and returns the digest in manifest form.
func hashFileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.CopyBuffer(h, f, make([]byte, pleHashBufferBytes)); err != nil {
		return "", err
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil)), nil
}

// normalizeDigest returns a digest in manifest form ("sha256:<hex>",
// lowercase), accepting a bare hex digest as well.
func normalizeDigest(digest string) string {
	digest = strings.ToLower(strings.TrimSpace(digest))
	if strings.HasPrefix(digest, "sha256:") {
		return digest
	}
	return "sha256:" + digest
}

// splitTableStagedName validates the manifest-recorded filename a
// split-table profile's main model is staged under. The name is a
// manifest string — data, not a path — so it is accepted only if it
// is a plain filename: non-empty, neither dot entry, no separator of
// either OS flavour, no NUL, and identical to its own base name and
// cleaned form. Anything else is refused, so the staged path
// filepath.Join(dir, name) cannot escape dir by construction.
func splitTableStagedName(recorded string) (string, error) {
	if recorded == "" || recorded == "." || recorded == ".." ||
		strings.ContainsAny(recorded, "/\\") || strings.ContainsRune(recorded, 0) ||
		filepath.Base(recorded) != recorded || filepath.Clean(recorded) != recorded {
		return "", fmt.Errorf("%w: %q", ErrPLEUnsafeModelName, recorded)
	}
	return recorded, nil
}

// stageSplitTableMainModel hardlinks the main model at modelPath
// into a fresh runner-owned directory under the filename the
// manifest recorded for it, and returns the staged path and the
// directory (the caller owns the directory's removal, through the
// runner's split-directory lifecycle). llama.cpp derives a split
// model's backbone list from the main file's name; rose's blob path
// carries no such name, so unstaged the PLE table is misclassified
// as a backbone shard and the load is rejected. The directory is
// created beside the blob (under the split-directory prefix, so the
// orphan pruner reaps it too), which makes the hardlink
// same-filesystem by construction; a link failure is still a named
// refusal — the artefact is never copied and the blob path is never
// passed in its place.
func stageSplitTableMainModel(modelPath, recordedName string) (string, string, error) {
	name, err := splitTableStagedName(recordedName)
	if err != nil {
		return "", "", err
	}
	dir, err := os.MkdirTemp(filepath.Dir(modelPath), splitModelDirPrefix+"ple-")
	if err != nil {
		return "", "", fmt.Errorf("%w: create staging directory beside %s: %w",
			ErrPLEStageArtefact, modelPath, err)
	}
	staged := filepath.Join(dir, name)
	if err := os.Link(modelPath, staged); err != nil {
		_ = os.RemoveAll(dir)
		return "", "", fmt.Errorf("%w: hardlink %s to %s: %w",
			ErrPLEStageArtefact, modelPath, staged, err)
	}
	return staged, dir, nil
}
