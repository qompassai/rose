package server

import (
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/qompassai/rose/envconfig"
	"github.com/qompassai/rose/internal/xdg"
)

// Ops API keys.
//
// This store is the credential base for Rose's served APIs and the ops
// console (ops_console.go): named API keys an operator issues, lists,
// and revokes with `rose ops key ...` or the console API. A key's
// plaintext is shown exactly once, at issue. The store file holds only
// SHA-256 digests, so reading the file does not yield a usable
// credential, and key material is never logged or written anywhere else.
//
// Enforcement model (kept in sync with docs/ops-console.md): while the
// store holds no key record and ROSE_API_TOKEN is unset, the API is
// unauthenticated, exactly as upstream. Issuing the first key turns
// authentication on for the /api/ and /v1/ trees: requests must then
// carry a valid key (or ROSE_API_TOKEN, when set). Revoking a key
// refuses it from the next request on — the store is re-read whenever
// the file changes, so the CLI and a running server never disagree
// about which keys are live. Authentication stays on while any record
// exists, so revoking the last active key never silently reopens the
// API; returning to the unauthenticated default means deleting the
// store file, an operator act on the host.

const (
	// MaxOpsKeys bounds the number of active keys in the store. Issue
	// beyond the bound is refused rather than letting the file grow
	// without limit.
	MaxOpsKeys = 256

	// MaxOpsKeyRecords bounds total records (active plus revoked) kept
	// in the store file.
	MaxOpsKeyRecords = 1024

	// MaxOpsKeyLabelBytes bounds a key label. Labels are operator text
	// shown in the console and the request log; they are not secrets.
	MaxOpsKeyLabelBytes = 128

	maxOpsKeysFileBytes = 4 << 20

	opsKeyPlaintextPrefix = "rose_"
	opsKeysFileVersion    = 1
	opsKeyRandomBytes     = 32
	opsKeyIDRandomBytes   = 8
)

var (
	ErrOpsKeyNotFound       = errors.New("ops api key not found")
	ErrOpsKeyAlreadyRevoked = errors.New("ops api key already revoked")
	ErrOpsKeyStoreFull      = errors.New("ops api key store is full")
	ErrOpsKeyInvalidLabel   = errors.New("invalid ops api key label")
)

// opsKeyRecord is one stored key. DigestHex is the SHA-256 of the
// plaintext key; the plaintext itself is never stored.
type opsKeyRecord struct {
	ID         string     `json:"id"`
	Label      string     `json:"label"`
	DigestHex  string     `json:"digest"`
	Admin      bool       `json:"admin,omitempty"`
	CreatedAt  time.Time  `json:"created_at"`
	LastUsedAt *time.Time `json:"last_used_at,omitempty"`
	RevokedAt  *time.Time `json:"revoked_at,omitempty"`
}

func (r *opsKeyRecord) active() bool { return r.RevokedAt == nil }

func (r *opsKeyRecord) info() OpsKeyInfo {
	return OpsKeyInfo{
		ID:         r.ID,
		Label:      r.Label,
		Admin:      r.Admin,
		CreatedAt:  r.CreatedAt,
		LastUsedAt: r.LastUsedAt,
		RevokedAt:  r.RevokedAt,
	}
}

// OpsKeyInfo is the non-secret view of a key: everything except the
// digest. It is what list/status surfaces may show.
type OpsKeyInfo struct {
	ID         string     `json:"id"`
	Label      string     `json:"label"`
	Admin      bool       `json:"admin"`
	CreatedAt  time.Time  `json:"created_at"`
	LastUsedAt *time.Time `json:"last_used_at,omitempty"`
	RevokedAt  *time.Time `json:"revoked_at,omitempty"`
}

type opsKeysFile struct {
	Version int            `json:"version"`
	Keys    []opsKeyRecord `json:"keys"`
}

// opsKeyStore is a file-backed key store. The zero value is not ready;
// use opsKeyStoreFor. All methods are safe for concurrent use.
type opsKeyStore struct {
	path string

	mu            sync.Mutex
	loaded        bool
	loadedModTime time.Time
	loadedSize    int64
	keys          []opsKeyRecord
}

var (
	opsKeyStoresMu sync.Mutex
	opsKeyStores   = map[string]*opsKeyStore{}
)

func opsKeyStoreFor(path string) *opsKeyStore {
	opsKeyStoresMu.Lock()
	defer opsKeyStoresMu.Unlock()
	st, ok := opsKeyStores[path]
	if !ok {
		st = &opsKeyStore{path: path}
		opsKeyStores[path] = st
	}
	return st
}

// opsKeysFilePath resolves the store path: ROSE_OPS_KEYS_FILE when set,
// else ops_keys.json in the XDG config home, beside the identity key.
func opsKeysFilePath() (string, error) {
	if p := envconfig.OpsKeysFile(); p != "" {
		return p, nil
	}
	configHome, err := xdg.ConfigHome()
	if err != nil {
		return "", fmt.Errorf("resolve ops keys file path: %w", err)
	}
	return filepath.Join(configHome, "ops_keys.json"), nil
}

func defaultOpsKeyStore() (*opsKeyStore, error) {
	path, err := opsKeysFilePath()
	if err != nil {
		return nil, err
	}
	return opsKeyStoreFor(path), nil
}

// snapshot returns a copy of the current records, reloading the store
// file first if it changed on disk since the last load. A missing file
// is an empty store, not an error: no key has been issued yet.
func (st *opsKeyStore) snapshot() ([]opsKeyRecord, error) {
	st.mu.Lock()
	defer st.mu.Unlock()
	if err := st.reloadLocked(); err != nil {
		return nil, err
	}
	out := make([]opsKeyRecord, len(st.keys))
	copy(out, st.keys)
	return out, nil
}

func (st *opsKeyStore) reloadLocked() error {
	info, err := os.Stat(st.path)
	if errors.Is(err, os.ErrNotExist) {
		st.keys = nil
		st.loaded = true
		st.loadedModTime = time.Time{}
		st.loadedSize = 0
		return nil
	}
	if err != nil {
		return fmt.Errorf("stat ops keys file: %w", err)
	}
	if st.loaded && info.ModTime().Equal(st.loadedModTime) && info.Size() == st.loadedSize {
		return nil
	}

	f, err := os.Open(st.path)
	if err != nil {
		return fmt.Errorf("open ops keys file: %w", err)
	}
	defer f.Close()

	data, err := io.ReadAll(io.LimitReader(f, maxOpsKeysFileBytes+1))
	if err != nil {
		return fmt.Errorf("read ops keys file: %w", err)
	}
	if len(data) > maxOpsKeysFileBytes {
		return fmt.Errorf("ops keys file exceeds %d bytes", maxOpsKeysFileBytes)
	}

	var file opsKeysFile
	if err := json.Unmarshal(data, &file); err != nil {
		return fmt.Errorf("parse ops keys file: %w", err)
	}
	if file.Version != opsKeysFileVersion {
		return fmt.Errorf("unsupported ops keys file version %d", file.Version)
	}
	if len(file.Keys) > MaxOpsKeyRecords {
		return fmt.Errorf("ops keys file holds %d records, bound is %d", len(file.Keys), MaxOpsKeyRecords)
	}

	st.keys = file.Keys
	st.loaded = true
	st.loadedModTime = info.ModTime()
	st.loadedSize = info.Size()
	return nil
}

// saveLocked persists st.keys atomically: write a 0600 temp file in the
// same directory, then rename over the store file, so a crash never
// leaves a torn store and the file is never world-readable.
func (st *opsKeyStore) saveLocked() error {
	data, err := json.MarshalIndent(opsKeysFile{Version: opsKeysFileVersion, Keys: st.keys}, "", "  ")
	if err != nil {
		return fmt.Errorf("encode ops keys file: %w", err)
	}

	dir := filepath.Dir(st.path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create ops keys directory: %w", err)
	}

	tmp, err := os.CreateTemp(dir, ".ops_keys-*.tmp")
	if err != nil {
		return fmt.Errorf("create ops keys temp file: %w", err)
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)

	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return fmt.Errorf("write ops keys temp file: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("close ops keys temp file: %w", err)
	}
	if err := os.Rename(tmpName, st.path); err != nil {
		return fmt.Errorf("replace ops keys file: %w", err)
	}

	if info, err := os.Stat(st.path); err == nil {
		st.loaded = true
		st.loadedModTime = info.ModTime()
		st.loadedSize = info.Size()
	}
	return nil
}

func validateOpsKeyLabel(label string) error {
	if label == "" {
		return errors.New("ops api key label is required")
	}
	if len(label) > MaxOpsKeyLabelBytes {
		return fmt.Errorf("ops api key label exceeds %d bytes", MaxOpsKeyLabelBytes)
	}
	if !utf8.ValidString(label) {
		return errors.New("ops api key label is not valid UTF-8")
	}
	for _, r := range label {
		if r < 0x20 || r == 0x7f {
			return errors.New("ops api key label contains control characters")
		}
	}
	return nil
}

// issue creates a new key and returns its plaintext — the only moment
// the plaintext exists outside the caller's hands.
func (st *opsKeyStore) issue(label string, admin bool) (string, OpsKeyInfo, error) {
	label = strings.TrimSpace(label)
	if err := validateOpsKeyLabel(label); err != nil {
		return "", OpsKeyInfo{}, fmt.Errorf("%w: %s", ErrOpsKeyInvalidLabel, err)
	}

	raw := make([]byte, opsKeyRandomBytes)
	if _, err := rand.Read(raw); err != nil {
		return "", OpsKeyInfo{}, fmt.Errorf("generate ops api key: %w", err)
	}
	plaintext := opsKeyPlaintextPrefix + base64.RawURLEncoding.EncodeToString(raw)

	idRaw := make([]byte, opsKeyIDRandomBytes)
	if _, err := rand.Read(idRaw); err != nil {
		return "", OpsKeyInfo{}, fmt.Errorf("generate ops api key id: %w", err)
	}

	digest := sha256.Sum256([]byte(plaintext))
	rec := opsKeyRecord{
		ID:        "key_" + hex.EncodeToString(idRaw),
		Label:     label,
		DigestHex: hex.EncodeToString(digest[:]),
		Admin:     admin,
		CreatedAt: time.Now().UTC(),
	}

	st.mu.Lock()
	defer st.mu.Unlock()
	if err := st.reloadLocked(); err != nil {
		return "", OpsKeyInfo{}, err
	}
	active := 0
	for _, k := range st.keys {
		if k.active() {
			active++
		}
	}
	if active >= MaxOpsKeys || len(st.keys) >= MaxOpsKeyRecords {
		return "", OpsKeyInfo{}, ErrOpsKeyStoreFull
	}
	st.keys = append(st.keys, rec)
	if err := st.saveLocked(); err != nil {
		return "", OpsKeyInfo{}, err
	}
	return plaintext, rec.info(), nil
}

// authenticateDigest reports the active key whose digest matches the
// presented credential's digest. Every active record is compared in
// constant time and the scan never exits early, so it does not reveal
// which record matched. On a match the key's last-used time is updated
// (throttled to one write per minute per key).
func (st *opsKeyStore) authenticateDigest(digest [32]byte) (OpsKeyInfo, bool) {
	keys, err := st.snapshot()
	if err != nil {
		slog.Error("ops key store unavailable during authentication", "error", err)
		return OpsKeyInfo{}, false
	}

	var match *opsKeyRecord
	for i := range keys {
		if !keys[i].active() {
			continue
		}
		want, err := hex.DecodeString(keys[i].DigestHex)
		if err != nil || len(want) != sha256.Size {
			continue
		}
		if subtle.ConstantTimeCompare(digest[:], want) == 1 {
			rec := keys[i]
			match = &rec
		}
	}
	if match == nil {
		return OpsKeyInfo{}, false
	}
	st.touch(match.ID)
	return match.info(), true
}

func (st *opsKeyStore) touch(id string) {
	st.mu.Lock()
	defer st.mu.Unlock()
	if err := st.reloadLocked(); err != nil {
		slog.Debug("ops key last-used update skipped", "error", err)
		return
	}
	for i := range st.keys {
		if st.keys[i].ID != id {
			continue
		}
		now := time.Now().UTC()
		if st.keys[i].LastUsedAt != nil && now.Sub(*st.keys[i].LastUsedAt) < time.Minute {
			return
		}
		st.keys[i].LastUsedAt = &now
		if err := st.saveLocked(); err != nil {
			slog.Debug("ops key last-used update failed", "error", err)
		}
		return
	}
}

// activeKeys returns the non-revoked records. A store read error is
// returned, never swallowed: callers deciding authentication must fail
// closed rather than mistake a broken store for an empty one.
func (st *opsKeyStore) activeKeys() ([]opsKeyRecord, error) {
	keys, err := st.snapshot()
	if err != nil {
		return nil, err
	}
	out := make([]opsKeyRecord, 0, len(keys))
	for _, k := range keys {
		if k.active() {
			out = append(out, k)
		}
	}
	return out, nil
}

func (st *opsKeyStore) list() ([]OpsKeyInfo, error) {
	keys, err := st.snapshot()
	if err != nil {
		return nil, err
	}
	out := make([]OpsKeyInfo, 0, len(keys))
	for i := range keys {
		out = append(out, keys[i].info())
	}
	return out, nil
}

func (st *opsKeyStore) revoke(id string) (OpsKeyInfo, error) {
	st.mu.Lock()
	defer st.mu.Unlock()
	if err := st.reloadLocked(); err != nil {
		return OpsKeyInfo{}, err
	}
	for i := range st.keys {
		if st.keys[i].ID != id {
			continue
		}
		if !st.keys[i].active() {
			return OpsKeyInfo{}, ErrOpsKeyAlreadyRevoked
		}
		now := time.Now().UTC()
		st.keys[i].RevokedAt = &now
		if err := st.saveLocked(); err != nil {
			return OpsKeyInfo{}, err
		}
		return st.keys[i].info(), nil
	}
	return OpsKeyInfo{}, ErrOpsKeyNotFound
}

// IssueOpsKey issues a key in the default store and returns the
// plaintext, which is shown once by the caller and never stored.
func IssueOpsKey(label string, admin bool) (string, OpsKeyInfo, error) {
	st, err := defaultOpsKeyStore()
	if err != nil {
		return "", OpsKeyInfo{}, err
	}
	return st.issue(label, admin)
}

// ListOpsKeys returns the metadata of every key in the default store.
func ListOpsKeys() ([]OpsKeyInfo, error) {
	st, err := defaultOpsKeyStore()
	if err != nil {
		return nil, err
	}
	return st.list()
}

// RevokeOpsKey revokes a key in the default store by ID.
func RevokeOpsKey(id string) (OpsKeyInfo, error) {
	st, err := defaultOpsKeyStore()
	if err != nil {
		return OpsKeyInfo{}, err
	}
	return st.revoke(id)
}
