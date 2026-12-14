package server

import (
	"crypto/sha256"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func testOpsKeyStore(t *testing.T) *opsKeyStore {
	t.Helper()
	return &opsKeyStore{path: filepath.Join(t.TempDir(), "ops_keys.json")}
}

func TestOpsKeyIssueAuthenticateRevoke(t *testing.T) {
	st := testOpsKeyStore(t)

	plaintext, info, err := st.issue("ci runner", false)
	if err != nil {
		t.Fatalf("issue: %v", err)
	}
	if !strings.HasPrefix(plaintext, "rose_") {
		t.Fatalf("plaintext %q missing rose_ prefix", plaintext)
	}
	if info.ID == "" || info.Label != "ci runner" || info.Admin {
		t.Fatalf("unexpected key info: %+v", info)
	}

	digest := sha256.Sum256([]byte(plaintext))
	got, ok := st.authenticateDigest(digest)
	if !ok || got.ID != info.ID {
		t.Fatalf("authenticate issued key: ok=%v got=%+v", ok, got)
	}

	wrong := sha256.Sum256([]byte("rose_not-the-key"))
	if _, ok := st.authenticateDigest(wrong); ok {
		t.Fatal("authenticate accepted a wrong key")
	}

	if _, err := st.revoke(info.ID); err != nil {
		t.Fatalf("revoke: %v", err)
	}
	if _, ok := st.authenticateDigest(digest); ok {
		t.Fatal("authenticate accepted a revoked key")
	}
	if _, err := st.revoke(info.ID); !errors.Is(err, ErrOpsKeyAlreadyRevoked) {
		t.Fatalf("second revoke: got %v, want ErrOpsKeyAlreadyRevoked", err)
	}
	if _, err := st.revoke("key_missing"); !errors.Is(err, ErrOpsKeyNotFound) {
		t.Fatalf("revoke missing: got %v, want ErrOpsKeyNotFound", err)
	}
}

func TestOpsKeyPlaintextNeverStored(t *testing.T) {
	st := testOpsKeyStore(t)

	plaintext, _, err := st.issue("ci runner", false)
	if err != nil {
		t.Fatalf("issue: %v", err)
	}

	data, err := os.ReadFile(st.path)
	if err != nil {
		t.Fatalf("read store: %v", err)
	}
	if strings.Contains(string(data), plaintext) {
		t.Fatal("store file contains the plaintext key")
	}

	info, err := os.Stat(st.path)
	if err != nil {
		t.Fatalf("stat store: %v", err)
	}
	if perm := info.Mode().Perm(); perm != 0o600 {
		t.Fatalf("store permissions %o, want 600", perm)
	}
}

func TestOpsKeyStoreReloadAcrossInstances(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ops_keys.json")
	st1 := &opsKeyStore{path: path}
	st2 := &opsKeyStore{path: path}

	plaintext, info, err := st1.issue("shared", false)
	if err != nil {
		t.Fatalf("issue: %v", err)
	}

	digest := sha256.Sum256([]byte(plaintext))
	got, ok := st2.authenticateDigest(digest)
	if !ok || got.ID != info.ID {
		t.Fatalf("second instance authenticate: ok=%v got=%+v", ok, got)
	}

	if _, err := st2.revoke(info.ID); err != nil {
		t.Fatalf("revoke via second instance: %v", err)
	}
	if _, ok := st1.authenticateDigest(digest); ok {
		t.Fatal("first instance still accepts a key revoked by the second")
	}
}

func TestOpsKeyLabelValidation(t *testing.T) {
	st := testOpsKeyStore(t)

	for _, label := range []string{"", "   ", "line\nbreak", "tab\there", strings.Repeat("x", MaxOpsKeyLabelBytes+1)} {
		if _, _, err := st.issue(label, false); !errors.Is(err, ErrOpsKeyInvalidLabel) {
			t.Fatalf("issue label %q: got %v, want ErrOpsKeyInvalidLabel", label, err)
		}
	}
	if _, _, err := st.issue("perfectly fine label", true); err != nil {
		t.Fatalf("issue valid label: %v", err)
	}
}

func TestOpsKeyStoreFull(t *testing.T) {
	st := testOpsKeyStore(t)

	for i := 0; i < MaxOpsKeys; i++ {
		if _, _, err := st.issue("bulk", false); err != nil {
			t.Fatalf("issue %d: %v", i, err)
		}
	}
	if _, _, err := st.issue("one too many", false); !errors.Is(err, ErrOpsKeyStoreFull) {
		t.Fatalf("issue beyond bound: got %v, want ErrOpsKeyStoreFull", err)
	}
}
