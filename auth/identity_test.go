package auth

import (
	"context"
	"crypto/ed25519"
	"encoding/pem"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/crypto/ssh"
)

func writeTestIdentityPair(t *testing.T, home string) (ed25519.PrivateKey, string) {
	t.Helper()
	priv, pub := writeTestSSHKey(t, home)
	path := filepath.Join(home, ".config", "rose", identityPublicKey)
	if err := os.WriteFile(path, []byte(pub+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return priv, pub
}

func TestIdentityNotProvisionedFailsClosed(t *testing.T) {
	home := testHome(t)
	_ = home

	if _, err := Sign(context.Background(), []byte("GET,/v2/token")); !errors.Is(err, ErrIdentityNotProvisioned) {
		t.Fatalf("Sign error = %v, want ErrIdentityNotProvisioned", err)
	}
	if _, err := GetPublicKey(); !errors.Is(err, ErrIdentityNotProvisioned) {
		t.Fatalf("GetPublicKey error = %v, want ErrIdentityNotProvisioned", err)
	}
	if _, err := loadSSHSigner(); !errors.Is(err, ErrIdentityNotProvisioned) {
		t.Fatalf("loadSSHSigner error = %v, want ErrIdentityNotProvisioned", err)
	}

	// The registry path keeps its own sentinel, unaffected.
	if _, err := SignRegistry(context.Background(), []byte("GET,/v2/token")); !errors.Is(err, ErrRegistryKeyNotProvisioned) {
		t.Fatalf("SignRegistry error = %v, want ErrRegistryKeyNotProvisioned", err)
	}
}

func TestIdentityNotProvisionedWithoutRoseDir(t *testing.T) {
	// A fresh home has no config directory at all: the not-provisioned
	// state must still report by name, not as a raw directory error.
	home := t.TempDir()
	t.Setenv("HOME", home)
	if err := os.Chmod(home, 0o700); err != nil {
		t.Fatal(err)
	}

	if _, err := Sign(context.Background(), []byte("GET,/v2/token")); !errors.Is(err, ErrIdentityNotProvisioned) {
		t.Fatalf("Sign error = %v, want ErrIdentityNotProvisioned", err)
	}
	if _, err := GetPublicKey(); !errors.Is(err, ErrIdentityNotProvisioned) {
		t.Fatalf("GetPublicKey error = %v, want ErrIdentityNotProvisioned", err)
	}
	if _, _, err := AdoptIdentityKeypair(); !errors.Is(err, ErrIdentityNotProvisioned) {
		t.Fatalf("AdoptIdentityKeypair error = %v, want ErrIdentityNotProvisioned", err)
	}
}

func TestProvisionIdentityKeypairCreatesPair(t *testing.T) {
	home := testHome(t)

	public, err := ProvisionIdentityKeypair()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(public, "ssh-ed25519 ") {
		t.Fatalf("provisioned public key = %q, want an ssh-ed25519 authorized key", public)
	}

	privInfo, err := os.Stat(filepath.Join(home, ".config", "rose", identityPrivateKey))
	if err != nil {
		t.Fatal(err)
	}
	if perm := privInfo.Mode().Perm(); perm != 0o600 {
		t.Fatalf("identity private key permissions = %04o, want 0600", perm)
	}
	pubBytes, err := os.ReadFile(filepath.Join(home, ".config", "rose", identityPublicKey))
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(string(pubBytes)) != public {
		t.Fatalf("identity .pub file = %q, want %q", pubBytes, public)
	}
	pubInfo, err := os.Stat(filepath.Join(home, ".config", "rose", identityPublicKey))
	if err != nil {
		t.Fatal(err)
	}
	if perm := pubInfo.Mode().Perm(); perm != 0o644 {
		t.Fatalf("identity public key permissions = %04o, want 0644", perm)
	}

	got, err := GetPublicKey()
	if err != nil || got != public {
		t.Fatalf("GetPublicKey = %q, %v; want %q", got, err, public)
	}

	data := []byte("GET,/v2/token?nonce=challenge")
	signature, err := Sign(context.Background(), data)
	if err != nil {
		t.Fatal(err)
	}
	if valid, err := VerifySignatureWithKey(data, signature, public); err != nil || !valid {
		t.Fatalf("provisioned identity key cannot sign: valid=%v err=%v", valid, err)
	}
}

func TestProvisionIdentityKeypairRefusesOverwrite(t *testing.T) {
	home := testHome(t)

	public, err := ProvisionIdentityKeypair()
	if err != nil {
		t.Fatal(err)
	}
	privBefore, err := os.ReadFile(filepath.Join(home, ".config", "rose", identityPrivateKey))
	if err != nil {
		t.Fatal(err)
	}
	pubBefore, err := os.ReadFile(filepath.Join(home, ".config", "rose", identityPublicKey))
	if err != nil {
		t.Fatal(err)
	}

	again, err := ProvisionIdentityKeypair()
	if err == nil {
		t.Fatalf("second provisioning succeeded with public key %q, want refusal", again)
	}
	if again != "" {
		t.Fatalf("second provisioning returned public key %q alongside its refusal", again)
	}

	privAfter, err := os.ReadFile(filepath.Join(home, ".config", "rose", identityPrivateKey))
	if err != nil {
		t.Fatal(err)
	}
	pubAfter, err := os.ReadFile(filepath.Join(home, ".config", "rose", identityPublicKey))
	if err != nil {
		t.Fatal(err)
	}
	if string(privAfter) != string(privBefore) || string(pubAfter) != string(pubBefore) {
		t.Fatal("refused provisioning modified the existing identity keypair")
	}
	got, err := GetPublicKey()
	if err != nil || got != public {
		t.Fatalf("GetPublicKey after refusal = %q, %v; want %q", got, err, public)
	}
}

func TestProvisionIdentityKeypairRefusesPartialPair(t *testing.T) {
	home := testHome(t)

	// A lone .pub half (e.g. left by an interrupted earlier attempt) is
	// still a refusal, not a silent completion.
	stray := filepath.Join(home, ".config", "rose", identityPublicKey)
	if err := os.WriteFile(stray, []byte("ssh-ed25519 AAAA stray\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ProvisionIdentityKeypair(); err == nil {
		t.Fatal("provisioning succeeded over a stray identity .pub, want refusal")
	}
	if _, err := os.Stat(filepath.Join(home, ".config", "rose", identityPrivateKey)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("refused provisioning wrote a private half: %v", err)
	}
}

func TestProvisionIdentityKeypairCreatesRoseDir(t *testing.T) {
	// A fresh home has no config directory: provisioning must create it
	// rather than depend on the serve path having run first.
	home := t.TempDir()
	t.Setenv("HOME", home)
	if err := os.Chmod(home, 0o700); err != nil {
		t.Fatal(err)
	}

	public, err := ProvisionIdentityKeypair()
	if err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(filepath.Join(home, ".config", "rose"))
	if err != nil || !info.IsDir() {
		t.Fatalf("config directory not created: %v", err)
	}
	got, err := GetPublicKey()
	if err != nil || got != public {
		t.Fatalf("GetPublicKey = %q, %v; want %q", got, err, public)
	}
}

func TestAdoptIdentityKeypairAdoptsExistingPair(t *testing.T) {
	home := testHome(t)
	_, pub := writeTestIdentityPair(t, home)

	privBefore, err := os.ReadFile(filepath.Join(home, ".config", "rose", identityPrivateKey))
	if err != nil {
		t.Fatal(err)
	}
	pubBefore, err := os.ReadFile(filepath.Join(home, ".config", "rose", identityPublicKey))
	if err != nil {
		t.Fatal(err)
	}

	public, fingerprint, err := AdoptIdentityKeypair()
	if err != nil {
		t.Fatal(err)
	}
	if public != pub {
		t.Fatalf("adopted public key = %q, want %q", public, pub)
	}
	parsed, _, _, _, err := ssh.ParseAuthorizedKey(pubBefore)
	if err != nil {
		t.Fatal(err)
	}
	if want := ssh.FingerprintSHA256(parsed); fingerprint != want {
		t.Fatalf("adopted fingerprint = %q, want %q", fingerprint, want)
	}
	if !strings.HasPrefix(fingerprint, "SHA256:") {
		t.Fatalf("adopted fingerprint = %q, want a SHA256 fingerprint", fingerprint)
	}

	privAfter, err := os.ReadFile(filepath.Join(home, ".config", "rose", identityPrivateKey))
	if err != nil {
		t.Fatal(err)
	}
	pubAfter, err := os.ReadFile(filepath.Join(home, ".config", "rose", identityPublicKey))
	if err != nil {
		t.Fatal(err)
	}
	if string(privAfter) != string(privBefore) || string(pubAfter) != string(pubBefore) {
		t.Fatal("adoption modified the existing identity keypair")
	}
}

func TestAdoptIdentityKeypairNotProvisioned(t *testing.T) {
	home := testHome(t)
	_ = home

	if _, _, err := AdoptIdentityKeypair(); !errors.Is(err, ErrIdentityNotProvisioned) {
		t.Fatalf("AdoptIdentityKeypair error = %v, want ErrIdentityNotProvisioned", err)
	}
}

func TestAdoptIdentityKeypairRejectsMissingPub(t *testing.T) {
	home := testHome(t)
	writeTestSSHKey(t, home) // private half only; no .pub

	_, _, err := AdoptIdentityKeypair()
	if err == nil {
		t.Fatal("adoption succeeded with the .pub half missing, want refusal")
	}
	if errors.Is(err, ErrIdentityNotProvisioned) {
		t.Fatalf("AdoptIdentityKeypair error = %v, want an incomplete-pair error, not ErrIdentityNotProvisioned", err)
	}
}

func TestAdoptIdentityKeypairRejectsMismatchedPub(t *testing.T) {
	home := testHome(t)
	writeTestIdentityPair(t, home)
	_, otherPub := testSSHKey(t)

	stray := filepath.Join(home, ".config", "rose", identityPublicKey)
	if err := os.WriteFile(stray, []byte(otherPub+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := AdoptIdentityKeypair(); err == nil {
		t.Fatal("adoption succeeded with a mismatched .pub, want refusal")
	}
}

func TestAdoptIdentityKeypairRejectsMalformedPrivate(t *testing.T) {
	home := testHome(t)

	path := filepath.Join(home, ".config", "rose", identityPrivateKey)
	if err := os.WriteFile(path, pem.EncodeToMemory(&pem.Block{Type: "OPENSSH PRIVATE KEY", Bytes: []byte("not a key")}), 0o600); err != nil {
		t.Fatal(err)
	}
	_, _, err := AdoptIdentityKeypair()
	if err == nil {
		t.Fatal("adoption succeeded with a malformed private key, want refusal")
	}
	if errors.Is(err, ErrIdentityNotProvisioned) {
		t.Fatalf("AdoptIdentityKeypair error = %v, want a parse error, not ErrIdentityNotProvisioned", err)
	}
}
