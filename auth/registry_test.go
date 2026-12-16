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

func writeTestRegistryKey(t *testing.T, home string) (ed25519.PrivateKey, string) {
	t.Helper()
	priv, pub := testSSHKey(t)
	block, err := ssh.MarshalPrivateKey(priv, "")
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(home, ".config", "rose", registryPrivateKey)
	if err := os.WriteFile(path, pem.EncodeToMemory(block), 0o600); err != nil {
		t.Fatal(err)
	}
	return priv, pub
}

func TestSignRegistryNotProvisionedFailsClosed(t *testing.T) {
	home := testHome(t)
	writeTestSSHKey(t, home) // identity key only; no registry key

	if _, err := SignRegistry(context.Background(), []byte("GET,/v2/token")); !errors.Is(err, ErrRegistryKeyNotProvisioned) {
		t.Fatalf("SignRegistry error = %v, want ErrRegistryKeyNotProvisioned", err)
	}
	if _, err := GetRegistryPublicKey(); !errors.Is(err, ErrRegistryKeyNotProvisioned) {
		t.Fatalf("GetRegistryPublicKey error = %v, want ErrRegistryKeyNotProvisioned", err)
	}

	// The identity path is unaffected by the missing registry key.
	_ = mustSign(t, []byte("GET,/v2/token"))
}

func TestSignRegistryUsesRegistryKeyNotIdentity(t *testing.T) {
	home := testHome(t)
	_, identityPub := writeTestSSHKey(t, home)
	_, registryPub := writeTestRegistryKey(t, home)
	if identityPub == registryPub {
		t.Fatal("test keys must differ")
	}

	data := []byte("GET,/v2/token?nonce=challenge")
	signature, err := SignRegistry(context.Background(), data)
	if err != nil {
		t.Fatal(err)
	}
	if valid, err := VerifySignatureWithKey(data, signature, registryPub); err != nil || !valid {
		t.Fatalf("registry signature rejected under registry key: valid=%v err=%v", valid, err)
	}
	if valid, err := VerifySignatureWithKey(data, signature, identityPub); err != nil || valid {
		t.Fatalf("registry signature accepted under identity key: valid=%v err=%v", valid, err)
	}

	identitySignature := mustSign(t, data)
	if valid, err := VerifySignatureWithKey(data, identitySignature, identityPub); err != nil || !valid {
		t.Fatalf("identity signature rejected under identity key: valid=%v err=%v", valid, err)
	}
	if valid, err := VerifySignatureWithKey(data, identitySignature, registryPub); err != nil || valid {
		t.Fatalf("identity signature accepted under registry key: valid=%v err=%v", valid, err)
	}

	got, err := GetRegistryPublicKey()
	if err != nil || got != registryPub {
		t.Fatalf("GetRegistryPublicKey = %q, %v; want %q", got, err, registryPub)
	}
}

func TestProvisionRegistryKeypairCreatesPair(t *testing.T) {
	home := testHome(t)

	public, err := ProvisionRegistryKeypair()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(public, "ssh-ed25519 ") {
		t.Fatalf("provisioned public key = %q, want an ssh-ed25519 authorized key", public)
	}

	privInfo, err := os.Stat(filepath.Join(home, ".config", "rose", registryPrivateKey))
	if err != nil {
		t.Fatal(err)
	}
	if perm := privInfo.Mode().Perm(); perm != 0o600 {
		t.Fatalf("registry private key permissions = %04o, want 0600", perm)
	}
	pubBytes, err := os.ReadFile(filepath.Join(home, ".config", "rose", registryPublicKey))
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(string(pubBytes)) != public {
		t.Fatalf("registry .pub file = %q, want %q", pubBytes, public)
	}
	pubInfo, err := os.Stat(filepath.Join(home, ".config", "rose", registryPublicKey))
	if err != nil {
		t.Fatal(err)
	}
	if perm := pubInfo.Mode().Perm(); perm != 0o644 {
		t.Fatalf("registry public key permissions = %04o, want 0644", perm)
	}

	got, err := GetRegistryPublicKey()
	if err != nil || got != public {
		t.Fatalf("GetRegistryPublicKey = %q, %v; want %q", got, err, public)
	}

	data := []byte("GET,/v2/token?nonce=challenge")
	signature, err := SignRegistry(context.Background(), data)
	if err != nil {
		t.Fatal(err)
	}
	if valid, err := VerifySignatureWithKey(data, signature, public); err != nil || !valid {
		t.Fatalf("provisioned registry key cannot sign: valid=%v err=%v", valid, err)
	}
}

func TestProvisionRegistryKeypairRefusesOverwrite(t *testing.T) {
	home := testHome(t)

	public, err := ProvisionRegistryKeypair()
	if err != nil {
		t.Fatal(err)
	}
	privBefore, err := os.ReadFile(filepath.Join(home, ".config", "rose", registryPrivateKey))
	if err != nil {
		t.Fatal(err)
	}
	pubBefore, err := os.ReadFile(filepath.Join(home, ".config", "rose", registryPublicKey))
	if err != nil {
		t.Fatal(err)
	}

	again, err := ProvisionRegistryKeypair()
	if err == nil {
		t.Fatalf("second provisioning succeeded with public key %q, want refusal", again)
	}
	if again != "" {
		t.Fatalf("second provisioning returned public key %q alongside its refusal", again)
	}

	privAfter, err := os.ReadFile(filepath.Join(home, ".config", "rose", registryPrivateKey))
	if err != nil {
		t.Fatal(err)
	}
	pubAfter, err := os.ReadFile(filepath.Join(home, ".config", "rose", registryPublicKey))
	if err != nil {
		t.Fatal(err)
	}
	if string(privAfter) != string(privBefore) || string(pubAfter) != string(pubBefore) {
		t.Fatal("refused provisioning modified the existing registry keypair")
	}
	got, err := GetRegistryPublicKey()
	if err != nil || got != public {
		t.Fatalf("GetRegistryPublicKey after refusal = %q, %v; want %q", got, err, public)
	}
}

func TestProvisionRegistryKeypairRefusesPartialPair(t *testing.T) {
	home := testHome(t)

	// A lone .pub half (e.g. left by an interrupted earlier attempt) is
	// still a refusal, not a silent completion.
	stray := filepath.Join(home, ".config", "rose", registryPublicKey)
	if err := os.WriteFile(stray, []byte("ssh-ed25519 AAAA stray\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ProvisionRegistryKeypair(); err == nil {
		t.Fatal("provisioning succeeded over a stray registry .pub, want refusal")
	}
	if _, err := os.Stat(filepath.Join(home, ".config", "rose", registryPrivateKey)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("refused provisioning wrote a private half: %v", err)
	}
}

func TestProvisionRegistryKeypairCreatesRoseDir(t *testing.T) {
	// A fresh home has no config directory: provisioning must create it
	// rather than depend on the serve path having run first.
	home := t.TempDir()
	t.Setenv("HOME", home)
	if err := os.Chmod(home, 0o700); err != nil {
		t.Fatal(err)
	}

	public, err := ProvisionRegistryKeypair()
	if err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(filepath.Join(home, ".config", "rose"))
	if err != nil || !info.IsDir() {
		t.Fatalf("config directory not created: %v", err)
	}
	got, err := GetRegistryPublicKey()
	if err != nil || got != public {
		t.Fatalf("GetRegistryPublicKey = %q, %v; want %q", got, err, public)
	}
}
