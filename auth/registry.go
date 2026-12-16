package auth

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"strings"

	"golang.org/x/crypto/ssh"

	"github.com/qompassai/rose/internal/xdg"
)

const (
	// registryPrivateKey is the private half of the dedicated registry
	// keypair, stored beside the identity key in the XDG config home. The registry key
	// signs only the registry token exchange (see SignRegistry). It is
	// provisioned explicitly by ProvisionRegistryKeypair and is never
	// generated implicitly: an unprovisioned registry key is a named,
	// fail-closed state, not a fallback to the identity key.
	registryPrivateKey = "registry_ed25519"
	registryPublicKey  = registryPrivateKey + ".pub"
)

// ErrRegistryKeyNotProvisioned reports a registry operation attempted
// while the dedicated registry key is selected but not yet provisioned.
var ErrRegistryKeyNotProvisioned = errors.New("registry key not provisioned: run `rose registry-key` to create registry_ed25519 in the XDG config home")

func registryKeyError(err error) error {
	if errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("%w: %w", ErrRegistryKeyNotProvisioned, err)
	}
	return err
}

// GetRegistryPublicKey returns the authorized-key encoding of the
// dedicated registry key (registry_ed25519 in the XDG config home). It returns
// ErrRegistryKeyNotProvisioned when the key has not been provisioned.
func GetRegistryPublicKey() (string, error) {
	public, err := publicKeyFor(registryPrivateKey)
	if err != nil {
		return "", registryKeyError(err)
	}
	return public, nil
}

// SignRegistry signs data with the dedicated registry key in the same
// classical wire format as Sign. It exists for the registry token
// exchange only; identity and account-adjacent signing keep using Sign.
func SignRegistry(ctx context.Context, data []byte) (string, error) {
	signature, err := signSSHNamed(ctx, data, registryPrivateKey)
	if err != nil {
		return "", registryKeyError(err)
	}
	return signature, nil
}

// ProvisionRegistryKeypair creates the dedicated registry keypair in
// the XDG config home (registry_ed25519 at 0600, registry_ed25519.pub at 0644) and
// returns its public key in authorized-key form. Provisioning is an
// explicit act: nothing in the serve path calls this function. It never
// overwrites — if either half already exists it fails and leaves both
// files untouched.
func ProvisionRegistryKeypair() (string, error) {
	configHome, err := xdg.ConfigHome()
	if err != nil {
		return "", err
	}
	// The serve path creates the config home when it provisions the
	// identity key; a standalone provisioning run must not depend on
	// that having happened first.
	if err := os.MkdirAll(configHome, 0o755); err != nil {
		return "", fmt.Errorf("create Rose key directory: %w", err)
	}

	root, err := openRoseRoot()
	if err != nil {
		return "", err
	}
	defer root.Close()

	for _, name := range []string{registryPrivateKey, registryPublicKey} {
		if _, err := root.Lstat(name); err == nil {
			return "", fmt.Errorf("registry key already provisioned: %s exists in the XDG config home; refusing to overwrite", name)
		} else if !errors.Is(err, fs.ErrNotExist) {
			return "", fmt.Errorf("check existing registry key %s: %w", name, err)
		}
	}

	cryptoPublicKey, cryptoPrivateKey, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		return "", fmt.Errorf("generate registry key: %w", err)
	}
	defer clear(cryptoPrivateKey)

	privateKeyBytes, err := ssh.MarshalPrivateKey(cryptoPrivateKey, "")
	if err != nil {
		return "", fmt.Errorf("marshal registry private key: %w", err)
	}
	if err := publishKeyFile(root, registryPrivateKey, pem.EncodeToMemory(privateKeyBytes), 0o600); err != nil {
		return "", err
	}

	sshPublicKey, err := ssh.NewPublicKey(cryptoPublicKey)
	if err != nil {
		return "", fmt.Errorf("wrap registry public key: %w", err)
	}
	publicKeyBytes := ssh.MarshalAuthorizedKey(sshPublicKey)
	if err := publishKeyFile(root, registryPublicKey, publicKeyBytes, 0o644); err != nil {
		return "", fmt.Errorf("publish registry public key (the private half is already written; a retry will refuse to overwrite — remove %s from the XDG config home by hand to restart provisioning): %w", registryPrivateKey, err)
	}
	return strings.TrimSpace(string(publicKeyBytes)), nil
}

// publishKeyFile writes encoded to name inside root with the given
// permissions, publishing by hard link from a temporary file so an
// existing file is never replaced. It mirrors writePrivateFile's
// discipline for arbitrary key files.
func publishKeyFile(root *os.Root, name string, encoded []byte, perm os.FileMode) (err error) {
	temp := "." + name + "." + rand.Text()
	file, err := root.OpenFile(temp, os.O_WRONLY|os.O_CREATE|os.O_EXCL, perm)
	if err != nil {
		return fmt.Errorf("create key temporary file: %w", err)
	}
	defer func() {
		err = errors.Join(err, root.Remove(temp))
	}()
	writeErr := file.Chmod(perm)
	if writeErr == nil {
		var n int
		n, writeErr = file.Write(encoded)
		if writeErr == nil && n != len(encoded) {
			writeErr = io.ErrShortWrite
		}
	}
	if writeErr == nil {
		writeErr = file.Sync()
	}
	closeErr := file.Close()
	if err := errors.Join(writeErr, closeErr); err != nil {
		return fmt.Errorf("write key temporary file: %w", err)
	}
	if err := root.Link(temp, name); err != nil {
		return fmt.Errorf("publish key file without replacement: %w", err)
	}
	dir, err := root.Open(".")
	if err != nil {
		return fmt.Errorf("open key directory for sync: %w", err)
	}
	syncErr := dir.Sync()
	closeErr = dir.Close()
	return errors.Join(syncErr, closeErr)
}
