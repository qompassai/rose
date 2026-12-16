package auth

import (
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
	// identityPrivateKey is the private half of the identity keypair in
	// the XDG config home. The identity key backs Sign and GetPublicKey. It is
	// provisioned explicitly by ProvisionIdentityKeypair (or ratified by
	// AdoptIdentityKeypair) and is never generated implicitly: an
	// unprovisioned identity key is a named, fail-closed state, not a
	// key the serve path mints on startup.
	identityPrivateKey = defaultPrivateKey
	identityPublicKey  = identityPrivateKey + ".pub"

	// maxIdentityPublicKeyBytes bounds the .pub half read during adoption;
	// an authorized-key line for Ed25519 is well under this.
	maxIdentityPublicKeyBytes = 1 << 10
)

// ErrIdentityNotProvisioned reports an identity operation attempted
// while no identity key has been provisioned.
var ErrIdentityNotProvisioned = errors.New("identity key not provisioned: run `rose identity-key` to create id_ed25519 in the XDG config home")

func identityKeyError(err error) error {
	if errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("%w: %w", ErrIdentityNotProvisioned, err)
	}
	return err
}

// ProvisionIdentityKeypair creates the identity keypair in the XDG config home
// (id_ed25519 at 0600, id_ed25519.pub at 0644) and returns its public
// key in authorized-key form. Provisioning is an explicit act: nothing
// in the serve path calls this function. It never overwrites — if
// either half already exists it fails and leaves both files untouched.
func ProvisionIdentityKeypair() (string, error) {
	configHome, err := xdg.ConfigHome()
	if err != nil {
		return "", err
	}
	// The serve path no longer creates the config home; a standalone
	// provisioning run must not depend on it having happened first.
	if err := os.MkdirAll(configHome, 0o755); err != nil {
		return "", fmt.Errorf("create Rose key directory: %w", err)
	}

	root, err := openRoseRoot()
	if err != nil {
		return "", err
	}
	defer root.Close()

	for _, name := range []string{identityPrivateKey, identityPublicKey} {
		if _, err := root.Lstat(name); err == nil {
			return "", fmt.Errorf("identity key already provisioned: %s exists in the XDG config home; refusing to overwrite", name)
		} else if !errors.Is(err, fs.ErrNotExist) {
			return "", fmt.Errorf("check existing identity key %s: %w", name, err)
		}
	}

	cryptoPublicKey, cryptoPrivateKey, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		return "", fmt.Errorf("generate identity key: %w", err)
	}
	defer clear(cryptoPrivateKey)

	privateKeyBytes, err := ssh.MarshalPrivateKey(cryptoPrivateKey, "")
	if err != nil {
		return "", fmt.Errorf("marshal identity private key: %w", err)
	}
	if err := publishKeyFile(root, identityPrivateKey, pem.EncodeToMemory(privateKeyBytes), 0o600); err != nil {
		return "", err
	}

	sshPublicKey, err := ssh.NewPublicKey(cryptoPublicKey)
	if err != nil {
		return "", fmt.Errorf("wrap identity public key: %w", err)
	}
	publicKeyBytes := ssh.MarshalAuthorizedKey(sshPublicKey)
	if err := publishKeyFile(root, identityPublicKey, publicKeyBytes, 0o644); err != nil {
		return "", fmt.Errorf("publish identity public key (the private half is already written; a retry will refuse to overwrite — remove %s from the XDG config home by hand to restart provisioning): %w", identityPrivateKey, err)
	}
	return strings.TrimSpace(string(publicKeyBytes)), nil
}

// AdoptIdentityKeypair ratifies an existing identity keypair as the
// provisioned identity: it validates the pair in place and returns its
// public key and SHA-256 fingerprint. It changes nothing on disk. The
// private half must load, and the .pub half must exist and match the
// private half; a missing key reports ErrIdentityNotProvisioned, an
// incomplete or mismatched pair a plain error.
func AdoptIdentityKeypair() (public string, fingerprint string, err error) {
	signer, err := loadSSHSigner()
	if err != nil {
		return "", "", err
	}
	derived := strings.TrimSpace(string(ssh.MarshalAuthorizedKey(signer.PublicKey())))

	root, err := openRoseRoot()
	if err != nil {
		return "", "", err
	}
	defer root.Close()

	stored, err := readIdentityPublicKey(root)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return "", "", fmt.Errorf("identity keypair incomplete: %s is missing from the XDG config home; refusing to adopt", identityPublicKey)
		}
		return "", "", err
	}
	if stored != derived {
		return "", "", errors.New("identity public key file does not match the private key; refusing to adopt")
	}
	return derived, ssh.FingerprintSHA256(signer.PublicKey()), nil
}

// readIdentityPublicKey reads the .pub half inside root with a size
// bound and a regular-file check, returning its trimmed contents. The
// private-file reader is not reused: it requires 0600 permissions,
// which the public half (0644) does not carry.
func readIdentityPublicKey(root *os.Root) (string, error) {
	info, err := root.Lstat(identityPublicKey)
	if err != nil {
		return "", err
	}
	if !info.Mode().IsRegular() {
		return "", errors.New("identity public key is not a regular file or is a symlink")
	}
	if info.Size() < 1 || info.Size() > maxIdentityPublicKeyBytes {
		return "", fmt.Errorf("identity public key size must be between 1 and %d bytes", maxIdentityPublicKeyBytes)
	}
	file, err := root.Open(identityPublicKey)
	if err != nil {
		return "", err
	}
	defer file.Close()
	encoded, err := io.ReadAll(io.LimitReader(file, maxIdentityPublicKeyBytes+1))
	if err != nil {
		return "", err
	}
	if len(encoded) > maxIdentityPublicKeyBytes {
		return "", errors.New("identity public key exceeds size limit")
	}
	return strings.TrimSpace(string(encoded)), nil
}
