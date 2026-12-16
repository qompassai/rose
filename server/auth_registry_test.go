package server

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/pem"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"golang.org/x/crypto/ssh"

	"github.com/qompassai/rose/auth"
)

// registryTestHome installs a scratch HOME with a config directory and
// returns the home path. Key files are added by the helpers below.
func registryTestHome(t *testing.T) string {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CONFIG_HOME", "")
	if err := os.MkdirAll(filepath.Join(home, ".config", "rose"), 0o755); err != nil {
		t.Fatal(err)
	}
	return home
}

func writeRegistryTestKey(t *testing.T, home, name string) string {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	block, err := ssh.MarshalPrivateKey(priv, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(home, ".config", "rose", name), pem.EncodeToMemory(block), 0o600); err != nil {
		t.Fatal(err)
	}
	sshPub, err := ssh.NewPublicKey(pub)
	if err != nil {
		t.Fatal(err)
	}
	return strings.TrimSpace(string(ssh.MarshalAuthorizedKey(sshPub)))
}

// tokenRealm is a stand-in registry realm: it returns a token only when
// the Authorization signature verifies under wantPub, reconstructing the
// signed payload from the request exactly as the real realm would.
type tokenRealm struct {
	wantPub   string
	rejectPub string
	contacted bool
	verifyErr string
}

func (realm *tokenRealm) handler(w http.ResponseWriter, r *http.Request) {
	realm.contacted = true
	sha256sum := sha256.Sum256(nil)
	data := []byte(fmt.Sprintf("%s,%s,%s", http.MethodGet,
		"http://"+r.Host+r.URL.RequestURI(),
		base64.StdEncoding.EncodeToString([]byte(hex.EncodeToString(sha256sum[:])))))
	signature := r.Header.Get("Authorization")
	valid, err := auth.VerifySignatureWithKey(data, signature, realm.wantPub)
	if err != nil || !valid {
		realm.verifyErr = fmt.Sprintf("signature rejected under expected key: valid=%v err=%v", valid, err)
		http.Error(w, realm.verifyErr, http.StatusForbidden)
		return
	}
	if realm.rejectPub != "" {
		if valid, err := auth.VerifySignatureWithKey(data, signature, realm.rejectPub); err == nil && valid {
			realm.verifyErr = "signature also verifies under the wrong key"
			http.Error(w, realm.verifyErr, http.StatusForbidden)
			return
		}
	}
	w.Header().Set("Content-Type", "application/json")
	fmt.Fprint(w, `{"token":"seat-token"}`)
}

func runTokenExchange(t *testing.T, realm *tokenRealm) (string, error) {
	t.Helper()
	ts := httptest.NewServer(http.HandlerFunc(realm.handler))
	t.Cleanup(ts.Close)
	challenge := registryChallenge{Realm: ts.URL + "/token", Service: "registry", Scope: "repo:x:pull"}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	return getAuthorizationToken(ctx, challenge, strings.TrimPrefix(ts.URL, "http://"))
}

func TestRegistryExchangeDefaultsToRegistryKey(t *testing.T) {
	for _, value := range []string{"", "registry"} {
		t.Run(fmt.Sprintf("ROSE_REGISTRY_KEY=%q", value), func(t *testing.T) {
			home := registryTestHome(t)
			identityPub := writeRegistryTestKey(t, home, "id_ed25519")
			registryPub := writeRegistryTestKey(t, home, "registry_ed25519")
			t.Setenv("ROSE_REGISTRY_KEY", value)

			realm := &tokenRealm{wantPub: registryPub, rejectPub: identityPub}
			token, err := runTokenExchange(t, realm)
			if err != nil {
				t.Fatalf("exchange failed: %v (realm: %s)", err, realm.verifyErr)
			}
			if token != "seat-token" {
				t.Fatalf("token = %q, want %q", token, "seat-token")
			}
		})
	}
}

func TestRegistryExchangeUsesIdentityKeyWhenSelected(t *testing.T) {
	home := registryTestHome(t)
	identityPub := writeRegistryTestKey(t, home, "id_ed25519")
	registryPub := writeRegistryTestKey(t, home, "registry_ed25519")
	t.Setenv("ROSE_REGISTRY_KEY", "identity")

	realm := &tokenRealm{wantPub: identityPub, rejectPub: registryPub}
	token, err := runTokenExchange(t, realm)
	if err != nil {
		t.Fatalf("exchange failed: %v (realm: %s)", err, realm.verifyErr)
	}
	if token != "seat-token" {
		t.Fatalf("token = %q, want %q", token, "seat-token")
	}
}

func TestRegistryExchangeRegistryKeyMissingFailsClosed(t *testing.T) {
	home := registryTestHome(t)
	writeRegistryTestKey(t, home, "id_ed25519") // identity only
	t.Setenv("ROSE_REGISTRY_KEY", "")

	realm := &tokenRealm{wantPub: "ssh-ed25519 AAAA"}
	_, err := runTokenExchange(t, realm)
	if err == nil {
		t.Fatal("exchange succeeded without a provisioned registry key, want fail-closed error")
	}
	if !strings.Contains(err.Error(), "registry key not provisioned") {
		t.Fatalf("error = %v, want the named not-provisioned error", err)
	}
	if realm.contacted {
		t.Fatal("realm was contacted even though signing failed closed")
	}
}

func TestRegistryExchangeRejectsInvalidSwitchValue(t *testing.T) {
	home := registryTestHome(t)
	writeRegistryTestKey(t, home, "id_ed25519")
	t.Setenv("ROSE_REGISTRY_KEY", "bogus")

	realm := &tokenRealm{wantPub: "ssh-ed25519 AAAA"}
	_, err := runTokenExchange(t, realm)
	if err == nil || !strings.Contains(err.Error(), "ROSE_REGISTRY_KEY") {
		t.Fatalf("error = %v, want an invalid ROSE_REGISTRY_KEY error", err)
	}
	if realm.contacted {
		t.Fatal("realm was contacted with an invalid switch value")
	}
}
