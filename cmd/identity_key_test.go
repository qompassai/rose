package cmd

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/spf13/cobra"

	"github.com/qompassai/rose/auth"
)

func identityKeyTestCmd(t *testing.T, adopt bool) *cobra.Command {
	t.Helper()
	c := &cobra.Command{Use: "identity-key", RunE: IdentityKeyHandler}
	c.Flags().Bool("adopt", false, "")
	if adopt {
		if err := c.Flags().Set("adopt", "true"); err != nil {
			t.Fatal(err)
		}
	}
	c.SetContext(t.Context())
	return c
}

func TestIdentityKeyHandlerProvisions(t *testing.T) {
	tmpDir := t.TempDir()
	t.Setenv("HOME", tmpDir)
	t.Setenv("USERPROFILE", tmpDir)

	if err := IdentityKeyHandler(identityKeyTestCmd(t, false), nil); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(tmpDir, ".config", "rose", "id_ed25519")); err != nil {
		t.Fatalf("identity private key not provisioned: %v", err)
	}
	if _, err := os.Stat(filepath.Join(tmpDir, ".config", "rose", "id_ed25519.pub")); err != nil {
		t.Fatalf("identity public key not provisioned: %v", err)
	}

	// A second provisioning refuses to overwrite.
	if err := IdentityKeyHandler(identityKeyTestCmd(t, false), nil); err == nil {
		t.Fatal("second IdentityKeyHandler run succeeded, want refusal to overwrite")
	}
}

func TestIdentityKeyHandlerAdopt(t *testing.T) {
	tmpDir := t.TempDir()
	t.Setenv("HOME", tmpDir)
	t.Setenv("USERPROFILE", tmpDir)

	// Adoption with nothing provisioned fails closed by name.
	err := IdentityKeyHandler(identityKeyTestCmd(t, true), nil)
	if err == nil || !strings.Contains(err.Error(), "identity key not provisioned") {
		t.Fatalf("adopt with no keypair: error = %v, want ErrIdentityNotProvisioned", err)
	}

	public, err := auth.ProvisionIdentityKeypair()
	if err != nil {
		t.Fatal(err)
	}
	privBefore, err := os.ReadFile(filepath.Join(tmpDir, ".config", "rose", "id_ed25519"))
	if err != nil {
		t.Fatal(err)
	}

	if err := IdentityKeyHandler(identityKeyTestCmd(t, true), nil); err != nil {
		t.Fatal(err)
	}
	privAfter, err := os.ReadFile(filepath.Join(tmpDir, ".config", "rose", "id_ed25519"))
	if err != nil {
		t.Fatal(err)
	}
	if string(privAfter) != string(privBefore) {
		t.Fatal("adoption modified the private key")
	}
	got, err := auth.GetPublicKey()
	if err != nil || got != public {
		t.Fatalf("GetPublicKey = %q, %v; want %q", got, err, public)
	}
}
