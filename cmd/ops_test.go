package cmd

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/qompassai/rose/server"
)

// captureOpsStdout swaps os.Stdout for a pipe while fn runs. The ops key
// handlers print with fmt.Println, so this is where their output goes.
func captureOpsStdout(t *testing.T, fn func() error) (string, error) {
	t.Helper()

	r, w, err := os.Pipe()
	if err != nil {
		t.Fatalf("pipe: %v", err)
	}
	orig := os.Stdout
	os.Stdout = w
	fnErr := fn()
	os.Stdout = orig
	w.Close()

	var buf bytes.Buffer
	if _, err := io.Copy(&buf, r); err != nil {
		t.Fatalf("read captured stdout: %v", err)
	}
	return buf.String(), fnErr
}

func TestOpsKeyCommandsRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ops_keys.json")
	t.Setenv("ROSE_OPS_KEYS_FILE", path)

	issue := newOpsCmd()
	issue.SetArgs([]string{"key", "issue", "--label", "ci"})
	out, err := captureOpsStdout(t, issue.Execute)
	if err != nil {
		t.Fatalf("ops key issue: %v", err)
	}

	// The plaintext appears exactly here, in the issue output.
	keyLine := ""
	for _, line := range strings.Split(out, "\n") {
		if strings.Contains(line, "key:") {
			keyLine = line
		}
	}
	if !strings.Contains(keyLine, "rose_") {
		t.Fatalf("issue output missing the one-time key: %q", out)
	}
	plaintext := strings.Fields(keyLine)[len(strings.Fields(keyLine))-1]

	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read store: %v", err)
	}
	if strings.Contains(string(data), plaintext) {
		t.Fatal("store file contains the plaintext key")
	}

	infos, err := server.ListOpsKeys()
	if err != nil {
		t.Fatalf("list: %v", err)
	}
	if len(infos) != 1 || infos[0].Label != "ci" || infos[0].RevokedAt != nil {
		t.Fatalf("listed keys: %+v", infos)
	}

	revoke := newOpsCmd()
	revoke.SetArgs([]string{"key", "revoke", infos[0].ID})
	if _, err := captureOpsStdout(t, revoke.Execute); err != nil {
		t.Fatalf("ops key revoke: %v", err)
	}

	infos, err = server.ListOpsKeys()
	if err != nil {
		t.Fatalf("list after revoke: %v", err)
	}
	if len(infos) != 1 || infos[0].RevokedAt == nil {
		t.Fatalf("key not revoked: %+v", infos)
	}
}

func TestOpsRecipesWithoutKeys(t *testing.T) {
	t.Setenv("ROSE_OPS_KEYS_FILE", filepath.Join(t.TempDir(), "ops_keys.json"))

	recipes, err := server.BuildOpsRecipes()
	if err != nil {
		t.Fatalf("recipes: %v", err)
	}
	if len(recipes) != 1 || !strings.Contains(recipes[0].Note, "No API key has been issued") {
		t.Fatalf("no-key recipes: %+v", recipes)
	}
	if !strings.Contains(recipes[0].Curl, "/v1/models") {
		t.Fatalf("recipe curl: %q", recipes[0].Curl)
	}
}
