package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/qompassai/rose/api"
	"golang.org/x/sync/semaphore"
)

func newSystemOneTestRunner(t *testing.T, handler http.HandlerFunc) *llamaServerRunner {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"status":"ok"}`)
	})
	mux.HandleFunc("/v1/systemone", handler)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return &llamaServerRunner{
		port: srv.Listener.Addr().(*net.TCPAddr).Port, client: srv.Client(),
		cmd: fakeRunningCmd(), options: api.Options{Runner: api.Runner{NumCtx: 8}},
		sem: semaphore.NewWeighted(1),
	}
}

func TestScoreSystemOne(t *testing.T) {
	runner := newSystemOneTestRunner(t, func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			State     json.RawMessage `json:"state"`
			Questions json.RawMessage `json:"questions"`
			Images    []string        `json:"images"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			return
		}
		if string(body.State) != `{"ticket":"t-1"}` {
			t.Errorf("state not forwarded verbatim: %s", body.State)
		}
		if string(body.Questions) != `{"urgency":{"type":"score","criteria":["low","high"]}}` {
			t.Errorf("questions not forwarded verbatim: %s", body.Questions)
		}
		if len(body.Images) != 0 {
			t.Errorf("images sent without input images: %v", body.Images)
		}
		fmt.Fprint(w, `{"model":"m","answers":{"urgency":{"type":"score","score":1.0,"legend":{"0":"low","1":"high"},"probabilities":{"0":0.25,"1":0.75},"confidence":0.5}},"usage":{"input_tokens":42,"output_tokens":0}}`)
	})
	resp, err := runner.ScoreSystemOne(context.Background(), SystemOneRequest{
		State:     json.RawMessage(`{"ticket":"t-1"}`),
		Questions: json.RawMessage(`{"urgency":{"type":"score","criteria":["low","high"]}}`),
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.InputTokens != 42 || resp.OutputTokens != 0 {
		t.Errorf("usage = %d/%d, want 42/0", resp.InputTokens, resp.OutputTokens)
	}
	if !strings.Contains(string(resp.Answers), `"urgency"`) {
		t.Errorf("answers not carried through: %s", resp.Answers)
	}
}

func TestScoreSystemOneImageAndError(t *testing.T) {
	png := api.ImageData{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'}
	runner := newSystemOneTestRunner(t, func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Images []string `json:"images"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			return
		}
		if len(body.Images) != 1 || !strings.HasPrefix(body.Images[0], "data:image/png;base64,") {
			t.Errorf("image not encoded as a data URL: %v", body.Images)
		}
		w.WriteHeader(http.StatusBadRequest)
		fmt.Fprint(w, `{"error":{"message":"questions are invalid"}}`)
	})
	_, err := runner.ScoreSystemOne(context.Background(), SystemOneRequest{
		Questions: json.RawMessage(`{"q":{"type":"noul"}}`),
		Images:    []api.ImageData{png},
	})
	var statusErr api.StatusError
	if !errors.As(err, &statusErr) || statusErr.StatusCode != http.StatusBadRequest {
		t.Fatalf("err = %v, want a 400 StatusError", err)
	}
	if _, err := runner.ScoreSystemOne(context.Background(), SystemOneRequest{}); err == nil {
		t.Fatal("empty questions must fail before any request")
	}
	if _, err := runner.ScoreSystemOne(context.Background(), SystemOneRequest{
		Questions: json.RawMessage(`{"q":{"type":"noul"}}`),
		Images:    []api.ImageData{{1, 2, 3}},
	}); err == nil {
		t.Fatal("a non-image payload must be rejected")
	}
}
