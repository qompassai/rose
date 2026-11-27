package llm

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"

	"github.com/qompassai/rose/api"
)

// SystemOneRequest is a decision request forwarded to the inference
// server's native System One endpoint. State and Questions travel as raw
// JSON so question and option order survives untouched: the server's
// decision subsystem renders and scores them itself.
type SystemOneRequest struct {
	State     json.RawMessage
	Questions json.RawMessage
	Images    []api.ImageData
}

// SystemOneResponse carries the server's answers as raw JSON, keyed by
// question id, plus the token usage the server reported.
type SystemOneResponse struct {
	Answers      json.RawMessage
	InputTokens  int
	OutputTokens int
}

// SystemOneScorer is implemented by runners whose inference server scores
// decision requests natively (llama.cpp's decision subsystem). Runners
// without a native path keep using Score with a compiled request.
type SystemOneScorer interface {
	ScoreSystemOne(context.Context, SystemOneRequest) (SystemOneResponse, error)
}

// ScoreSystemOne forwards a decision request to llama-server's native
// POST /v1/systemone endpoint. The server renders the model's System One
// prompt, runs the joint decision pass, and returns one typed answer per
// question; this runner only transports the request and validates the
// envelope.
func (s *llamaServerRunner) ScoreSystemOne(ctx context.Context, input SystemOneRequest) (SystemOneResponse, error) {
	var result SystemOneResponse
	if len(input.Questions) == 0 {
		return result, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: "at least one question is required"}
	}
	if err := s.sem.Acquire(ctx, 1); err != nil {
		return result, err
	}
	defer s.sem.Release(1)
	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return result, err
	} else if status != ServerStatusReady {
		return result, fmt.Errorf("unexpected server status: %s", status)
	}

	images := make([]string, 0, len(input.Images))
	for i, image := range input.Images {
		if len(image) == 0 {
			return result, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: fmt.Sprintf("image %d is empty", i+1)}
		}
		contentType := http.DetectContentType(image)
		if !strings.HasPrefix(contentType, "image/") {
			return result, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: fmt.Sprintf("image %d has unsupported content type %q", i+1, contentType)}
		}
		images = append(images, "data:"+contentType+";base64,"+base64.StdEncoding.EncodeToString(image))
	}

	state := input.State
	if len(state) == 0 {
		state = json.RawMessage("{}")
	}
	payload := map[string]any{"state": state, "questions": input.Questions}
	if len(images) > 0 {
		payload["images"] = images
	}
	var decoded struct {
		Answers json.RawMessage `json:"answers"`
		Usage   struct {
			InputTokens  int `json:"input_tokens"`
			OutputTokens int `json:"output_tokens"`
		} `json:"usage"`
	}
	if err := s.scoreRequest(ctx, "/v1/systemone", payload, &decoded); err != nil {
		return result, err
	}
	if len(decoded.Answers) == 0 {
		return result, errors.New("system one response has no answers")
	}
	return SystemOneResponse{Answers: decoded.Answers, InputTokens: decoded.Usage.InputTokens, OutputTokens: decoded.Usage.OutputTokens}, nil
}
