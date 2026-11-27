package decision

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/qompassai/rose/internal/orderedmap"
	"github.com/qompassai/rose/llm"
)

// nativeEncodings are the decision types llama.cpp's decision subsystem
// scores itself (COMMON_DECISION_TYPE_NAMES upstream). A runner with a
// native System One endpoint scores these without a compiled request.
var nativeEncodings = map[string]bool{
	"clef":         true,
	"kev":          true,
	"lev":          true,
	"openjev":      true,
	"nimble":       true,
	"laya":         true,
	"pplx-decider": true,
	"lfm2-d1":      true,
	"lfm2-d1-omni": true,
}

// nativeImageEncodings are the native decision types whose models can
// consume images (upstream can_use_images).
var nativeImageEncodings = map[string]bool{
	"openjev":      true,
	"clef":         true,
	"pplx-decider": true,
	"lfm2-d1":      true,
	"lfm2-d1-omni": true,
}

// NativeEncoding reports whether encoding is scored by the inference
// server's native decision subsystem rather than by a compiled request.
func NativeEncoding(encoding string) bool {
	return nativeEncodings[encoding]
}

// ValidateNative checks a request for a natively scored encoding that has
// no compiled form (every native type except clef, whose compiled encoder
// remains its validator). It mirrors Compile's request-level checks plus
// the native subsystem's own limits, so an invalid request is rejected
// before a runner is loaded; the server validates the rest.
func ValidateNative(req Request, encoding string) error {
	if strings.TrimSpace(req.Model) == "" {
		return fmt.Errorf("model is required")
	}
	if req.Questions == nil || req.Questions.Len() < 1 || req.Questions.Len() > 64 {
		return fmt.Errorf("questions must contain 1–64 fields")
	}
	if len(req.Videos) > 0 {
		return fmt.Errorf("video inputs are not supported")
	}
	if len(req.Images) != 0 && !nativeImageEncodings[encoding] {
		return fmt.Errorf("image inputs are not supported by this decision model")
	}
	for i, image := range req.Images {
		if len(image) == 0 {
			return fmt.Errorf("image %d must not be empty", i)
		}
	}
	if len(req.State) == 0 && len(req.Images) == 0 {
		return fmt.Errorf("state must not be empty")
	}
	for name, question := range req.Questions.All() {
		if _, err := compileField(name, question); err != nil {
			return fmt.Errorf("question %q: %w", name, err)
		}
		if question.Type == "score" {
			var levels []json.RawMessage
			if err := json.Unmarshal(question.Criteria, &levels); err == nil && len(levels) > 10 {
				return fmt.Errorf("question %q: score criteria must contain 2–10 levels", name)
			}
		}
	}
	return nil
}

// AnswerSystemOne translates answers produced by the server's native
// decision subsystem into a Response. Answers are returned in request
// question order; the server's probabilities, confidences, and scores are
// carried through unchanged. The native subsystem applies the model's
// fitted per-type temperatures and its own confidence formulas, so those
// values can differ from the compiled path's for the same model weights.
func AnswerSystemOne(req Request, result llm.SystemOneResponse) (Response, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(result.Answers, &raw); err != nil {
		return Response{}, fmt.Errorf("decode native decision answers: %w", err)
	}
	answers := orderedmap.New[string, any]()
	for id, question := range req.Questions.All() {
		message, ok := raw[id]
		if !ok {
			return Response{}, fmt.Errorf("native decision server did not answer question %q", id)
		}
		var head struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(message, &head); err != nil {
			return Response{}, fmt.Errorf("decode answer for question %q: %w", id, err)
		}
		if head.Type != question.Type {
			return Response{}, fmt.Errorf("native decision server answered question %q as %q, want %q", id, head.Type, question.Type)
		}
		switch question.Type {
		case "noul":
			var answer NoulAnswer
			if err := json.Unmarshal(message, &answer); err != nil {
				return Response{}, fmt.Errorf("decode answer for question %q: %w", id, err)
			}
			answers.Set(id, answer)
		case "choice":
			var answer ChoiceAnswer
			if err := json.Unmarshal(message, &answer); err != nil {
				return Response{}, fmt.Errorf("decode answer for question %q: %w", id, err)
			}
			answers.Set(id, answer)
		case "score":
			var answer ScoreAnswer
			if err := json.Unmarshal(message, &answer); err != nil {
				return Response{}, fmt.Errorf("decode answer for question %q: %w", id, err)
			}
			answers.Set(id, answer)
		default:
			return Response{}, fmt.Errorf("unsupported question type %q", question.Type)
		}
	}
	return Response{
		Model:   req.Model,
		Answers: answers,
		Usage:   Usage{InputTokens: result.InputTokens, OutputTokens: result.OutputTokens},
	}, nil
}
