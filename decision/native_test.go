package decision

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/qompassai/rose/api"
	"github.com/qompassai/rose/llm"
)

func TestNativeEncoding(t *testing.T) {
	for _, encoding := range []string{"clef", "kev", "lev", "openjev", "nimble", "laya", "pplx-decider", "lfm2-d1", "lfm2-d1-omni"} {
		if !NativeEncoding(encoding) {
			t.Errorf("NativeEncoding(%q) = false, want true", encoding)
		}
	}
	for _, encoding := range []string{"", "tev1", "strands", "unknown"} {
		if NativeEncoding(encoding) {
			t.Errorf("NativeEncoding(%q) = true, want false", encoding)
		}
	}
}

func nativeTestRequest(t *testing.T) Request {
	t.Helper()
	var req Request
	err := json.Unmarshal([]byte(`{
		"model": "decision-test",
		"state": {"ticket": "t-1"},
		"questions": {
			"urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["low", "mid", "high"]},
			"spam": {"type": "noul", "instructions": "Is it spam?", "criteria": {"false": "not spam", "true": "spam"}},
			"route": {"type": "choice", "instructions": "Where to?", "criteria": {"sales": "sales team", "support": "support team"}}
		}
	}`), &req)
	if err != nil {
		t.Fatal(err)
	}
	return req
}

func TestAnswerSystemOne(t *testing.T) {
	req := nativeTestRequest(t)
	// Answers arrive in a different order than the questions; the response
	// must restore request order.
	result := llm.SystemOneResponse{
		Answers: json.RawMessage(`{
			"route": {"type": "choice", "choice": "support", "probabilities": {"sales": 0.25, "support": 0.75}, "confidence": 0.5},
			"urgency": {"type": "score", "score": 1.5, "legend": {"0": "low", "1": "mid", "2": "high"}, "probabilities": {"0": 0.2, "1": 0.3, "2": 0.5}, "confidence": 0.4},
			"spam": {"type": "noul", "noul": 0.125}
		}`),
		InputTokens: 42,
	}
	resp, err := AnswerSystemOne(req, result)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Model != "decision-test" || resp.Usage.InputTokens != 42 || resp.Usage.OutputTokens != 0 {
		t.Errorf("response envelope = %+v", resp)
	}
	var order []string
	for id := range resp.Answers.All() {
		order = append(order, id)
	}
	if strings.Join(order, ",") != "urgency,spam,route" {
		t.Errorf("answer order = %v, want request order", order)
	}
	score, ok := resp.Answers.Get("urgency")
	if !ok {
		t.Fatal("missing urgency answer")
	}
	if answer, ok := score.(ScoreAnswer); !ok || answer.Score != 1.5 {
		t.Errorf("urgency answer = %#v, want ScoreAnswer with score 1.5", score)
	}
	noul, _ := resp.Answers.Get("spam")
	if answer, ok := noul.(NoulAnswer); !ok || answer.Noul != 0.125 {
		t.Errorf("spam answer = %#v, want NoulAnswer with noul 0.125", noul)
	}
	choice, _ := resp.Answers.Get("route")
	if answer, ok := choice.(ChoiceAnswer); !ok || answer.Choice != "support" {
		t.Errorf("route answer = %#v, want ChoiceAnswer with choice support", choice)
	}
}

func TestAnswerSystemOneErrors(t *testing.T) {
	req := nativeTestRequest(t)
	if _, err := AnswerSystemOne(req, llm.SystemOneResponse{Answers: json.RawMessage(`{"urgency": {"type": "score", "score": 1}}`)}); err == nil {
		t.Fatal("a missing answer must fail")
	}
	mismatch := llm.SystemOneResponse{Answers: json.RawMessage(`{
		"urgency": {"type": "noul", "noul": 0.5},
		"spam": {"type": "noul", "noul": 0.5},
		"route": {"type": "choice", "choice": "sales", "probabilities": {"sales": 1}}
	}`)}
	if _, err := AnswerSystemOne(req, mismatch); err == nil {
		t.Fatal("an answer of the wrong type must fail")
	}
	if _, err := AnswerSystemOne(req, llm.SystemOneResponse{Answers: json.RawMessage(`{`)}); err == nil {
		t.Fatal("malformed answers must fail")
	}
}

func TestValidateNative(t *testing.T) {
	valid := nativeTestRequest(t)
	if err := ValidateNative(valid, "kev"); err != nil {
		t.Fatalf("valid request rejected: %v", err)
	}
	if err := ValidateNative(valid, "kev"); err != nil {
		t.Fatal(err)
	}
	empty := nativeTestRequest(t)
	empty.Questions = nil
	if err := ValidateNative(empty, "kev"); err == nil {
		t.Fatal("missing questions must fail")
	}
	withVideo := nativeTestRequest(t)
	withVideo.Videos = []json.RawMessage{json.RawMessage(`"clip.mp4"`)}
	if err := ValidateNative(withVideo, "kev"); err == nil {
		t.Fatal("videos must fail")
	}
	withImage := nativeTestRequest(t)
	withImage.Images = []api.ImageData{{1}}
	if err := ValidateNative(withImage, "kev"); err == nil {
		t.Fatal("images must fail for a decision type without image support")
	}
	if err := ValidateNative(withImage, "openjev"); err != nil {
		t.Fatalf("images must pass for openjev: %v", err)
	}
	var wide Request
	err := json.Unmarshal([]byte(`{"model":"m","state":"x","questions":{"s":{"type":"score","instructions":"q","criteria":["a","b","c","d","e","f","g","h","i","j","k"]}}}`), &wide)
	if err != nil {
		t.Fatal(err)
	}
	if err := ValidateNative(wide, "kev"); err == nil {
		t.Fatal("a score with more than 10 levels must fail")
	}
}
