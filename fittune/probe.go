package fittune

// The tune sweep measures with a fixed probe set: the same prompts,
// the same sampling parameters, every trial, every machine. The
// prompts are short original texts written for this purpose -- one
// prose generation, one code completion, one summarisation -- chosen
// to exercise prefill and decode without depending on any model's
// chat template (they are sent as raw completions).
const (
	// ProbeSeed fixes sampling across trials.
	ProbeSeed = 42
	// ProbeTemperature is greedy decoding: the sweep compares
	// configurations, and greedy output is the reproducible kind.
	ProbeTemperature = 0.0
	// ProbeNumPredict is the fixed generation length per probe.
	ProbeNumPredict = 128
	// ProbeWarmupPredict is the (unscored) warmup generation length.
	ProbeWarmupPredict = 32
)

// ProbePrompts is the fixed probe set, in order.
var ProbePrompts = []string{
	"Write a short paragraph describing how a lighthouse keeper maintains the lamp through a winter storm, in plain concrete language.",
	"Complete this Go function and explain it in one sentence:\n\nfunc clamp(v, lo, hi int) int {",
	"Summarise in two sentences: A town council debated a new bridge for three years. Engineers warned the old ferry could not handle growing traffic. When the bridge finally opened, the ferry company converted its boats to tour cruises, and the town's market square doubled its weekend visitors within a year.",
}
