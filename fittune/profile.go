package fittune

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"sort"
	"strings"
	"time"

	"github.com/qompassai/rose/internal/xdg"
	"github.com/qompassai/rose/ml"
	"github.com/qompassai/rose/version"
)

// Config is one serving configuration: exactly the knobs the tune
// sweep varies, in rose's own option terms plus the two runner
// environment knobs (flash attention, KV cache type).
type Config struct {
	NumCtx         int    `json:"num_ctx"`
	NumBatch       int    `json:"num_batch"`
	NumGPU         int    `json:"num_gpu"` // layers on GPU; -1 = dynamic (baseline only)
	NumThread      int    `json:"num_thread"`
	FlashAttention string `json:"flash_attention"` // "auto", "on", "off"
	KVCacheType    string `json:"kv_cache_type"`   // a KVMode spelling
}

// GPUFingerprint identifies one GPU for staleness purposes.
type GPUFingerprint struct {
	Name        string `json:"name"`
	TotalMemory uint64 `json:"total_memory"`
	DriverMajor int    `json:"driver_major"`
	DriverMinor int    `json:"driver_minor"`
	PCIID       string `json:"pci_id,omitempty"`
}

// HardwareFingerprint identifies the machine a profile was tuned on.
type HardwareFingerprint struct {
	GPUs     []GPUFingerprint `json:"gpus"`
	CPUCount int              `json:"cpu_count"`
	Arch     string           `json:"arch"`
	RAMTotal uint64           `json:"ram_total"`
}

// BuildFingerprint identifies the rose build a profile was tuned
// under. Payload swaps of the llama-server binary without a rose
// rebuild are not captured here; the docs say so plainly.
type BuildFingerprint struct {
	RoseVersion string `json:"rose_version"`
	VCSRevision string `json:"vcs_revision,omitempty"`
	GoVersion   string `json:"go_version"`
}

// CurrentHardware fingerprints the machine from discovered devices.
func CurrentHardware(gpus []ml.DeviceInfo, sys ml.SystemInfo) HardwareFingerprint {
	hw := HardwareFingerprint{
		CPUCount: runtime.NumCPU(),
		Arch:     runtime.GOARCH,
		RAMTotal: sys.TotalMemory,
	}
	for _, g := range gpus {
		hw.GPUs = append(hw.GPUs, GPUFingerprint{
			Name:        g.Name,
			TotalMemory: g.TotalMemory,
			DriverMajor: g.DriverMajor,
			DriverMinor: g.DriverMinor,
			PCIID:       g.PCIID,
		})
	}
	sort.Slice(hw.GPUs, func(i, j int) bool { return hw.GPUs[i].PCIID < hw.GPUs[j].PCIID })
	return hw
}

// CurrentBuild fingerprints the running rose binary.
func CurrentBuild() BuildFingerprint {
	b := BuildFingerprint{RoseVersion: version.Version, GoVersion: runtime.Version()}
	if info, ok := debug.ReadBuildInfo(); ok {
		for _, s := range info.Settings {
			if s.Key == "vcs.revision" {
				b.VCSRevision = s.Value
			}
		}
	}
	return b
}

// MeasureResult is what the sweep actually measured for the winning
// configuration. These are measurements, not estimates.
type MeasureResult struct {
	DecodeTokPerSec  float64 `json:"decode_tok_per_sec"`
	PrefillTokPerSec float64 `json:"prefill_tok_per_sec"`
	MeasuredVRAM     uint64  `json:"measured_vram_bytes"`
	MeasuredTotal    uint64  `json:"measured_total_bytes"`
	Trials           int     `json:"trials"`
}

// Profile is a named, fingerprint-bound tuning.
type Profile struct {
	Name        string              `json:"name"`
	Model       string              `json:"model"`
	ModelDigest string              `json:"model_digest,omitempty"`
	Workload    Workload            `json:"workload"`
	CreatedAt   time.Time           `json:"created_at"`
	Hardware    HardwareFingerprint `json:"hardware"`
	Build       BuildFingerprint    `json:"build"`
	Config      Config              `json:"config"`
	Result      MeasureResult       `json:"result"`
	// Baseline is the hand-set/default configuration's measured
	// result at tune time, kept so the profile's value stays
	// auditable after the fact.
	Baseline       MeasureResult `json:"baseline"`
	BaselineConfig Config        `json:"baseline_config"`
}

// ValidateProfileName checks a profile name is safe as a filename.
func ValidateProfileName(name string) error {
	if name == "" {
		return errors.New("profile name is empty")
	}
	if len(name) > MaxProfileName {
		return fmt.Errorf("profile name %q exceeds %d characters", name, MaxProfileName)
	}
	if strings.ContainsAny(name, "/\\") || name == "." || name == ".." {
		return fmt.Errorf("profile name %q must not contain path separators", name)
	}
	return nil
}

// Mismatches compares the profile's fingerprints against the current
// machine and build. An empty result means the profile is fresh.
// Every differing field is named: a stale verdict that does not say
// what changed is not actionable.
func (p Profile) Mismatches(hw HardwareFingerprint, b BuildFingerprint) []string {
	var out []string
	if len(p.Hardware.GPUs) != len(hw.GPUs) {
		out = append(out, fmt.Sprintf("gpu count: tuned on %d, this machine has %d", len(p.Hardware.GPUs), len(hw.GPUs)))
	} else {
		for i := range p.Hardware.GPUs {
			a, c := p.Hardware.GPUs[i], hw.GPUs[i]
			if a.Name != c.Name {
				out = append(out, fmt.Sprintf("gpu %d: tuned on %q, this machine has %q", i, a.Name, c.Name))
			}
			if a.TotalMemory != c.TotalMemory {
				out = append(out, fmt.Sprintf("gpu %d vram: tuned with %d bytes, this machine has %d", i, a.TotalMemory, c.TotalMemory))
			}
			if a.DriverMajor != c.DriverMajor || a.DriverMinor != c.DriverMinor {
				out = append(out, fmt.Sprintf("gpu %d driver: tuned on %d.%d, this machine runs %d.%d", i, a.DriverMajor, a.DriverMinor, c.DriverMajor, c.DriverMinor))
			}
		}
	}
	if p.Hardware.CPUCount != hw.CPUCount {
		out = append(out, fmt.Sprintf("cpu count: tuned with %d, this machine has %d", p.Hardware.CPUCount, hw.CPUCount))
	}
	if p.Hardware.RAMTotal != hw.RAMTotal {
		out = append(out, fmt.Sprintf("system ram: tuned with %d bytes, this machine has %d", p.Hardware.RAMTotal, hw.RAMTotal))
	}
	if p.Build.RoseVersion != b.RoseVersion {
		out = append(out, fmt.Sprintf("rose version: tuned on %s, this build is %s", p.Build.RoseVersion, b.RoseVersion))
	}
	if p.Build.VCSRevision != b.VCSRevision {
		out = append(out, fmt.Sprintf("rose build revision: tuned on %s, this build is %s", p.Build.VCSRevision, b.VCSRevision))
	}
	return out
}

// ErrStaleProfile is returned (wrapped) when a profile's fingerprints
// do not match the current machine or build.
var ErrStaleProfile = errors.New("tuning profile is stale")

// Store persists profiles as JSON files in one directory.
type Store struct {
	Dir string
}

// DefaultStoreDir is tunings/ in Rose's XDG data home.
// ROSE_TUNING_DIR overrides it (tests use the override).
func DefaultStoreDir() (string, error) {
	if d := os.Getenv("ROSE_TUNING_DIR"); d != "" {
		return d, nil
	}
	dataHome, err := xdg.DataHome()
	if err != nil {
		return "", fmt.Errorf("locate data home: %w", err)
	}
	return filepath.Join(dataHome, "tunings"), nil
}

func (s Store) path(name string) (string, error) {
	if err := ValidateProfileName(name); err != nil {
		return "", err
	}
	return filepath.Join(s.Dir, name+".json"), nil
}

// Save writes a profile atomically: a partial write never leaves a
// loadable profile behind.
func (s Store) Save(p Profile) error {
	path, err := s.path(p.Name)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return fmt.Errorf("create tuning directory: %w", err)
	}
	data, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return fmt.Errorf("encode profile %q: %w", p.Name, err)
	}
	tmp, err := os.CreateTemp(s.Dir, ".tmp-*.json")
	if err != nil {
		return fmt.Errorf("create temp profile: %w", err)
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		os.Remove(tmpName)
		return fmt.Errorf("write profile %q: %w", p.Name, err)
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmpName)
		return fmt.Errorf("close profile %q: %w", p.Name, err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		os.Remove(tmpName)
		return fmt.Errorf("install profile %q: %w", p.Name, err)
	}
	return nil
}

// Load reads a profile without judging its freshness.
func (s Store) Load(name string) (Profile, error) {
	path, err := s.path(name)
	if err != nil {
		return Profile{}, err
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return Profile{}, fmt.Errorf("read profile %q: %w", name, err)
	}
	var p Profile
	if err := json.Unmarshal(data, &p); err != nil {
		return Profile{}, fmt.Errorf("parse profile %q: %w", name, err)
	}
	return p, nil
}

// LoadFresh reads a profile and refuses it when its fingerprints do
// not match the supplied current fingerprints. The refusal wraps
// ErrStaleProfile and lists every differing field.
func (s Store) LoadFresh(name string, hw HardwareFingerprint, b BuildFingerprint) (Profile, error) {
	p, err := s.Load(name)
	if err != nil {
		return Profile{}, err
	}
	if mm := p.Mismatches(hw, b); len(mm) > 0 {
		return Profile{}, fmt.Errorf("%w: profile %q does not match this machine/build:\n  - %s\nrevalidate with: rose tune revalidate %s",
			ErrStaleProfile, name, strings.Join(mm, "\n  - "), name)
	}
	return p, nil
}

// List returns the stored profile names, sorted.
func (s Store) List() ([]string, error) {
	entries, err := os.ReadDir(s.Dir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, fmt.Errorf("list tuning profiles: %w", err)
	}
	var names []string
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") || strings.HasPrefix(e.Name(), ".tmp-") {
			continue
		}
		names = append(names, strings.TrimSuffix(e.Name(), ".json"))
	}
	sort.Strings(names)
	return names, nil
}
