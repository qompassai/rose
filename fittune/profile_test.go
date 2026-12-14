package fittune

import (
	"errors"
	"strings"
	"testing"
	"time"
)

func testProfile() Profile {
	return Profile{
		Name:        "coder7b-chat",
		Model:       "qwen2.5-coder:7b",
		ModelDigest: "sha256:abc",
		Workload:    WorkloadChat,
		CreatedAt:   time.Unix(1700000000, 0).UTC(),
		Hardware: HardwareFingerprint{
			GPUs:     []GPUFingerprint{{Name: "RTX A6000", TotalMemory: 46 << 30, DriverMajor: 620, DriverMinor: 85, PCIID: "0000:04:00.0"}},
			CPUCount: 16,
			Arch:     "amd64",
			RAMTotal: 128 << 30,
		},
		Build:  BuildFingerprint{RoseVersion: "1.2.3", VCSRevision: "deadbeef", GoVersion: "go1.27"},
		Config: Config{NumCtx: 8192, NumBatch: 1024, NumGPU: 32, NumThread: 0, FlashAttention: "on", KVCacheType: "q8_0"},
		Result: MeasureResult{DecodeTokPerSec: 55.5, Trials: 9},
	}
}

func TestStoreRoundTripAndFreshLoad(t *testing.T) {
	store := Store{Dir: t.TempDir()}
	p := testProfile()
	if err := store.Save(p); err != nil {
		t.Fatalf("Save: %v", err)
	}
	got, err := store.Load(p.Name)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if got.Config != p.Config || got.Result.DecodeTokPerSec != p.Result.DecodeTokPerSec {
		t.Errorf("round trip changed the profile: %+v vs %+v", got.Config, p.Config)
	}
	fresh, err := store.LoadFresh(p.Name, p.Hardware, p.Build)
	if err != nil {
		t.Fatalf("LoadFresh on matching fingerprints: %v", err)
	}
	if fresh.Name != p.Name {
		t.Errorf("LoadFresh returned %q, want %q", fresh.Name, p.Name)
	}
	names, err := store.List()
	if err != nil || len(names) != 1 || names[0] != p.Name {
		t.Errorf("List = %v, %v; want [%s]", names, err, p.Name)
	}
}

func TestLoadFreshRefusesStale(t *testing.T) {
	store := Store{Dir: t.TempDir()}
	p := testProfile()
	if err := store.Save(p); err != nil {
		t.Fatalf("Save: %v", err)
	}

	hw := p.Hardware
	hw.GPUs[0].DriverMajor = 999
	_, err := store.LoadFresh(p.Name, hw, p.Build)
	if !errors.Is(err, ErrStaleProfile) {
		t.Fatalf("expected ErrStaleProfile, got %v", err)
	}
	if !strings.Contains(err.Error(), "driver") {
		t.Errorf("refusal should name the differing field (driver): %v", err)
	}

	b := p.Build
	b.VCSRevision = "cafef00d"
	_, err = store.LoadFresh(p.Name, p.Hardware, b)
	if !errors.Is(err, ErrStaleProfile) {
		t.Fatalf("expected ErrStaleProfile for build change, got %v", err)
	}
	if !strings.Contains(err.Error(), "revision") {
		t.Errorf("refusal should name the differing field (revision): %v", err)
	}

	hw2 := p.Hardware
	hw2.GPUs = append(hw2.GPUs, GPUFingerprint{Name: "RTX 4070"})
	if mm := p.Mismatches(hw2, p.Build); len(mm) == 0 {
		t.Error("expected a mismatch for a changed GPU count")
	}
}

func TestValidateProfileName(t *testing.T) {
	for _, bad := range []string{"", "../escape", "a/b", `a\b`, ".", "..", strings.Repeat("x", MaxProfileName+1)} {
		if err := ValidateProfileName(bad); err == nil {
			t.Errorf("ValidateProfileName(%q) = nil, want error", bad)
		}
	}
	for _, good := range []string{"coder7b-chat", "a.b-c_d", "x"} {
		if err := ValidateProfileName(good); err != nil {
			t.Errorf("ValidateProfileName(%q) = %v, want nil", good, err)
		}
	}
}

func TestStoreLoadMissing(t *testing.T) {
	store := Store{Dir: t.TempDir()}
	if _, err := store.Load("nope"); err == nil {
		t.Error("expected error loading a missing profile")
	}
	names, err := Store{Dir: t.TempDir() + "/does-not-exist"}.List()
	if err != nil || names != nil {
		t.Errorf("List on missing dir = %v, %v; want nil, nil", names, err)
	}
}
