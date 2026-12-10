package server

import (
	"bytes"
	"strings"
	"testing"

	"github.com/qompassai/rose/fs/gguf"
	gguftest "github.com/qompassai/rose/internal/testutil/gguf"
	"github.com/qompassai/rose/manifest"
	"github.com/qompassai/rose/types/model"
)

// writePLETestManifest writes a manifest with a model layer and the
// given extra layers, mirroring writeTestModelManifest.
func writePLETestManifest(t *testing.T, name, modelDigest string, extra ...manifest.Layer) {
	t.Helper()

	modelLayer, err := manifest.NewLayerFromLayer(modelDigest, "application/vnd.ollama.image.model", "")
	if err != nil {
		t.Fatal(err)
	}
	layers := append([]manifest.Layer{modelLayer}, extra...)
	configLayer, err := createConfigLayer(model.ConfigV2{
		ModelFormat:   "gguf",
		ModelFamily:   "test",
		ModelFamilies: []string{"test"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := manifest.WriteManifest(model.ParseName(name), *configLayer, layers); err != nil {
		t.Fatal(err)
	}
}

func pleLayer(t *testing.T, digest string) manifest.Layer {
	t.Helper()
	layer, err := manifest.NewLayerFromLayer(digest, manifest.MediaTypeImagePLE, "")
	if err != nil {
		t.Fatal(err)
	}
	return layer
}

func TestGetModelPLEProfile(t *testing.T) {
	t.Setenv("ROSE_MODELS", t.TempDir())

	_, mainDigest := createBinFile(t, gguftest.KV{
		"general.architecture": "test",
		"test.block_count":     uint32(2),
	}, []*gguftest.Tensor{})
	_, tableDigest := createBinFile(t, gguftest.KV{
		"general.architecture": "test",
	}, []*gguftest.Tensor{
		{
			Name:     "per_layer_token_embd.weight",
			Type:     gguf.TensorTypeF32,
			Shape:    []uint64{1, 1},
			WriterTo: bytes.NewReader(make([]byte, 4)),
		},
	})

	t.Run("pair and pins land on the model and the runner config", func(t *testing.T) {
		writePLETestManifest(t, "ple-pair", mainDigest, pleLayer(t, tableDigest))

		m, err := GetModelForRunner("ple-pair", "")
		if err != nil {
			t.Fatal(err)
		}
		if m.PLEPath == "" {
			t.Fatal("expected PLEPath to be set")
		}
		if m.PLEDigest != tableDigest {
			t.Fatalf("expected PLEDigest %s, got %s", tableDigest, m.PLEDigest)
		}
		if m.ModelLayerDigest != mainDigest {
			t.Fatalf("expected ModelLayerDigest %s, got %s", mainDigest, m.ModelLayerDigest)
		}

		config := llamaServerConfigForModel(m)
		if config.PLETablePath != m.PLEPath || config.PLETableDigest != tableDigest ||
			config.ModelLayerDigest != mainDigest {
			t.Fatalf("runner config does not carry the pair and pins: %+v", config)
		}
	})

	t.Run("a model without a table stays a plain profile", func(t *testing.T) {
		writePLETestManifest(t, "ple-plain", mainDigest)

		m, err := GetModelForRunner("ple-plain", "")
		if err != nil {
			t.Fatal(err)
		}
		if m.PLEPath != "" || m.PLEDigest != "" {
			t.Fatalf("expected no PLE fields, got path %q digest %q", m.PLEPath, m.PLEDigest)
		}
		if m.ModelLayerDigest != mainDigest {
			t.Fatalf("expected ModelLayerDigest %s, got %s", mainDigest, m.ModelLayerDigest)
		}
	})

	t.Run("two table layers are a named load error", func(t *testing.T) {
		writePLETestManifest(t, "ple-double", mainDigest,
			pleLayer(t, tableDigest), pleLayer(t, tableDigest))

		_, err := GetModelForRunner("ple-double", "")
		if err == nil || !strings.Contains(err.Error(), "multiple PLE table layers") {
			t.Fatalf("expected multiple-PLE error, got %v", err)
		}
	})
}

func TestIsPLETableGGUF(t *testing.T) {
	t.Setenv("ROSE_MODELS", t.TempDir())

	tablePath, _ := createBinFile(t, gguftest.KV{
		"general.architecture": "test",
	}, []*gguftest.Tensor{
		{
			Name:     "per_layer_token_embd.weight",
			Type:     gguf.TensorTypeF32,
			Shape:    []uint64{1, 1},
			WriterTo: bytes.NewReader(make([]byte, 4)),
		},
	})
	mainPath, _ := createBinFile(t, gguftest.KV{
		"general.architecture": "test",
		"test.block_count":     uint32(41),
	}, []*gguftest.Tensor{
		{
			Name:     "per_layer_token_embd.weight",
			Type:     gguf.TensorTypeF32,
			Shape:    []uint64{1, 1},
			WriterTo: bytes.NewReader(make([]byte, 4)),
		},
	})
	plainPath, _ := createBinFile(t, gguftest.KV{
		"general.architecture": "test",
	}, []*gguftest.Tensor{})

	for _, tc := range []struct {
		name string
		path string
		want bool
	}{
		{"table only tensor, no blocks", tablePath, true},
		{"main model with blocks and the tensor", mainPath, false},
		{"no tensor, no blocks", plainPath, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			md, err := gguf.ReadFileMetadata(tc.path, 1)
			if err != nil {
				t.Fatal(err)
			}
			if got := isPLETableGGUF(md); got != tc.want {
				t.Fatalf("isPLETableGGUF = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestPLEEngineError(t *testing.T) {
	mlx := &Model{ShortName: "ple-mlx", PLEPath: "/blobs/table"}
	mlx.Config.ModelFormat = "safetensors"
	if err := mlx.pleEngineError(); err == nil {
		t.Fatal("expected an error for a split-table model on the MLX engine")
	}

	ggufModel := &Model{ShortName: "ple-gguf", PLEPath: "/blobs/table"}
	ggufModel.Config.ModelFormat = "gguf"
	if err := ggufModel.pleEngineError(); err != nil {
		t.Fatalf("expected nil for a GGUF split-table model, got %v", err)
	}

	plain := &Model{ShortName: "plain-mlx"}
	plain.Config.ModelFormat = "safetensors"
	if err := plain.pleEngineError(); err != nil {
		t.Fatalf("expected nil for a table-less MLX model, got %v", err)
	}
}

func TestGetModelPLEModelFileName(t *testing.T) {
	t.Setenv("ROSE_MODELS", t.TempDir())

	_, mainDigest := createBinFile(t, gguftest.KV{
		"general.architecture": "test",
		"test.block_count":     uint32(2),
	}, []*gguftest.Tensor{})
	_, tableDigest := createBinFile(t, gguftest.KV{
		"general.architecture": "test",
	}, []*gguftest.Tensor{
		{
			Name:     "per_layer_token_embd.weight",
			Type:     gguf.TensorTypeF32,
			Shape:    []uint64{1, 1},
			WriterTo: bytes.NewReader(make([]byte, 4)),
		},
	})

	// The recorded filename is what llama.cpp's split derivation
	// reads at load time; it must travel from the manifest's model
	// layer to the runner config unchanged.
	const recorded = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
	modelLayer, err := manifest.NewLayerFromLayer(mainDigest, "application/vnd.ollama.image.model", recorded)
	if err != nil {
		t.Fatal(err)
	}
	configLayer, err := createConfigLayer(model.ConfigV2{
		ModelFormat:   "gguf",
		ModelFamily:   "test",
		ModelFamilies: []string{"test"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := manifest.WriteManifest(model.ParseName("ple-named"), *configLayer,
		[]manifest.Layer{modelLayer, pleLayer(t, tableDigest)}); err != nil {
		t.Fatal(err)
	}

	m, err := GetModelForRunner("ple-named", "")
	if err != nil {
		t.Fatal(err)
	}
	if m.ModelFileName != recorded {
		t.Fatalf("expected ModelFileName %q, got %q", recorded, m.ModelFileName)
	}
	if config := llamaServerConfigForModel(m); config.ModelFileName != recorded {
		t.Fatalf("expected runner config ModelFileName %q, got %q", recorded, config.ModelFileName)
	}
}
