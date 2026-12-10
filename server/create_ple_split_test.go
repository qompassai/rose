package server

import (
	"bytes"
	"errors"
	"testing"

	"github.com/qompassai/rose/api"
	"github.com/qompassai/rose/fs/gguf"
	"github.com/qompassai/rose/internal/testutil/gguf"
	"github.com/qompassai/rose/manifest"
	"github.com/qompassai/rose/types/model"
)

// pleSplitShard0 builds the first shard of a two-shard split GGUF
// whose second shard holds exactly one tensor: the PLE table's.
func pleSplitShard0(t *testing.T) string {
	t.Helper()

	return createSplitGGUFShardWithKV(t, gguftest.KV{
		"general.architecture": "llama",
		"general.file_type":    uint32(gguf.FileTypeF32),
		"llama.block_count":    uint32(4),
		"split.no":             uint32(0),
		"split.count":          uint32(2),
		"split.tensors.count":  int32(2),
	}, "blk.0.attn_q.weight")
}

func pleTableGGUF(t *testing.T, extraTensors ...*gguftest.Tensor) string {
	t.Helper()

	tensors := []*gguftest.Tensor{
		{
			Name:     "per_layer_token_embd.weight",
			Type:     gguf.TensorTypeF32,
			Shape:    []uint64{1, 1},
			WriterTo: bytes.NewReader(make([]byte, 4)),
		},
	}
	tensors = append(tensors, extraTensors...)
	_, digest := createBinFile(t, gguftest.KV{
		"general.architecture": "llama",
		"general.file_type":    uint32(gguf.FileTypeF32),
	}, tensors)
	return digest
}

func TestPLESplitSubstitutionFromPLEFiles(t *testing.T) {
	t.Setenv("ROSE_MODELS", t.TempDir())

	shard0 := pleSplitShard0(t)
	table := pleTableGGUF(t)

	pleLayers, err := convertPLEModelFromFiles(t.Context(), map[string]string{
		"table.gguf": table,
	}, func(api.ProgressResponse) {})
	if err != nil {
		t.Fatal(err)
	}
	if len(pleLayers) != 1 {
		t.Fatalf("ple layers = %d, want 1", len(pleLayers))
	}

	baseLayers, err := convertModelFromFilesWithPLE(t.Context(), map[string]string{
		"model-00001-of-00002.gguf": shard0,
	}, pleLayers[0], func(api.ProgressResponse) {})
	if err != nil {
		t.Fatal(err)
	}
	if len(baseLayers) != 1 {
		t.Fatalf("base layers = %d, want 1 (primary shard only)", len(baseLayers))
	}
	if got := len(baseLayers[0].splitLayers); got != 0 {
		t.Fatalf("split parts = %d, want 0 (substituted, not split)", got)
	}
	if baseLayers[0].Digest != shard0 {
		t.Fatalf("primary digest = %q, want shard 0 %q", baseLayers[0].Digest, shard0)
	}

	baseLayers = append(baseLayers, pleLayers...)
	name := model.ParseName("test-ple-split-substitution:latest")
	config := new(model.ConfigV2)
	req := api.CreateRequest{Model: name.String()}
	if err := createModel(t.Context(), req, name, baseLayers, config, func(api.ProgressResponse) {}); err != nil {
		t.Fatal(err)
	}
	if config.PLE == nil {
		t.Fatal("created config has no PLE profile")
	}

	mf, err := manifest.ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}
	var modelLayers, pleManifestLayers int
	for _, layer := range mf.Layers {
		switch layer.MediaType {
		case "application/vnd.ollama.image.model":
			modelLayers++
		case manifest.MediaTypeImagePLE:
			pleManifestLayers++
		}
	}
	if modelLayers != 1 || pleManifestLayers != 1 {
		t.Fatalf("manifest layers: model = %d, ple = %d, want 1 and 1", modelLayers, pleManifestLayers)
	}

	created, err := GetModel(name.String())
	if err != nil {
		t.Fatal(err)
	}
	shard0Path, err := manifest.BlobsPath(shard0)
	if err != nil {
		t.Fatal(err)
	}
	tablePath, err := manifest.BlobsPath(table)
	if err != nil {
		t.Fatal(err)
	}
	if created.ModelPath != shard0Path {
		t.Fatalf("model path = %q, want shard 0 blob %q", created.ModelPath, shard0Path)
	}
	if len(created.ModelShardPaths) != 0 {
		t.Fatalf("model shard paths = %q, want none", created.ModelShardPaths)
	}
	if created.PLEPath != tablePath || created.PLEDigest != table {
		t.Fatalf("ple path/digest = %q/%q, want %q/%q", created.PLEPath, created.PLEDigest, tablePath, table)
	}
	if created.ModelLayerDigest != shard0 {
		t.Fatalf("model layer digest = %q, want %q", created.ModelLayerDigest, shard0)
	}
}

func TestPLESplitSubstitutionAccountingFails(t *testing.T) {
	t.Setenv("ROSE_MODELS", t.TempDir())

	shard0 := pleSplitShard0(t)
	// The table carries a second tensor the split does not account
	// for: 1 shard tensor + 2 table tensors != 2 declared.
	table := pleTableGGUF(t, &gguftest.Tensor{
		Name:     "extra.weight",
		Type:     gguf.TensorTypeF32,
		Shape:    []uint64{1, 1},
		WriterTo: bytes.NewReader(make([]byte, 4)),
	})

	tableLayers, err := ggufLayersWithMediaType(table, "table.gguf", manifest.MediaTypeImagePLE, func(api.ProgressResponse) {})
	if err != nil {
		t.Fatal(err)
	}
	_, err = convertModelFromFilesWithPLE(t.Context(), map[string]string{
		"model-00001-of-00002.gguf": shard0,
	}, tableLayers[0], func(api.ProgressResponse) {})
	if !errors.Is(err, errInvalidSplitGGUF) {
		t.Fatalf("err = %v, want errInvalidSplitGGUF", err)
	}
}

func TestPLESplitNoTableStillRefused(t *testing.T) {
	t.Setenv("ROSE_MODELS", t.TempDir())

	shard0 := pleSplitShard0(t)
	_, err := convertModelFromFiles(t.Context(), map[string]string{
		"model-00001-of-00002.gguf": shard0,
	}, func(api.ProgressResponse) {})
	if !errors.Is(err, errInvalidSplitGGUF) {
		t.Fatalf("err = %v, want errInvalidSplitGGUF", err)
	}
}

func TestPLESplitAutoDetectedTable(t *testing.T) {
	t.Setenv("ROSE_MODELS", t.TempDir())

	shard0 := pleSplitShard0(t)
	table := pleTableGGUF(t)

	baseLayers, err := convertModelFromFiles(t.Context(), map[string]string{
		"model-00001-of-00002.gguf": shard0,
		"table.gguf":                table,
	}, func(api.ProgressResponse) {})
	if err != nil {
		t.Fatal(err)
	}
	if len(baseLayers) != 2 {
		t.Fatalf("base layers = %d, want 2 (primary + table)", len(baseLayers))
	}
	if baseLayers[0].Digest != shard0 || len(baseLayers[0].splitLayers) != 0 {
		t.Fatalf("primary = %q with %d split parts, want shard 0 with none", baseLayers[0].Digest, len(baseLayers[0].splitLayers))
	}
	if baseLayers[1].MediaType != manifest.MediaTypeImagePLE || baseLayers[1].Digest != table {
		t.Fatalf("second layer = %q %q, want the PLE table", baseLayers[1].MediaType, baseLayers[1].Digest)
	}
}

func TestPLESplitCompleteGroupUnaffected(t *testing.T) {
	t.Setenv("ROSE_MODELS", t.TempDir())

	shard0 := pleSplitShard0(t)
	shard1 := createSplitGGUFShardWithKV(t, gguftest.KV{
		"general.architecture": "llama",
		"general.file_type":    uint32(gguf.FileTypeF32),
		"llama.block_count":    uint32(4),
		"split.no":             uint32(1),
		"split.count":          uint32(2),
		"split.tensors.count":  int32(2),
	}, "per_layer_token_embd.weight")
	table := pleTableGGUF(t)

	pleLayers, err := convertPLEModelFromFiles(t.Context(), map[string]string{
		"table.gguf": table,
	}, func(api.ProgressResponse) {})
	if err != nil {
		t.Fatal(err)
	}

	baseLayers, err := convertModelFromFilesWithPLE(t.Context(), map[string]string{
		"model-00001-of-00002.gguf": shard0,
		"model-00002-of-00002.gguf": shard1,
	}, pleLayers[0], func(api.ProgressResponse) {})
	if err != nil {
		t.Fatal(err)
	}
	if len(baseLayers) != 1 || len(baseLayers[0].splitLayers) != 2 {
		t.Fatalf("complete group changed: layers = %d, split parts = %d, want 1 and 2",
			len(baseLayers), len(baseLayers[0].splitLayers))
	}
}

func TestConvertPLERefusesNonTable(t *testing.T) {
	t.Setenv("ROSE_MODELS", t.TempDir())

	_, digest := createBinFile(t, gguftest.KV{
		"general.architecture": "llama",
		"general.file_type":    uint32(gguf.FileTypeF32),
		"llama.block_count":    uint32(4),
	}, []*gguftest.Tensor{
		{
			Name:     "blk.0.attn_q.weight",
			Type:     gguf.TensorTypeF32,
			Shape:    []uint64{1, 1},
			WriterTo: bytes.NewReader(make([]byte, 4)),
		},
	})

	_, err := convertPLEModelFromFiles(t.Context(), map[string]string{
		"model.gguf": digest,
	}, func(api.ProgressResponse) {})
	if err == nil {
		t.Fatal("convertPLEModelFromFiles accepted a non-table GGUF")
	}
}
