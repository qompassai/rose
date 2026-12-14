package fittune

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func writeShard(t *testing.T, path string, tensors map[string]safetensorsTensor) {
	t.Helper()
	header, err := json.Marshal(tensors)
	if err != nil {
		t.Fatal(err)
	}
	var buf []byte
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(header)))
	buf = append(buf, lenBuf[:]...)
	buf = append(buf, header...)
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatal(err)
	}
}

func writeConfig(t *testing.T, dir, body string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func tensor(dtype string, start, end int64) safetensorsTensor {
	return safetensorsTensor{DType: dtype, Shape: []int64{1}, DataOffsets: [2]int64{start, end}}
}

func TestFactsFromSafetensorsDir(t *testing.T) {
	dir := t.TempDir()
	writeConfig(t, dir, `{
		"architectures": ["TestForCausalLM"],
		"hidden_size": 64,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"max_position_embeddings": 4096
	}`)
	writeShard(t, filepath.Join(dir, "model.safetensors"), map[string]safetensorsTensor{
		"model.embed_tokens.weight":  tensor("BF16", 0, 1000),
		"model.layers.0.self_attn.q": tensor("BF16", 1000, 3000),
		"model.layers.0.mlp.gate":    tensor("BF16", 3000, 4000),
		"model.layers.1.self_attn.q": tensor("BF16", 4000, 6000),
		"model.layers.1.mlp.gate":    tensor("BF16", 6000, 7000),
		"model.norm.weight":          tensor("BF16", 7000, 7100),
		"lm_head.weight":             tensor("BF16", 7100, 8100),
		"__metadata__":               {DType: "", DataOffsets: [2]int64{0, 0}},
	})

	facts, _, err := FactsFromSafetensorsDir(dir)
	if err != nil {
		t.Fatalf("FactsFromSafetensorsDir: %v", err)
	}
	if facts.Layers != 2 || facts.Embedding != 64 || facts.HeadDimK != 16 {
		t.Errorf("shape facts = layers %d, embedding %d, headDim %d; want 2/64/16", facts.Layers, facts.Embedding, facts.HeadDimK)
	}
	if facts.KVHeads[0] != 2 || facts.KVHeads[1] != 2 {
		t.Errorf("KVHeads = %v, want [2 2]", facts.KVHeads)
	}
	if facts.WeightsEmbed != 1000 || facts.WeightsOutput != 1100 {
		t.Errorf("embed/output = %d/%d, want 1000/1100", facts.WeightsEmbed, facts.WeightsOutput)
	}
	if facts.WeightsLayer[0] != 3000 || facts.WeightsLayer[1] != 3000 {
		t.Errorf("layer weights = %v, want [3000 3000]", facts.WeightsLayer)
	}
	if facts.WeightsTotal != 8100 {
		t.Errorf("WeightsTotal = %d, want 8100", facts.WeightsTotal)
	}
	if facts.MaxContext != 4096 {
		t.Errorf("MaxContext = %d, want 4096", facts.MaxContext)
	}
}

func TestFactsFromSafetensorsDirRejects(t *testing.T) {
	t.Run("missing config", func(t *testing.T) {
		dir := t.TempDir()
		writeShard(t, filepath.Join(dir, "model.safetensors"), map[string]safetensorsTensor{
			"model.layers.0.x": tensor("BF16", 0, 10),
		})
		if _, _, err := FactsFromSafetensorsDir(dir); err == nil {
			t.Error("expected error without config.json")
		}
	})

	t.Run("config without layers", func(t *testing.T) {
		dir := t.TempDir()
		writeConfig(t, dir, `{"hidden_size": 64, "num_attention_heads": 4}`)
		writeShard(t, filepath.Join(dir, "model.safetensors"), map[string]safetensorsTensor{
			"model.layers.0.x": tensor("BF16", 0, 10),
		})
		if _, _, err := FactsFromSafetensorsDir(dir); err == nil {
			t.Error("expected error for config without num_hidden_layers")
		}
	})

	t.Run("truncated header", func(t *testing.T) {
		dir := t.TempDir()
		writeConfig(t, dir, `{"hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4}`)
		var lenBuf [8]byte
		binary.LittleEndian.PutUint64(lenBuf[:], 1<<20)
		if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), lenBuf[:], 0o644); err != nil {
			t.Fatal(err)
		}
		if _, _, err := FactsFromSafetensorsDir(dir); err == nil {
			t.Error("expected error for a header that runs past EOF")
		}
	})

	t.Run("inverted offsets", func(t *testing.T) {
		dir := t.TempDir()
		writeConfig(t, dir, `{"hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4}`)
		writeShard(t, filepath.Join(dir, "model.safetensors"), map[string]safetensorsTensor{
			"model.embed_tokens.weight": tensor("BF16", 500, 100),
		})
		if _, _, err := FactsFromSafetensorsDir(dir); err == nil {
			t.Error("expected error for inverted data offsets")
		}
	})

	t.Run("layer out of range", func(t *testing.T) {
		dir := t.TempDir()
		writeConfig(t, dir, `{"hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4}`)
		writeShard(t, filepath.Join(dir, "model.safetensors"), map[string]safetensorsTensor{
			"model.embed_tokens.weight": tensor("BF16", 0, 100),
			"model.layers.7.x":          tensor("BF16", 100, 200),
		})
		if _, _, err := FactsFromSafetensorsDir(dir); err == nil {
			t.Error("expected error for a tensor naming layer 7 of 1")
		}
	})

	t.Run("no shards", func(t *testing.T) {
		dir := t.TempDir()
		writeConfig(t, dir, `{"hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4}`)
		if _, _, err := FactsFromSafetensorsDir(dir); err == nil {
			t.Error("expected error with no .safetensors files")
		}
	})
}
