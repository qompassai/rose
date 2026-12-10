package manifest

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
	"time"
)

type Layer struct {
	MediaType string `json:"mediaType"`
	Digest    string `json:"digest"`
	Size      int64  `json:"size"`
	From      string `json:"from,omitempty"`
	Name      string `json:"name,omitempty"` // tensor name, e.g., "text_encoder/model.embed_tokens.weight"
	Status    string `json:"-"`
}

const (
	MediaTypeImageTensor = "application/vnd.ollama.image.tensor"
	MediaTypeImageJSON   = "application/vnd.ollama.image.json"
	MediaTypeImageDraft  = "application/vnd.ollama.image.draft"

	MediaTypeImageModel     = "application/vnd.ollama.image.model"
	MediaTypeImageProjector = "application/vnd.ollama.image.projector"
	// MediaTypeImagePLE carries a per-layer embedding (PLE) table GGUF:
	// the second artefact of a split-table model. The llama.cpp engine
	// loads it via --ple with the embedding tensor pinned to host RAM,
	// while the main model artefact follows the normal GPU placement
	// path. The layer digest is the table's content pin.
	MediaTypeImagePLE      = "application/vnd.ollama.image.ple"
	MediaTypeImageAdapter  = "application/vnd.ollama.image.adapter"
	MediaTypeImageEmbed    = "application/vnd.ollama.image.embed"
	MediaTypeImageTemplate = "application/vnd.ollama.image.template"
	// MediaTypeImageChatTemplate carries a jinja chat template supplied
	// at create time, rendered by the native (llama-server) chat path
	// in place of any GGUF-embedded tokenizer.chat_template.
	MediaTypeImageChatTemplate = "application/vnd.ollama.image.chat_template"
	MediaTypeImageSystem       = "application/vnd.ollama.image.system"
	MediaTypeImageLicense      = "application/vnd.ollama.image.license"
	MediaTypeImageParams       = "application/vnd.ollama.image.params"
	MediaTypeImageMessages     = "application/vnd.ollama.image.messages"

	MediaTypeImageConfig = "application/vnd.docker.container.image.v1+json"
)

func NewLayer(r io.Reader, mediatype string) (Layer, error) {
	blobs, err := BlobsPath("")
	if err != nil {
		return Layer{}, err
	}

	temp, err := os.CreateTemp(blobs, "sha256-")
	if err != nil {
		return Layer{}, err
	}
	defer temp.Close()
	defer os.Remove(temp.Name())

	sha256sum := sha256.New()
	n, err := io.Copy(io.MultiWriter(temp, sha256sum), r)
	if err != nil {
		return Layer{}, err
	}

	if err := temp.Close(); err != nil {
		return Layer{}, err
	}

	digest := fmt.Sprintf("sha256:%x", sha256sum.Sum(nil))
	blob, err := BlobsPath(digest)
	if err != nil {
		return Layer{}, err
	}

	status := "using existing layer"
	if _, err := os.Stat(blob); err != nil {
		status = "creating new layer"
		if err := os.Rename(temp.Name(), blob); err != nil {
			return Layer{}, err
		}
		if err := os.Chmod(blob, 0o644); err != nil {
			return Layer{}, err
		}
	}
	if err := touchLayer(blob); err != nil {
		return Layer{}, err
	}

	return Layer{
		MediaType: mediatype,
		Digest:    digest,
		Size:      n,
		Status:    fmt.Sprintf("%s %s", status, digest),
	}, nil
}

func NewLayerFromFile(path, mediatype string) (Layer, error) {
	f, err := os.Open(path)
	if err != nil {
		return Layer{}, err
	}

	sha256sum := sha256.New()
	n, err := io.Copy(sha256sum, f)
	if err != nil {
		f.Close()
		return Layer{}, err
	}
	if err := f.Close(); err != nil {
		return Layer{}, err
	}

	digest := fmt.Sprintf("sha256:%x", sha256sum.Sum(nil))
	blob, err := BlobsPath(digest)
	if err != nil {
		return Layer{}, err
	}

	status := "using existing layer"
	if _, err := os.Stat(blob); err != nil {
		status = "creating new layer"
		if err := os.Rename(path, blob); err != nil {
			return Layer{}, err
		}
		if err := os.Chmod(blob, 0o644); err != nil {
			return Layer{}, err
		}
	}
	if err := touchLayer(blob); err != nil {
		return Layer{}, err
	}

	return Layer{
		MediaType: mediatype,
		Digest:    digest,
		Size:      n,
		Status:    fmt.Sprintf("%s %s", status, digest),
	}, nil
}

func NewLayerFromLayer(digest, mediatype, from string) (Layer, error) {
	if digest == "" {
		return Layer{}, errors.New("creating new layer from layer with empty digest")
	}

	blob, err := BlobsPath(digest)
	if err != nil {
		return Layer{}, err
	}

	fi, err := os.Stat(blob)
	if err != nil {
		return Layer{}, err
	}
	if err := touchLayer(blob); err != nil {
		return Layer{}, err
	}

	return Layer{
		MediaType: mediatype,
		Digest:    digest,
		Size:      fi.Size(),
		From:      from,
		Status:    fmt.Sprintf("using existing layer %s", digest),
	}, nil
}

func touchLayer(path string) error {
	now := time.Now()
	return os.Chtimes(path, now, now)
}

func (l *Layer) Open() (io.ReadSeekCloser, error) {
	if l.Digest == "" {
		return nil, errors.New("opening layer with empty digest")
	}

	blob, err := BlobsPath(l.Digest)
	if err != nil {
		return nil, err
	}

	return os.Open(blob)
}

func (l *Layer) Remove() error {
	if l.Digest == "" {
		return nil
	}

	_, err := RemoveUnreferencedBlobs(l.Digest)
	return err
}
