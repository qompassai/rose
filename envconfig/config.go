package envconfig

import (
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/qompassai/rose/internal/transport"
	"github.com/qompassai/rose/internal/xdg"
)

// Host returns the scheme and host. Host can be configured via the ROSE_HOST environment variable.
// Default is scheme "http" and host "127.0.0.1:11434"
func Host() *url.URL {
	defaultPort := "11434"

	s := strings.TrimSpace(Var("ROSE_HOST"))
	scheme, hostport, ok := strings.Cut(s, "://")
	switch {
	case !ok:
		scheme, hostport = "http", s
		if s == "ollama.com" {
			scheme, hostport = "https", "ollama.com:443"
		}
	case scheme == "http":
		defaultPort = "80"
	case scheme == "https":
		defaultPort = "443"
	}

	hostport, path, _ := strings.Cut(hostport, "/")
	host, port, err := net.SplitHostPort(hostport)
	if err != nil {
		host, port = "127.0.0.1", defaultPort
		if ip := net.ParseIP(strings.Trim(hostport, "[]")); ip != nil {
			host = ip.String()
		} else if hostport != "" {
			host = hostport
		}
	}

	if n, err := strconv.ParseInt(port, 10, 32); err != nil || n > 65535 || n < 0 {
		slog.Warn("invalid ROSE_HOST port, using default", "default", defaultPort)
		port = defaultPort
	}

	return &url.URL{
		Scheme: scheme,
		Host:   net.JoinHostPort(host, port),
		Path:   path,
	}
}

// HostURL is the strict, error-returning endpoint parser used for network I/O.
// Host remains a compatibility formatter for display, not a security validation
// function (decision D8: strict for I/O, lenient for presentation).
func HostURL() (*url.URL, error) {
	return transport.ParseEndpoint(Var("ROSE_HOST"))
}

// TLSFiles returns credential paths; it never reads or logs credential contents.
func TLSFiles() transport.Files {
	return transport.Files{
		CertFile: Var("ROSE_TLS_CERT"), KeyFile: Var("ROSE_TLS_KEY"),
		ClientCAFile: Var("ROSE_TLS_CLIENT_CA"), CAFile: Var("ROSE_TLS_CA"),
	}
}

// ConnectableHost returns Host() with unspecified bind addresses (0.0.0.0, ::)
// replaced by the corresponding loopback address (127.0.0.1, ::1).
// Unspecified addresses are valid for binding a server socket but not for
// connecting as a client, which fails on Windows.
func ConnectableHost() *url.URL {
	u := Host()
	host, port, err := net.SplitHostPort(u.Host)
	if err != nil {
		return u
	}

	if ip := net.ParseIP(host); ip != nil && ip.IsUnspecified() {
		if ip.To4() != nil {
			host = "127.0.0.1"
		} else {
			host = "::1"
		}
		u.Host = net.JoinHostPort(host, port)
	}

	return u
}

// AllowedOrigins returns a list of allowed origins. AllowedOrigins can be configured via the ROSE_ORIGINS environment variable.
func AllowedOrigins() (origins []string) {
	if s := Var("ROSE_ORIGINS"); s != "" {
		origins = strings.Split(s, ",")
	}

	for _, origin := range []string{"localhost", "127.0.0.1", "0.0.0.0"} {
		origins = append(origins,
			fmt.Sprintf("http://%s", origin),
			fmt.Sprintf("https://%s", origin),
			fmt.Sprintf("http://%s", net.JoinHostPort(origin, "*")),
			fmt.Sprintf("https://%s", net.JoinHostPort(origin, "*")),
		)
	}

	origins = append(origins,
		"app://*",
		"file://*",
		"tauri://*",
		"vscode-webview://*",
		"vscode-file://*",
	)

	return origins
}

// Models returns the path to the models directory. Models directory can be configured via the ROSE_MODELS environment variable.
// Default is $XDG_DATA_HOME/rose/models, or $HOME/.local/share/rose/models
// when XDG_DATA_HOME is unset or empty.
func Models() string {
	if s := Var("ROSE_MODELS"); s != "" {
		return s
	}

	dataHome, err := xdg.DataHome()
	if err != nil {
		panic(err)
	}

	return filepath.Join(dataHome, "models")
}

// KeepAlive returns the duration that models stay loaded in memory. KeepAlive can be configured via the ROSE_KEEP_ALIVE environment variable.
// Negative values are treated as infinite. Zero is treated as no keep alive.
// Default is 5 minutes.
func KeepAlive() (keepAlive time.Duration) {
	keepAlive = 5 * time.Minute
	if s := Var("ROSE_KEEP_ALIVE"); s != "" {
		if d, err := time.ParseDuration(s); err == nil {
			keepAlive = d
		} else if n, err := strconv.ParseInt(s, 10, 64); err == nil {
			keepAlive = time.Duration(n) * time.Second
		}
	}

	if keepAlive < 0 {
		return time.Duration(math.MaxInt64)
	}

	return keepAlive
}

// LoadTimeout returns the duration for stall detection during model loads. LoadTimeout can be configured via the ROSE_LOAD_TIMEOUT environment variable.
// Zero or Negative values are treated as infinite.
// Default is 5 minutes.
func LoadTimeout() (loadTimeout time.Duration) {
	loadTimeout = 5 * time.Minute
	if s := Var("ROSE_LOAD_TIMEOUT"); s != "" {
		if d, err := time.ParseDuration(s); err == nil {
			loadTimeout = d
		} else if n, err := strconv.ParseInt(s, 10, 64); err == nil {
			loadTimeout = time.Duration(n) * time.Second
		}
	}

	if loadTimeout <= 0 {
		return time.Duration(math.MaxInt64)
	}

	return loadTimeout
}

func Remotes() []string {
	var r []string
	raw := strings.TrimSpace(Var("ROSE_REMOTES"))
	if raw == "" {
		r = []string{"ollama.com"}
	} else {
		r = strings.Split(raw, ",")
	}
	return r
}

func BoolWithDefault(k string) func(defaultValue bool) bool {
	return func(defaultValue bool) bool {
		if s := Var(k); s != "" {
			b, err := strconv.ParseBool(s)
			if err != nil {
				return true
			}

			return b
		}

		return defaultValue
	}
}

func Bool(k string) func() bool {
	withDefault := BoolWithDefault(k)
	return func() bool {
		return withDefault(false)
	}
}

// LogLevel returns the log level for the application.
// Values are 0 or false INFO (Default), 1 or true DEBUG, 2 TRACE
func LogLevel() slog.Level {
	level := slog.LevelInfo
	if s := Var("ROSE_DEBUG"); s != "" {
		if b, _ := strconv.ParseBool(s); b {
			level = slog.LevelDebug
		} else if i, _ := strconv.ParseInt(s, 10, 64); i != 0 {
			level = slog.Level(i * -4)
		}
	}

	return level
}

var (
	// FlashAttention enables the experimental flash attention feature.
	FlashAttention = BoolWithDefault("ROSE_FLASH_ATTENTION")
	// GoTemplate enables Modelfile TEMPLATE rendering when a model has one.
	GoTemplate = BoolWithDefault("ROSE_GO_TEMPLATE")
	// DebugLogRequests logs inference requests to disk for replay/debugging.
	DebugLogRequests = Bool("ROSE_DEBUG_LOG_REQUESTS")
	// KvCacheType is the quantization type for the K/V cache.
	KvCacheType = String("ROSE_KV_CACHE_TYPE")
	// NoHistory disables readline history.
	NoHistory = Bool("ROSE_NOHISTORY")
	// NoPrune disables pruning of model blobs on startup.
	NoPrune = Bool("ROSE_NOPRUNE")
	// SchedSpread allows scheduling models across all GPUs.
	SchedSpread = Bool("ROSE_SCHED_SPREAD")
	// ContextLength sets the default context length
	ContextLength = Uint("ROSE_CONTEXT_LENGTH", 0)
	// EnableVulkan controls Vulkan backend discovery.
	EnableVulkan = BoolWithDefault("ROSE_VULKAN")
	// EnableIntegratedGPU controls whether integrated GPUs may be selected.
	EnableIntegratedGPU = BoolWithDefault("ROSE_IGPU_ENABLE")
	// NoCloudEnv checks the ROSE_NO_CLOUD environment variable.
	NoCloudEnv = Bool("ROSE_NO_CLOUD")
	// CreateRemote forces model creation through the server API even when the server is local.
	CreateRemote = Bool("ROSE_CREATE_REMOTE")
)

func String(s string) func() string {
	return func() string {
		return Var(s)
	}
}

var (
	LLMLibrary = String("ROSE_LLM_LIBRARY")
	Editor     = String("ROSE_EDITOR")
	// APIToken is the optional Bearer token for the HTTP API. When
	// non-empty, the server requires "Authorization: Bearer <token>"
	// on /api/* and /v1/* requests (see middleware.APITokenMiddleware);
	// when empty, the API is unauthenticated, exactly as upstream.
	// This is a secret: never log its value. AsMap below reports only
	// whether it is set, because envconfig.Values() is logged at
	// server startup.
	APIToken = String("ROSE_API_TOKEN")

	// OpsKeysFile optionally overrides the ops API-key store path
	// (default ops_keys.json in the XDG config home; see the server ops console).
	// It is a path, not a secret: the store file is created 0600
	// and holds only key digests.
	OpsKeysFile = String("ROSE_OPS_KEYS_FILE")

	// RegistryKey selects which key signs the registry token exchange
	// (server.getAuthorizationToken): "" or "identity" (the default)
	// uses the identity key id_ed25519 in the XDG config home, exactly as before this
	// switch existed; "registry" uses the dedicated registry key
	// registry_ed25519 in the XDG config home (see auth.SignRegistry). Any other value
	// is a configuration error at the exchange, never a silent fallback.
	// The value is a selector, not a secret.
	RegistryKey = String("ROSE_REGISTRY_KEY")

	CudaVisibleDevices    = String("CUDA_VISIBLE_DEVICES")
	HipVisibleDevices     = String("HIP_VISIBLE_DEVICES")
	RocrVisibleDevices    = String("ROCR_VISIBLE_DEVICES")
	VkVisibleDevices      = String("GGML_VK_VISIBLE_DEVICES")
	GpuDeviceOrdinal      = String("GPU_DEVICE_ORDINAL")
	HsaOverrideGfxVersion = String("HSA_OVERRIDE_GFX_VERSION")
)

func Uint(key string, defaultValue uint) func() uint {
	return func() uint {
		if s := Var(key); s != "" {
			if n, err := strconv.ParseUint(s, 10, 64); err != nil {
				slog.Warn("invalid environment variable, using default", "key", key, "value", s, "default", defaultValue)
			} else {
				return uint(n)
			}
		}

		return defaultValue
	}
}

var (
	// NumParallel sets the number of parallel model requests. NumParallel can be configured via the ROSE_NUM_PARALLEL environment variable.
	NumParallel = Uint("ROSE_NUM_PARALLEL", 1)
	// MaxRunners sets the maximum number of loaded models. MaxRunners can be configured via the ROSE_MAX_LOADED_MODELS environment variable.
	MaxRunners = Uint("ROSE_MAX_LOADED_MODELS", 0)
	// MaxQueue sets the maximum number of queued requests. MaxQueue can be configured via the ROSE_MAX_QUEUE environment variable.
	MaxQueue = Uint("ROSE_MAX_QUEUE", 512)
	// MaxTransferStreams caps the number of simultaneous body-bearing
	// transfers during safetensors model pulls/pushes, keeping slower
	// networks from being saturated. Tune higher for fast networks. Has
	// no effect on GGUF transfers, which use the legacy upload/download
	// paths.
	MaxTransferStreams = Uint("ROSE_MAX_TRANSFER_STREAMS", 4)
)

func Uint64(key string, defaultValue uint64) func() uint64 {
	return func() uint64 {
		if s := Var(key); s != "" {
			if n, err := strconv.ParseUint(s, 10, 64); err != nil {
				slog.Warn("invalid environment variable, using default", "key", key, "value", s, "default", defaultValue)
			} else {
				return n
			}
		}

		return defaultValue
	}
}

// Set aside VRAM per GPU
var GpuOverhead = Uint64("ROSE_GPU_OVERHEAD", 0)

type EnvVar struct {
	Name        string
	Value       any
	Description string
}

func AsMap() map[string]EnvVar {
	ret := map[string]EnvVar{
		"ROSE_DEBUG":                {"ROSE_DEBUG", LogLevel(), "Show additional debug information (e.g. ROSE_DEBUG=1)"},
		"ROSE_DEBUG_LOG_REQUESTS":   {"ROSE_DEBUG_LOG_REQUESTS", DebugLogRequests(), "Log inference request bodies and replay curl commands to a temp directory"},
		"ROSE_GO_TEMPLATE":          {"ROSE_GO_TEMPLATE", GoTemplate(true), "Enable Modelfile TEMPLATE based rendering when available"},
		"ROSE_FLASH_ATTENTION":      {"ROSE_FLASH_ATTENTION", FlashAttention(false), "Enabled flash attention"},
		"ROSE_KV_CACHE_TYPE":        {"ROSE_KV_CACHE_TYPE", KvCacheType(), "Quantization type for the K/V cache (default: f16)"},
		"ROSE_GPU_OVERHEAD":         {"ROSE_GPU_OVERHEAD", GpuOverhead(), "Reserve a portion of VRAM per GPU (bytes)"},
		"ROSE_IGPU_ENABLE":          {"ROSE_IGPU_ENABLE", String("ROSE_IGPU_ENABLE")(), "Enable integrated GPUs"},
		"LLAMA_ARG_FIT":             {"LLAMA_ARG_FIT", String("LLAMA_ARG_FIT")(), "Enable llama.cpp automatic fit of unset memory options (default \"on\")"},
		"LLAMA_ARG_FIT_TARGET":      {"LLAMA_ARG_FIT_TARGET", String("LLAMA_ARG_FIT_TARGET")(), "Target free VRAM margin per device for llama.cpp fit (MiB)"},
		"ROSE_HOST":                 {"ROSE_HOST", Host(), "IP Address for the rose server (default 127.0.0.1:11434)"},
		"ROSE_TLS_CERT":             {"ROSE_TLS_CERT", Var("ROSE_TLS_CERT"), "PEM identity certificate chain for explicit HTTPS"},
		"ROSE_TLS_KEY":              {"ROSE_TLS_KEY", Var("ROSE_TLS_KEY"), "PEM private key file for explicit HTTPS (owner-only permissions)"},
		"ROSE_TLS_CLIENT_CA":        {"ROSE_TLS_CLIENT_CA", Var("ROSE_TLS_CLIENT_CA"), "PEM CA bundle required to verify HTTPS client certificates on the server"},
		"ROSE_TLS_CA":               {"ROSE_TLS_CA", Var("ROSE_TLS_CA"), "PEM CA bundle replacing system server roots for the HTTPS API client"},
		"ROSE_KEEP_ALIVE":           {"ROSE_KEEP_ALIVE", KeepAlive(), "The duration that models stay loaded in memory (default \"5m\")"},
		"ROSE_LLM_LIBRARY":          {"ROSE_LLM_LIBRARY", LLMLibrary(), "Set LLM library to bypass autodetection"},
		"ROSE_LOAD_TIMEOUT":         {"ROSE_LOAD_TIMEOUT", LoadTimeout(), "How long to allow model loads to stall before giving up (default \"5m\")"},
		"ROSE_MAX_LOADED_MODELS":    {"ROSE_MAX_LOADED_MODELS", MaxRunners(), "Maximum number of loaded models per GPU"},
		"ROSE_MAX_TRANSFER_STREAMS": {"ROSE_MAX_TRANSFER_STREAMS", MaxTransferStreams(), "Maximum parallel transfer streams for safetensors model pulls/pushes (default 4)"},
		"ROSE_MAX_QUEUE":            {"ROSE_MAX_QUEUE", MaxQueue(), "Maximum number of queued requests"},
		"ROSE_MODELS":               {"ROSE_MODELS", Models(), "The path to the models directory"},
		"ROSE_NO_CLOUD":             {"ROSE_NO_CLOUD", NoCloud(), "Disable Rose cloud features (remote inference and web search)"},
		"ROSE_NOHISTORY":            {"ROSE_NOHISTORY", NoHistory(), "Do not preserve readline history"},
		"ROSE_NOPRUNE":              {"ROSE_NOPRUNE", NoPrune(), "Do not prune model blobs on startup"},
		"ROSE_NUM_PARALLEL":         {"ROSE_NUM_PARALLEL", NumParallel(), "Maximum number of parallel requests"},
		"ROSE_ORIGINS":              {"ROSE_ORIGINS", AllowedOrigins(), "A comma separated list of allowed origins"},
		"ROSE_SCHED_SPREAD":         {"ROSE_SCHED_SPREAD", SchedSpread(), "Always schedule model across all GPUs"},
		"ROSE_CONTEXT_LENGTH":       {"ROSE_CONTEXT_LENGTH", ContextLength(), "Context length to use unless otherwise specified (default: 4k/32k/256k based on VRAM)"},
		"ROSE_CREATE_REMOTE":        {"ROSE_CREATE_REMOTE", CreateRemote(), "Force model creation through the server API even when the server is local"},
		"ROSE_EDITOR":               {"ROSE_EDITOR", Editor(), "Path to editor for interactive prompt editing (Ctrl+G)"},
		"ROSE_REMOTES":              {"ROSE_REMOTES", Remotes(), "Allowed hosts for remote models (default \"ollama.com\")"},
		// The value here is deliberately a set/unset flag, not the
		// token: Values() is logged at startup and a secret must
		// never reach the log.
		"ROSE_API_TOKEN":     {"ROSE_API_TOKEN", APIToken() != "", "Require Authorization: Bearer <token> on /api/* and /v1/* requests (value never shown)"},
		"ROSE_OPS_KEYS_FILE": {"ROSE_OPS_KEYS_FILE", OpsKeysFile(), "Path to the ops API-key store (default ops_keys.json in the XDG config home)"},
		"ROSE_REGISTRY_KEY":  {"ROSE_REGISTRY_KEY", RegistryKey(), "Key that signs registry token exchanges: \"identity\" (default) or \"registry\""},

		// Informational
		"HTTP_PROXY":  {"HTTP_PROXY", String("HTTP_PROXY")(), "HTTP proxy"},
		"HTTPS_PROXY": {"HTTPS_PROXY", String("HTTPS_PROXY")(), "HTTPS proxy"},
		"NO_PROXY":    {"NO_PROXY", String("NO_PROXY")(), "No proxy"},
	}

	if runtime.GOOS != "windows" {
		// Windows environment variables are case-insensitive so there's no need to duplicate them
		ret["http_proxy"] = EnvVar{"http_proxy", String("http_proxy")(), "HTTP proxy"}
		ret["https_proxy"] = EnvVar{"https_proxy", String("https_proxy")(), "HTTPS proxy"}
		ret["no_proxy"] = EnvVar{"no_proxy", String("no_proxy")(), "No proxy"}
	}

	if runtime.GOOS != "darwin" {
		ret["CUDA_VISIBLE_DEVICES"] = EnvVar{"CUDA_VISIBLE_DEVICES", CudaVisibleDevices(), "Set which NVIDIA devices are visible"}
		ret["HIP_VISIBLE_DEVICES"] = EnvVar{"HIP_VISIBLE_DEVICES", HipVisibleDevices(), "Set which AMD devices are visible by numeric ID"}
		ret["ROCR_VISIBLE_DEVICES"] = EnvVar{"ROCR_VISIBLE_DEVICES", RocrVisibleDevices(), "Set which AMD devices are visible by UUID or numeric ID"}
		ret["GGML_VK_VISIBLE_DEVICES"] = EnvVar{"GGML_VK_VISIBLE_DEVICES", VkVisibleDevices(), "Set which Vulkan devices are visible by numeric ID"}
		ret["GPU_DEVICE_ORDINAL"] = EnvVar{"GPU_DEVICE_ORDINAL", GpuDeviceOrdinal(), "Set which AMD devices are visible by numeric ID"}
		ret["HSA_OVERRIDE_GFX_VERSION"] = EnvVar{"HSA_OVERRIDE_GFX_VERSION", HsaOverrideGfxVersion(), "Override the gfx used for all detected AMD GPUs"}
		ret["ROSE_VULKAN"] = EnvVar{"ROSE_VULKAN", EnableVulkan(true), "Enable Vulkan support"}
	}

	return ret
}

func Values() map[string]string {
	vals := make(map[string]string)
	for k, v := range AsMap() {
		switch {
		case k == "ROSE_HOST":
			if host, err := HostURL(); err == nil {
				vals[k] = host.String()
			} else {
				vals[k] = "[invalid endpoint]"
			}
		case strings.HasSuffix(strings.ToUpper(k), "_PROXY") || strings.HasPrefix(k, "ROSE_TLS_"):
			if Var(k) != "" {
				vals[k] = "[configured]"
			} else {
				vals[k] = ""
			}
		default:
			vals[k] = fmt.Sprintf("%v", v.Value)
		}
	}
	return vals
}

// Var returns an environment variable stripped of leading and trailing quotes or spaces.
func Var(key string) string {
	return strings.Trim(strings.TrimSpace(os.Getenv(key)), "\"'")
}

// serverConfigData holds the parsed fields from the XDG config home's server.json.
type serverConfigData struct {
	DisableOllamaCloud bool `json:"disable_ollama_cloud,omitempty"`
}

var (
	serverCfgMu     sync.RWMutex
	serverCfgLoaded bool
	serverCfg       serverConfigData
)

// ServerConfigPath returns the path of server.json in the XDG config home.
func ServerConfigPath() (string, error) {
	configHome, err := xdg.ConfigHome()
	if err != nil {
		return "", err
	}
	return filepath.Join(configHome, "server.json"), nil
}

func loadServerConfig() {
	serverCfgMu.RLock()
	if serverCfgLoaded {
		serverCfgMu.RUnlock()
		return
	}
	serverCfgMu.RUnlock()

	cfg := serverConfigData{}
	if path, err := ServerConfigPath(); err == nil {
		data, err := os.ReadFile(path)
		if err != nil {
			if !errors.Is(err, os.ErrNotExist) {
				slog.Debug("envconfig: could not read server config", "error", err)
			}
		} else if err := json.Unmarshal(data, &cfg); err != nil {
			slog.Debug("envconfig: could not parse server config", "error", err)
		}
	}

	serverCfgMu.Lock()
	defer serverCfgMu.Unlock()
	if serverCfgLoaded {
		return
	}
	serverCfg = cfg
	serverCfgLoaded = true
}

func cachedServerConfig() serverConfigData {
	serverCfgMu.RLock()
	defer serverCfgMu.RUnlock()
	return serverCfg
}

// ReloadServerConfig refreshes the cached server.json settings.
func ReloadServerConfig() {
	serverCfgMu.Lock()
	serverCfgLoaded = false
	serverCfg = serverConfigData{}
	serverCfgMu.Unlock()

	loadServerConfig()
}

// NoCloud returns true if Rose cloud features are disabled,
// checking both the ROSE_NO_CLOUD environment variable and
// the disable_ollama_cloud field in server.json in the XDG config home.
func NoCloud() bool {
	if NoCloudEnv() {
		return true
	}
	loadServerConfig()
	return cachedServerConfig().DisableOllamaCloud
}

// NoCloudSource returns the source of the cloud-disabled decision.
// Returns "none", "env", "config", or "both".
func NoCloudSource() string {
	envDisabled := NoCloudEnv()
	loadServerConfig()
	configDisabled := cachedServerConfig().DisableOllamaCloud

	switch {
	case envDisabled && configDisabled:
		return "both"
	case envDisabled:
		return "env"
	case configDisabled:
		return "config"
	default:
		return "none"
	}
}
