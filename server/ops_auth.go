package server

import (
	"crypto/sha256"
	"crypto/subtle"
	"log/slog"
	"net"
	"net/http"
	"strings"

	"github.com/gin-gonic/gin"

	"github.com/qompassai/rose/envconfig"
)

// Ops authentication: the union credential check for the API trees and
// the access guard for the ops console. The behavior contract lives in
// docs/ops-console.md; the load-bearing decisions:
//
//   - API scope is the /api/ and /v1/ trees, the same scope as
//     middleware.APITokenMiddleware (see opsProtectedPath).
//   - Accepted API credentials are ROSE_API_TOKEN (when set) and every
//     active ops key. While no key record exists and no token is set,
//     the middleware is a pass-through, exactly as the API has always
//     behaved. Once the first key is issued, authentication stays on
//     while any key record exists: revoking the last active key does
//     NOT reopen the API — only deleting the store file does.
//   - A key store that cannot be read fails closed (500), never open:
//     a corrupt store must not silently drop authentication.
//   - The console accepts loopback connections and admin keys. There
//     is deliberately no forwarded-header trust: the peer address is
//     the only source, so a proxy cannot mint loopback requests.

const (
	opsKeyIDContextKey    = "rose.ops.key_id"
	opsKeyLabelContextKey = "rose.ops.key_label"

	// opsEnvTokenKeyLabel attributes requests authenticated by
	// ROSE_API_TOKEN in the request log.
	opsEnvTokenKeyLabel = "env-token"

	// opsNoKeyLabel attributes requests made while no credential was
	// required or presented.
	opsNoKeyLabel = "none"
)

// opsProtectedPath reports whether path is in the API credential scope.
// Keep in sync with middleware.apiTokenProtectedPath.
func opsProtectedPath(path string) bool {
	return path == "/api" || strings.HasPrefix(path, "/api/") ||
		path == "/v1" || strings.HasPrefix(path, "/v1/")
}

// presentedAPICredential extracts the credential from an
// "Authorization: Bearer <key>" header or an "X-Api-Key: <key>" header
// (the Anthropic-client shape). A non-Bearer Authorization header is
// not a credential and does not fall through to X-Api-Key.
func presentedAPICredential(c *gin.Context) string {
	if h := c.GetHeader("Authorization"); h != "" {
		scheme, credential, found := strings.Cut(h, " ")
		if found && strings.EqualFold(scheme, "Bearer") {
			return strings.TrimSpace(credential)
		}
		return ""
	}
	return strings.TrimSpace(c.GetHeader("X-Api-Key"))
}

// opsCredentialsMiddleware enforces the union credential check on the
// API trees and records the attribution (key ID and label) in the gin
// context for the accounting middleware. It replaces the bare
// ROSE_API_TOKEN middleware in GenerateRoutes: while the key store
// holds no record its behavior is exactly that middleware's.
func (s *Server) opsCredentialsMiddleware() gin.HandlerFunc {
	envToken := envconfig.APIToken()
	var envDigest []byte
	if envToken != "" {
		d := sha256.Sum256([]byte(envToken))
		envDigest = d[:]
	}

	return func(c *gin.Context) {
		if !opsProtectedPath(c.Request.URL.Path) {
			c.Next()
			return
		}

		store, err := defaultOpsKeyStore()
		if err != nil {
			slog.Error("ops key store path unavailable; refusing api request", "error", err)
			c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": "api key store unavailable"})
			return
		}
		infos, err := store.list()
		if err != nil {
			slog.Error("ops key store unreadable; refusing api request", "error", err)
			c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": "api key store unavailable"})
			return
		}

		if envDigest == nil && len(infos) == 0 {
			c.Set(opsKeyLabelContextKey, opsNoKeyLabel)
			c.Next()
			return
		}

		presented := presentedAPICredential(c)
		digest := sha256.Sum256([]byte(presented))

		if envDigest != nil && subtle.ConstantTimeCompare(digest[:], envDigest) == 1 {
			c.Set(opsKeyLabelContextKey, opsEnvTokenKeyLabel)
			c.Next()
			return
		}
		if presented != "" {
			if info, ok := store.authenticateDigest(digest); ok {
				c.Set(opsKeyIDContextKey, info.ID)
				c.Set(opsKeyLabelContextKey, info.Label)
				c.Next()
				return
			}
		}

		c.Header("WWW-Authenticate", "Bearer")
		c.AbortWithStatusJSON(http.StatusUnauthorized, gin.H{"error": "unauthorized"})
	}
}

// opsConsoleMiddleware guards every /ops route: the peer must be
// loopback, or present an admin ops key. Failures get a fixed 401 body
// that names the rule but never echoes a credential.
func (s *Server) opsConsoleMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		if isLoopbackRemoteAddr(c.Request.RemoteAddr) {
			c.Next()
			return
		}

		if presented := presentedAPICredential(c); presented != "" {
			if store, err := defaultOpsKeyStore(); err == nil {
				digest := sha256.Sum256([]byte(presented))
				if info, ok := store.authenticateDigest(digest); ok && info.Admin {
					c.Next()
					return
				}
			} else {
				slog.Error("ops key store path unavailable; refusing console request", "error", err)
			}
		}

		c.Header("WWW-Authenticate", "Bearer")
		c.AbortWithStatusJSON(http.StatusUnauthorized, gin.H{"error": "ops console requires a loopback connection or an admin api key"})
	}
}

// isLoopbackRemoteAddr reports whether a request's peer address is a
// loopback IP. The address is the transport peer (Request.RemoteAddr);
// forwarded headers are never consulted.
func isLoopbackRemoteAddr(remoteAddr string) bool {
	host, _, err := net.SplitHostPort(remoteAddr)
	if err != nil {
		host = remoteAddr
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}
