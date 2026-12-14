package cmd

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/spf13/cobra"

	"github.com/qompassai/rose/envconfig"
	"github.com/qompassai/rose/server"
)

// The `rose ops` command group is the by-hand surface of the ops
// console (docs/ops-console.md). Key commands operate on the local key
// store directly — the running server re-reads the store whenever it
// changes, so no restart is needed. Status and request-log commands
// read the running server's console API, which accepts loopback
// connections, so they work against a local server with no credential.

func newOpsCmd() *cobra.Command {
	opsCmd := &cobra.Command{
		Use:   "ops",
		Short: "Operate the serving console: API keys, queues, request log, recipes",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			return cmd.Help()
		},
	}

	keyCmd := &cobra.Command{
		Use:   "key",
		Short: "Manage ops API keys",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			return cmd.Help()
		},
	}

	keyIssueCmd := &cobra.Command{
		Use:   "issue",
		Short: "Issue a new API key (shown once)",
		Args:  cobra.ExactArgs(0),
		RunE:  opsKeyIssueHandler,
	}
	keyIssueCmd.Flags().String("label", "", "Label for the key (who or what it is for)")
	keyIssueCmd.Flags().Bool("admin", false, "Make this an admin key (also opens the ops console remotely)")
	keyIssueCmd.MarkFlagRequired("label")

	keyListCmd := &cobra.Command{
		Use:   "list",
		Short: "List API keys (metadata only)",
		Args:  cobra.ExactArgs(0),
		RunE:  opsKeyListHandler,
	}

	keyRevokeCmd := &cobra.Command{
		Use:   "revoke ID",
		Short: "Revoke an API key by ID",
		Args:  cobra.ExactArgs(1),
		RunE:  opsKeyRevokeHandler,
	}

	keyCmd.AddCommand(keyIssueCmd, keyListCmd, keyRevokeCmd)

	statusCmd := &cobra.Command{
		Use:   "status",
		Short: "Show console status: warnings, keys, queues",
		Args:  cobra.ExactArgs(0),
		RunE:  opsStatusHandler,
	}

	requestsCmd := &cobra.Command{
		Use:   "requests",
		Short: "Show the request log of the running server",
		Args:  cobra.ExactArgs(0),
		RunE:  opsRequestsHandler,
	}
	requestsCmd.Flags().String("model", "", "Only requests for this model (exact match)")
	requestsCmd.Flags().String("key", "", "Only requests made with this key ID (exact match)")
	requestsCmd.Flags().String("status", "", "Only requests with this HTTP status code")
	requestsCmd.Flags().String("since", "", "Only requests at or after this RFC 3339 time")
	requestsCmd.Flags().String("until", "", "Only requests at or before this RFC 3339 time")
	requestsCmd.Flags().Int("limit", 0, "Maximum requests to show (default 100)")

	recipeCmd := &cobra.Command{
		Use:   "recipe",
		Short: "Print per-client connection recipes for the issued keys",
		Args:  cobra.ExactArgs(0),
		RunE:  opsRecipeHandler,
	}

	opsCmd.AddCommand(keyCmd, statusCmd, requestsCmd, recipeCmd)
	return opsCmd
}

func opsKeyIssueHandler(cmd *cobra.Command, _ []string) error {
	label, err := cmd.Flags().GetString("label")
	if err != nil {
		return err
	}
	admin, err := cmd.Flags().GetBool("admin")
	if err != nil {
		return err
	}

	plaintext, info, err := server.IssueOpsKey(label, admin)
	if err != nil {
		return err
	}

	fmt.Println("API key issued. Save it now: it is shown only here, and the server cannot show it again.")
	fmt.Println()
	fmt.Printf("  id:    %s\n  label: %s\n  admin: %t\n  key:   %s\n", info.ID, info.Label, info.Admin, plaintext)
	fmt.Println()
	fmt.Println("Clients send it as \"Authorization: Bearer <key>\" or \"X-Api-Key: <key>\".")
	if info.Admin {
		fmt.Println("This is an admin key: it also opens the ops console from non-loopback connections. Keep it like a password.")
	}
	return nil
}

func printOpsKeys(w io.Writer, infos []server.OpsKeyInfo) {
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "ID\tLABEL\tADMIN\tCREATED (UTC)\tLAST USED (UTC)\tSTATE")
	for _, info := range infos {
		lastUsed := "never"
		if info.LastUsedAt != nil {
			lastUsed = info.LastUsedAt.Format("2006-01-02 15:04:05")
		}
		state := "active"
		if info.RevokedAt != nil {
			state = "revoked"
		}
		fmt.Fprintf(tw, "%s\t%s\t%t\t%s\t%s\t%s\n",
			info.ID, info.Label, info.Admin, info.CreatedAt.Format("2006-01-02 15:04:05"), lastUsed, state)
	}
	tw.Flush()
}

func opsKeyListHandler(_ *cobra.Command, _ []string) error {
	infos, err := server.ListOpsKeys()
	if err != nil {
		return err
	}
	if len(infos) == 0 {
		fmt.Println("No API keys issued. The API is unauthenticated while no key is active and ROSE_API_TOKEN is unset.")
		return nil
	}
	printOpsKeys(os.Stdout, infos)
	return nil
}

func opsKeyRevokeHandler(_ *cobra.Command, args []string) error {
	info, err := server.RevokeOpsKey(args[0])
	if err != nil {
		return err
	}
	fmt.Printf("Revoked key %s (%s). It is refused from the next request on.\n", info.ID, info.Label)
	return nil
}

type opsStatusWire struct {
	Bind         string                  `json:"bind"`
	AuthRequired bool                    `json:"auth_required"`
	Warnings     []string                `json:"warnings"`
	Keys         []server.OpsKeyInfo     `json:"keys"`
	Queues       []server.ModelQueueStat `json:"queues"`
	Captions     map[string]string       `json:"captions"`
}

type opsRequestsWire struct {
	Requests []server.OpsRequestRecord `json:"requests"`
	Captions map[string]string         `json:"captions"`
}

// getOpsJSON reads one console API endpoint from the running server.
// The console accepts loopback connections, which is where the CLI
// runs in the normal single-machine setup.
func getOpsJSON(cmd *cobra.Command, path string, out any) error {
	base := strings.TrimSuffix(envconfig.ConnectableHost().String(), "/")
	req, err := http.NewRequestWithContext(cmd.Context(), http.MethodGet, base+path, nil)
	if err != nil {
		return err
	}

	client := &http.Client{Timeout: 15 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("could not reach a running Rose server at %s: %w", base, err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return err
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("rose server returned %s: %s", resp.Status, strings.TrimSpace(string(body)))
	}
	if err := json.Unmarshal(body, out); err != nil {
		return fmt.Errorf("decode response from %s: %w", path, err)
	}
	return nil
}

func opsStatusHandler(cmd *cobra.Command, _ []string) error {
	var status opsStatusWire
	if err := getOpsJSON(cmd, "/ops/api/status", &status); err != nil {
		return err
	}

	fmt.Printf("Rose ops status — serving on %s\n", status.Bind)
	fmt.Printf("API authentication required: %t\n", status.AuthRequired)
	for _, warning := range status.Warnings {
		fmt.Printf("warning: %s\n", warning)
	}

	fmt.Println()
	fmt.Println("Keys:")
	if len(status.Keys) == 0 {
		fmt.Println("  none issued")
	} else {
		printOpsKeys(os.Stdout, status.Keys)
	}

	fmt.Println()
	fmt.Println("Queues:")
	if len(status.Queues) == 0 {
		fmt.Println("  no requests waiting for a runner")
	} else {
		tw := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
		fmt.Fprintln(tw, "MODEL\tWAITING\tOLDEST WAIT (MS)")
		for _, q := range status.Queues {
			fmt.Fprintf(tw, "%s\t%d\t%s\n", q.Model, q.Pending, q.OldestWaitDisplay())
		}
		tw.Flush()
		fmt.Printf("note: %s %s\n", status.Captions["queue_depth"], status.Captions["queue_oldest_wait"])
	}
	return nil
}

func opsRequestsHandler(cmd *cobra.Command, _ []string) error {
	query := url.Values{}
	for _, name := range []string{"model", "key", "status", "since", "until"} {
		if v, err := cmd.Flags().GetString(name); err == nil && v != "" {
			query.Set(name, v)
		}
	}
	if limit, err := cmd.Flags().GetInt("limit"); err == nil && limit > 0 {
		query.Set("limit", fmt.Sprintf("%d", limit))
	}

	path := "/ops/api/requests"
	if encoded := query.Encode(); encoded != "" {
		path += "?" + encoded
	}

	var wire opsRequestsWire
	if err := getOpsJSON(cmd, path, &wire); err != nil {
		return err
	}
	if len(wire.Requests) == 0 {
		fmt.Println("No requests match. The log is held in memory and clears when the server restarts.")
		return nil
	}

	tw := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "TIME (UTC)\tROUTE\tMODEL\tKEY\tSTATUS\tPROMPT\tCOMPLETION\tCACHED\tTTFT (MS)\tLATENCY (MS)")
	for _, r := range wire.Requests {
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%d\t%s\t%s\t%s\t%s\t%d\n",
			r.Time.Format("2006-01-02 15:04:05"), r.Route, r.ModelDisplay(), r.KeyLabel, r.Status,
			r.PromptTokensDisplay(), r.CompletionTokensDisplay(), r.CachedTokensDisplay(), r.TTFTDisplay(), r.LatencyMillis)
	}
	tw.Flush()

	for _, metric := range []string{"prompt_tokens", "completion_tokens", "cached_tokens", "ttft_ms", "latency_ms", "status", "key_label"} {
		if caption, ok := wire.Captions[metric]; ok {
			fmt.Printf("note (%s): %s\n", metric, caption)
		}
	}
	return nil
}

func opsRecipeHandler(_ *cobra.Command, _ []string) error {
	recipes, err := server.BuildOpsRecipes()
	if err != nil {
		return err
	}
	for i, recipe := range recipes {
		if i > 0 {
			fmt.Println()
		}
		fmt.Printf("Recipe for %q", recipe.KeyLabel)
		if recipe.KeyID != "" {
			fmt.Printf(" (%s)", recipe.KeyID)
		}
		fmt.Println()
		fmt.Printf("  base url: %s\n  auth:     %s\n", recipe.BaseURL, recipe.AuthHeader)
		fmt.Println("  OpenAI-compatible clients:")
		for _, line := range recipe.OpenAIEnv {
			fmt.Printf("    %s\n", line)
		}
		fmt.Println("  Anthropic-compatible clients:")
		for _, line := range recipe.AnthropicEnv {
			fmt.Printf("    %s\n", line)
		}
		fmt.Printf("  check: %s\n", recipe.Curl)
		fmt.Printf("  note: %s\n", recipe.Note)
	}
	return nil
}
