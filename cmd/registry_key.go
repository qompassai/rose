package cmd

import (
	"fmt"

	"github.com/spf13/cobra"

	"github.com/qompassai/rose/auth"
)

// RegistryKeyHandler provisions the dedicated registry keypair
// (registry_ed25519 in the XDG config home) used by the registry token exchange when
// ROSE_REGISTRY_KEY=registry. It prints the public key only; the private
// key never leaves the XDG config home. Provisioning is explicit — the serve path
// never generates this key.
func RegistryKeyHandler(cmd *cobra.Command, args []string) error {
	publicKey, err := auth.ProvisionRegistryKeypair()
	if err != nil {
		return err
	}

	fmt.Println("Registry key provisioned at registry_ed25519 in the XDG config home (private key not shown).")
	fmt.Println()
	fmt.Println("Registry public key:")
	fmt.Println()
	fmt.Println(publicKey)
	fmt.Println()
	fmt.Println("Next step: connect this public key to your ollama.com account (the")
	fmt.Println("same connect flow `rose signin` uses, with this key in place of the")
	fmt.Println("identity key), then set ROSE_REGISTRY_KEY=registry in the server")
	fmt.Println("environment. Until the switch is set, the identity key keeps")
	fmt.Println("signing registry token exchanges, exactly as before.")
	return nil
}
