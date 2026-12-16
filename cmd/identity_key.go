package cmd

import (
	"fmt"

	"github.com/spf13/cobra"

	"github.com/qompassai/rose/auth"
)

// IdentityKeyHandler provisions the identity keypair
// (id_ed25519 in the XDG config home) backing identity signing, or — with --adopt —
// ratifies an existing keypair in place as the provisioned identity.
// It prints the public key only; the private key never leaves the XDG config home.
// Provisioning is explicit — the serve path never generates this key.
func IdentityKeyHandler(cmd *cobra.Command, args []string) error {
	adopt, err := cmd.Flags().GetBool("adopt")
	if err != nil {
		return err
	}

	if adopt {
		publicKey, fingerprint, err := auth.AdoptIdentityKeypair()
		if err != nil {
			return err
		}

		fmt.Println("Identity key adopted at id_ed25519 in the XDG config home (both files unchanged).")
		fmt.Println()
		fmt.Println("Identity public key:")
		fmt.Println()
		fmt.Println(publicKey)
		fmt.Println()
		fmt.Println("Fingerprint:")
		fmt.Println()
		fmt.Println(fingerprint)
		return nil
	}

	publicKey, err := auth.ProvisionIdentityKeypair()
	if err != nil {
		return err
	}

	fmt.Println("Identity key provisioned at id_ed25519 in the XDG config home (private key not shown).")
	fmt.Println()
	fmt.Println("Identity public key:")
	fmt.Println()
	fmt.Println(publicKey)
	fmt.Println()
	fmt.Println("This key is Rose's local identity credential: the serve path")
	fmt.Println("uses it for identity-dependent operations and never generates")
	fmt.Println("it implicitly. Nothing is connected or registered anywhere by")
	fmt.Println("this act; keep the private key in the XDG config home.")
	return nil
}
