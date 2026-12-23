// Copyright (c) 2026 Xpeech contributors.
// SPDX-License-Identifier: MIT

package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/larksuite/cli/extension/credential"
	"github.com/larksuite/cli/mycred"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	flags := flag.NewFlagSet("lark-cli-user-token", flag.ContinueOnError)
	flags.SetOutput(stderr)
	flags.Usage = func() {
		fmt.Fprintln(stderr, "Usage: lark-cli-user-token\nPrint the current Feishu user access token.")
	}
	if err := flags.Parse(args); err == flag.ErrHelp {
		return 0
	} else if err != nil {
		return 2
	}
	if flags.NArg() != 0 {
		flags.Usage()
		return 2
	}

	provider := &mycred.Provider{}
	token, err := provider.ResolveToken(context.Background(), credential.TokenSpec{Type: credential.TokenTypeUAT})
	if err != nil {
		fmt.Fprintf(stderr, "lark-cli-user-token: %v\n", err)
		return 1
	}
	if _, err := fmt.Fprintln(stdout, token.Value); err != nil {
		fmt.Fprintf(stderr, "lark-cli-user-token: write token: %v\n", err)
		return 1
	}
	return 0
}
