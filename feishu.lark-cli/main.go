// Copyright (c) 2026 Xpeech contributors.
// SPDX-License-Identifier: MIT

// This wrapper keeps the upstream lark-cli command tree intact while replacing
// its credential source with the provider generated from Xpeech's conf.toml.
package main

import (
	"os"

	"github.com/larksuite/cli/cmd"

	_ "github.com/larksuite/cli/mycred"
)

func main() {
	// Xpeech distributes the CLI and its skills through the backend image.
	_ = os.Setenv("LARKSUITE_CLI_NO_UPDATE_NOTIFIER", "1")
	_ = os.Setenv("LARKSUITE_CLI_NO_SKILLS_NOTIFIER", "1")
	os.Exit(cmd.Execute())
}
