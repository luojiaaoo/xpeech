package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
)

func TestRunRequiresTokenManager(t *testing.T) {
	t.Setenv("LARKSUITE_CLI_USER_ACCESS_TOKEN", "u-custom")
	t.Setenv("XPEECH_TOKEN_MANAGER_URL", "")
	t.Setenv("SHELL_USER_JWT", "")
	var stdout, stderr bytes.Buffer
	if code := run(nil, &stdout, &stderr); code != 1 || stdout.Len() != 0 || !strings.Contains(stderr.String(), "XPEECH_TOKEN_MANAGER_URL must be configured") {
		t.Fatalf("got exit %d, stdout %q, stderr %q", code, stdout.String(), stderr.String())
	}
}

func TestRunWithTokenManager(t *testing.T) {
	const authURL = "https://accounts.feishu.cn/device/test"
	tests := []struct {
		name     string
		status   int
		body     string
		exitCode int
		stdout   string
		stderr   string
	}{
		{
			name:   "authorized",
			status: http.StatusOK,
			body:   `{"access_token":"u-managed","scope":"offline_access"}`,
			stdout: "u-managed\n",
		},
		{
			name:     "authorization required",
			status:   http.StatusPreconditionRequired,
			body:     `{"detail":{"type":"authorization_required","authorization_url":"` + authURL + `"}}`,
			exitCode: 1,
			stderr:   "lark-cli-user-token: authorization_required: open " + authURL + "\n",
		},
		{
			name:     "expired shell credential",
			status:   http.StatusUnauthorized,
			body:     `{"detail":"Invalid or expired token manager credential"}`,
			exitCode: 1,
			stderr:   "lark-cli-user-token: invalid or expired token manager credential\n",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("LARKSUITE_CLI_USER_ACCESS_TOKEN", "u-custom")
			t.Setenv("XPEECH_TOKEN_MANAGER_URL", "http://token-manager.test/")
			t.Setenv("SHELL_USER_JWT", "test-shell-jwt")
			t.Setenv("HOME", t.TempDir())
			originalTransport := http.DefaultTransport
			t.Cleanup(func() { http.DefaultTransport = originalTransport })
			http.DefaultTransport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
				if req.Method != http.MethodPost || req.URL.String() != "http://token-manager.test/v1/token/resolve" {
					t.Fatalf("unexpected request: %s %s", req.Method, req.URL)
				}
				if req.Header.Get("Authorization") != "Bearer test-shell-jwt" {
					t.Fatal("request missing the shell user credential")
				}
				defer req.Body.Close()
				var payload map[string]string
				if err := json.NewDecoder(req.Body).Decode(&payload); err != nil || len(payload) != 1 || payload["token_type"] != "user" {
					t.Fatalf("unexpected request body: %v, decode error: %v", payload, err)
				}
				return &http.Response{StatusCode: tc.status, Body: io.NopCloser(strings.NewReader(tc.body))}, nil
			})

			var stdout, stderr bytes.Buffer
			if code := run(nil, &stdout, &stderr); code != tc.exitCode || stdout.String() != tc.stdout || stderr.String() != tc.stderr {
				t.Fatalf("got exit %d, stdout %q, stderr %q", code, stdout.String(), stderr.String())
			}
		})
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}
