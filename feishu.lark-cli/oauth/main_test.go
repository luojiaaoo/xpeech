package main

import (
    "encoding/json"
    "io"
    "net/http"
    "net/http/httptest"
    "testing"
)

func TestScopesFlagSplitsAndPreservesValues(t *testing.T) {
    var scopes scopesFlag
    if err := scopes.Set("offline_access, docs:doc:readonly"); err != nil { t.Fatal(err) }
    if len(scopes) != 2 || scopes[0] != "offline_access" || scopes[1] != "docs:doc:readonly" { t.Fatalf("scopes = %#v", scopes) }
}

func TestDomainsFlagSplitsAndPreservesValues(t *testing.T) {
    var domains domainsFlag
    if err := domains.Set("calendar, task"); err != nil { t.Fatal(err) }
    if len(domains) != 2 || domains[0] != "calendar" || domains[1] != "task" { t.Fatalf("domains = %#v", domains) }
}

func TestMergeScopesDeduplicates(t *testing.T) {
    got := mergeScopes([]string{"calendar:calendar:read", "docs:doc:readonly"}, []string{"docs:doc:readonly", "drive:drive:readonly"})
    want := []string{"calendar:calendar:read", "docs:doc:readonly", "drive:drive:readonly"}
    if len(got) != len(want) { t.Fatalf("mergeScopes = %#v, want %#v", got, want) }
    for i := range want { if got[i] != want[i] { t.Fatalf("mergeScopes = %#v, want %#v", got, want) } }
}

func TestScopesForDomainsIncludesNativeCalendarScopes(t *testing.T) {
    scopes, err := scopesForDomains([]string{"calendar"})
    if err != nil { t.Fatal(err) }
    if len(scopes) == 0 { t.Fatal("calendar domain returned no scopes") }
}

func TestLoginRequiresScopeOrDomain(t *testing.T) {
    for _, args := range [][]string{
        nil,
        {"login"},
        {"authorize"},
        {"login", "--scope", ""},
        {"login", "--scope", " , ; "},
    } {
        if got := run(args); got != 2 { t.Errorf("run(%q) = %d, want 2", args, got) }
    }
}

func TestLoginRequestsForcedDeviceAuthorization(t *testing.T) {
    manager := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
        if r.Method == http.MethodGet && r.URL.Path == "/internal/shell/user" {
            if r.Header.Get("Authorization") != "Bearer shell-credential" {
                t.Error("missing Shell credential for identity verification")
            }
            _, _ = io.WriteString(w, `{"user_id":"employee"}`)
            return
        }
        if r.Method != http.MethodPost || r.URL.Path != "/v1/authorization/start" {
            t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
        }
        var request struct {
            Force  bool     `json:"force"`
            UserID string   `json:"user_id"`
            Scopes []string `json:"scopes"`
        }
        if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
            t.Error(err)
            http.Error(w, "invalid request", http.StatusBadRequest)
            return
        }
        if !request.Force || request.UserID != "employee" || len(request.Scopes) != 1 || request.Scopes[0] != "docs:doc:readonly" {
            t.Errorf("unexpected authorization request: %+v", request)
        }
        _, _ = io.WriteString(w, `{"status":"pending","authorization_url":"https://feishu.cn/device"}`)
    }))
    defer manager.Close()
    t.Setenv("SHELL_USER_ID", "employee")
    t.Setenv("SHELL_USER_JWT", "shell-credential")
    t.Setenv("XPEECH_BACKEND_URL", manager.URL)
    t.Setenv(tokenManagerURLEnv, manager.URL)

    if code := run([]string{"login", "--scope", "docs:doc:readonly"}); code != 0 {
        t.Fatalf("login exited with code %d", code)
    }
}

func TestStatusRejectsOverriddenShellUserID(t *testing.T) {
    backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
        if r.URL.Path != "/internal/shell/user" {
            t.Errorf("unexpected manager request: %s", r.URL.Path)
        }
        _, _ = io.WriteString(w, `{"user_id":"employee"}`)
    }))
    defer backend.Close()
    t.Setenv("SHELL_USER_ID", "another-employee")
    t.Setenv("SHELL_USER_JWT", "shell-credential")
    t.Setenv("XPEECH_BACKEND_URL", backend.URL)
    t.Setenv(tokenManagerURLEnv, backend.URL)

    if code := run([]string{"status"}); code != 1 {
        t.Fatalf("status exited with code %d, want 1", code)
    }
}
