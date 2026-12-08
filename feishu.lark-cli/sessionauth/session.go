package sessionauth

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

// Resolve verifies the Shell JWT with the backend and returns its user ID.
func Resolve(ctx context.Context) (string, error) {
	userID := os.Getenv("SHELL_USER_ID")
	token := os.Getenv("SHELL_USER_JWT")
	if userID == "" || token == "" {
		return "", fmt.Errorf("managed session requires SHELL_USER_ID and SHELL_USER_JWT")
	}
	endpoint := strings.TrimRight(strings.TrimSpace(os.Getenv("XPEECH_BACKEND_URL")), "/")
	if endpoint == "" {
		return "", fmt.Errorf("XPEECH_BACKEND_URL must be configured")
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint+"/internal/shell/user", nil)
	if err != nil {
		return "", fmt.Errorf("invalid Xpeech backend URL")
	}
	request.Header.Set("Authorization", "Bearer "+token)
	client := &http.Client{
		Timeout: 10 * time.Second,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
	response, err := client.Do(request)
	if err != nil {
		return "", fmt.Errorf("Xpeech backend unavailable for Shell identity verification: %w", err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return "", fmt.Errorf("Xpeech backend rejected Shell identity (HTTP %d)", response.StatusCode)
	}
	var body struct {
		UserID string `json:"user_id"`
	}
	if err := json.NewDecoder(io.LimitReader(response.Body, 1<<20)).Decode(&body); err != nil {
		return "", fmt.Errorf("invalid Shell identity response: %w", err)
	}
	if body.UserID != userID {
		return "", fmt.Errorf("verified Shell identity does not match SHELL_USER_ID")
	}
	return body.UserID, nil
}
