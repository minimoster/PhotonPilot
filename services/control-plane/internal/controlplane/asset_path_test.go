package controlplane

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/minimoster/photonpilot/services/control-plane/internal/poweraudit"
)

func createSymlinkOrSkip(t *testing.T, target, link string) {
	t.Helper()
	if err := os.Symlink(target, link); err != nil {
		if runtime.GOOS == "windows" {
			t.Skipf("symlink creation unavailable on Windows without developer mode/elevation: %v", err)
		}
		t.Fatalf("create symlink %s -> %s: %v", link, target, err)
	}
}

func TestPathWithinDirAndAssetIDValidation(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "assets")
	otherDir := t.TempDir()

	pathCases := []struct {
		name   string
		root   string
		target string
		want   bool
	}{
		{"valid_child", root, filepath.Join(root, "asset_123"), true},
		{"valid_dotdot_prefixed_name", root, filepath.Join(root, "..ok"), true},
		{"sibling_prefix_bypass", root, filepath.Join(base, "assets-outside", "secret.txt"), false},
		{"parent_dotdot_traversal", root, filepath.Join(root, "..", "state.json"), false},
		{"sibling_via_dotdot", root, filepath.Join(root, "..", "assets-outside", "secret.txt"), false},
		{"root_itself", root, root, false},
		{"root_dot", root, filepath.Join(root, "."), false},
		{"outside_absolute_dir", root, filepath.Join(otherDir, "secret.txt"), false},
		{"empty_root", "", filepath.Join(root, "asset_123"), false},
		{"empty_target", root, "", false},
	}
	if runtime.GOOS == "windows" {
		otherDrive := `D:\`
		if strings.HasPrefix(strings.ToUpper(root), `D:\`) {
			otherDrive = `C:\`
		}
		pathCases = append(pathCases,
			struct {
				name   string
				root   string
				target string
				want   bool
			}{"cross_volume_windows", root, otherDrive + `outside\secret.txt`, false},
			struct {
				name   string
				root   string
				target string
				want   bool
			}{"unc_path_windows", root, `\\server\share\secret.txt`, false},
		)
	} else {
		pathCases = append(pathCases, struct {
			name   string
			root   string
			target string
			want   bool
		}{"unix_root_escape", root, "/etc/passwd", false})
	}
	for _, tc := range pathCases {
		t.Run("pathWithinDir/"+tc.name, func(t *testing.T) {
			if got := pathWithinDir(tc.root, tc.target); got != tc.want {
				t.Fatalf("pathWithinDir(%q, %q) = %v, want %v", tc.root, tc.target, got, tc.want)
			}
		})
	}

	idCases := []struct {
		name string
		id   string
		want bool
	}{
		{"generated_id", "asset_0123456789abcdef0123456789abcdef", true},
		{"short_id", "m", true},
		{"empty", "", false},
		{"dot", ".", false},
		{"dotdot", "..", false},
		{"sibling_slash", "../assets-outside/secret.txt", false},
		{"sibling_backslash", `..\assets-outside\secret.txt`, false},
		{"nested_slash", "nested/secret.txt", false},
		{"nested_backslash", `nested\secret.txt`, false},
		{"unix_abs", "/etc/passwd", false},
		{"windows_abs", `C:\outside\secret.txt`, false},
		{"windows_drive_rel", `D:secret.txt`, false},
		{"windows_ads", "asset_1:stream", false},
		{"nul_byte", "asset_\x00evil", false},
	}
	for _, tc := range idCases {
		t.Run("validAssetFileID/"+tc.name, func(t *testing.T) {
			if got := validAssetFileID(tc.id); got != tc.want {
				t.Fatalf("validAssetFileID(%q) = %v, want %v", tc.id, got, tc.want)
			}
		})
	}
}

func TestAssetDownloadRejectsPathEscape(t *testing.T) {
	f := newFixture(t, nil)

	// Confirm normal upload and download keep working.
	normal := f.upload("normal.txt", "normal-asset-bytes")
	code, body := f.do("GET", "/api/assets/"+normal.ID+"/content", nil, testUserToken)
	if code != 200 || string(body) != "normal-asset-bytes" {
		t.Fatalf("normal asset download failed: %d %s", code, body)
	}

	// Prepare sibling-prefix directory (<DataDir>/assets-outside), parent file, nested file, and external absolute file.
	outsideSiblingDir := filepath.Join(f.api.Config.DataDir, "assets-outside")
	if err := os.MkdirAll(outsideSiblingDir, 0700); err != nil {
		t.Fatal(err)
	}
	siblingSecret := []byte("outside-sibling-secret")
	if err := os.WriteFile(filepath.Join(outsideSiblingDir, "secret.txt"), siblingSecret, 0600); err != nil {
		t.Fatal(err)
	}
	parentSecret := []byte("outside-parent-secret")
	if err := os.WriteFile(filepath.Join(f.api.Config.DataDir, "parent-secret.txt"), parentSecret, 0600); err != nil {
		t.Fatal(err)
	}
	nestedDir := filepath.Join(f.api.Config.DataDir, "assets", "nested")
	if err := os.MkdirAll(nestedDir, 0700); err != nil {
		t.Fatal(err)
	}
	nestedSecret := []byte("nested-dir-secret")
	if err := os.WriteFile(filepath.Join(nestedDir, "secret.txt"), nestedSecret, 0600); err != nil {
		t.Fatal(err)
	}
	absDir := t.TempDir()
	absSecretPath := filepath.Join(absDir, "abs-secret.txt")
	if err := os.WriteFile(absSecretPath, []byte("outside-abs-secret"), 0600); err != nil {
		t.Fatal(err)
	}
	outsideCSV := poweraudit.Example("mmi")
	if err := os.WriteFile(filepath.Join(outsideSiblingDir, "secret.csv"), outsideCSV, 0600); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		key     string
		assetID string
		name    string
		kind    string
		size    int64
		sha256  string
	}{
		{
			key:     "escape_sibling_slash",
			assetID: "../assets-outside/secret.txt",
			name:    "secret.txt",
			kind:    "txt",
			size:    int64(len(siblingSecret)),
			sha256:  poweraudit.Digest(siblingSecret),
		},
		{
			key:     "escape_sibling_backslash",
			assetID: `..\assets-outside\secret.txt`,
			name:    "secret.txt",
			kind:    "txt",
			size:    int64(len(siblingSecret)),
			sha256:  poweraudit.Digest(siblingSecret),
		},
		{
			key:     "escape_parent_dotdot",
			assetID: "../parent-secret.txt",
			name:    "parent-secret.txt",
			kind:    "txt",
			size:    int64(len(parentSecret)),
			sha256:  poweraudit.Digest(parentSecret),
		},
		{
			key:     "escape_state_json",
			assetID: "../state.json",
			name:    "state.json",
			kind:    "json",
		},
		{
			key:     "escape_abs_path",
			assetID: absSecretPath,
			name:    "abs-secret.txt",
			kind:    "txt",
		},
		{
			key:     "escape_dot_dir",
			assetID: ".",
			name:    "dot.txt",
			kind:    "txt",
		},
		{
			key:     "escape_nested_path",
			assetID: "nested/secret.txt",
			name:    "secret.txt",
			kind:    "txt",
		},
		{
			key:     "escape_sibling_csv",
			assetID: "../assets-outside/secret.csv",
			name:    "secret.csv",
			kind:    "csv",
			size:    int64(len(outsideCSV)),
			sha256:  poweraudit.Digest(outsideCSV),
		},
	}

	if err := f.api.Store.Update(func(s *State) error {
		for _, tc := range cases {
			s.Assets[tc.key] = Asset{
				ID:        tc.assetID,
				ProjectID: f.project.ID,
				Name:      tc.name,
				Kind:      tc.kind,
				Size:      tc.size,
				SHA256:    tc.sha256,
				CreatedAt: time.Now().UTC(),
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}

	for _, tc := range cases {
		t.Run("download/"+tc.key, func(t *testing.T) {
			code, body := f.do("GET", "/api/assets/"+tc.key+"/content", nil, testUserToken)
			if code != 404 {
				t.Fatalf("asset %s (%q) returned %d body=%q, want 404", tc.key, tc.assetID, code, string(body))
			}
			if strings.Contains(string(body), "secret") {
				t.Fatalf("leaked secret in response body: %q", string(body))
			}
		})
	}

	t.Run("power_audit/escape_sibling_csv", func(t *testing.T) {
		code, body := f.do("GET", "/api/assets/escape_sibling_csv/power-audit", nil, testUserToken)
		if code != 404 {
			t.Fatalf("power-audit for escaped CSV returned %d body=%s, want 404", code, string(body))
		}
	})

	t.Run("worker_source/escape_sibling", func(t *testing.T) {
		normalSrc := f.upload("legit.fsp", "legit-fsp")
		run := f.run(normalSrc.ID, "lumerical")
		f.register("worker-escape", "lumerical")
		_, lease := f.claim("worker-escape", "lumerical")
		if err := f.api.Store.Update(func(s *State) error {
			r := s.Runs[run.ID]
			r.SourceAssetID = "escape_sibling_slash"
			s.Runs[run.ID] = r
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		req, _ := http.NewRequest("GET", f.server.URL+"/api/worker/runs/"+run.ID+"/source", nil)
		req.Header.Set("Authorization", "Bearer "+testWorkerToken)
		req.Header.Set("X-Worker-Id", "worker-escape")
		req.Header.Set("X-Lease-Id", f.leaseID(lease))
		req.Header.Set("X-Lease-Token", lease)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != 404 {
			t.Fatalf("worker source escape returned %d body=%q, want 404", resp.StatusCode, string(raw))
		}
	})
}

func TestAssetSymlinkBoundary(t *testing.T) {
	t.Run("symlink_asset_file_escaping_root", func(t *testing.T) {
		f := newFixture(t, nil)
		outsideDir := filepath.Join(f.api.Config.DataDir, "assets-outside")
		if err := os.MkdirAll(outsideDir, 0700); err != nil {
			t.Fatal(err)
		}
		outsideFile := filepath.Join(outsideDir, "secret.txt")
		secret := []byte("symlink-escaped-secret")
		if err := os.WriteFile(outsideFile, secret, 0600); err != nil {
			t.Fatal(err)
		}
		outsideCSVPath := filepath.Join(outsideDir, "secret.csv")
		outsideCSV := poweraudit.Example("mmi")
		if err := os.WriteFile(outsideCSVPath, outsideCSV, 0600); err != nil {
			t.Fatal(err)
		}
		sourceDigest := strings.Repeat("a", 64)
		manifestRaw := []byte(fmt.Sprintf(`{"status":"ok","source_sha256":"%s","objects":[{"name":"body","type":"group"}]}`, sourceDigest))
		outsideManifestPath := filepath.Join(outsideDir, "manifest.json")
		if err := os.WriteFile(outsideManifestPath, manifestRaw, 0600); err != nil {
			t.Fatal(err)
		}

		linkFile := filepath.Join(f.api.Config.DataDir, "assets", "asset_symlink_txt")
		createSymlinkOrSkip(t, outsideFile, linkFile)
		linkCSV := filepath.Join(f.api.Config.DataDir, "assets", "asset_symlink_csv")
		createSymlinkOrSkip(t, outsideCSVPath, linkCSV)
		linkManifest := filepath.Join(f.api.Config.DataDir, "assets", "asset_symlink_manifest")
		createSymlinkOrSkip(t, outsideManifestPath, linkManifest)

		manifestSum := sha256.Sum256(manifestRaw)
		if err := f.api.Store.Update(func(s *State) error {
			s.Assets["asset_symlink_txt"] = Asset{
				ID: "asset_symlink_txt", ProjectID: f.project.ID, Name: "secret.txt", Kind: "txt",
				Size: int64(len(secret)), SHA256: poweraudit.Digest(secret), CreatedAt: time.Now().UTC(),
			}
			s.Assets["asset_symlink_csv"] = Asset{
				ID: "asset_symlink_csv", ProjectID: f.project.ID, Name: "secret.csv", Kind: "csv",
				Size: int64(len(outsideCSV)), SHA256: poweraudit.Digest(outsideCSV), CreatedAt: time.Now().UTC(),
			}
			s.Assets["src"] = Asset{
				ID: "src", ProjectID: f.project.ID, Name: "src.fsp", Kind: "fsp",
				SHA256: sourceDigest, CreatedAt: time.Now().UTC(),
			}
			s.Assets["asset_symlink_manifest"] = Asset{
				ID: "asset_symlink_manifest", ProjectID: f.project.ID, Name: "project_manifest.json", Kind: "json",
				Size: int64(len(manifestRaw)), SHA256: hex.EncodeToString(manifestSum[:]), CreatedAt: time.Now().UTC(),
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}

		code, body := f.do("GET", "/api/assets/asset_symlink_txt/content", nil, testUserToken)
		if code != 404 {
			t.Fatalf("symlink download returned %d body=%q, want 404", code, string(body))
		}
		code, body = f.do("GET", "/api/assets/asset_symlink_csv/power-audit", nil, testUserToken)
		if code != 404 {
			t.Fatalf("symlink power-audit returned %d body=%s, want 404", code, string(body))
		}
		if inv := f.api.planningManifest(f.api.Store.Snapshot(), Run{ProjectID: f.project.ID, SourceAssetID: "src"}); inv != nil {
			t.Fatalf("symlink planningManifest leaked inventory: %+v", inv)
		}
	})

	t.Run("symlink_assets_root_escaping_datadir", func(t *testing.T) {
		f := newFixture(t, nil)
		outsideDir := filepath.Join(filepath.Dir(f.api.Config.DataDir), "assets-outside-"+filepath.Base(f.api.Config.DataDir))
		if err := os.MkdirAll(outsideDir, 0700); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = os.RemoveAll(outsideDir) })
		if err := os.WriteFile(filepath.Join(outsideDir, "secret.txt"), []byte("root-symlink-secret"), 0600); err != nil {
			t.Fatal(err)
		}

		assetsDir := filepath.Join(f.api.Config.DataDir, "assets")
		if err := os.RemoveAll(assetsDir); err != nil {
			t.Fatal(err)
		}
		createSymlinkOrSkip(t, outsideDir, assetsDir)

		if err := f.api.Store.Update(func(s *State) error {
			s.Assets["secret.txt"] = Asset{
				ID: "secret.txt", ProjectID: f.project.ID, Name: "secret.txt", Kind: "txt", CreatedAt: time.Now().UTC(),
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}

		code, body := f.do("GET", "/api/assets/secret.txt/content", nil, testUserToken)
		if code != 404 {
			t.Fatalf("symlinked assets root download returned %d body=%q, want 404", code, string(body))
		}

		var buf bytes.Buffer
		mw := multipart.NewWriter(&buf)
		part, _ := mw.CreateFormFile("file", "upload.txt")
		_, _ = part.Write([]byte("should-not-write-outside"))
		_ = mw.Close()
		req, _ := http.NewRequest("POST", f.server.URL+"/api/projects/"+f.project.ID+"/assets", &buf)
		req.Header.Set("Authorization", "Bearer "+testUserToken)
		req.Header.Set("Content-Type", mw.FormDataContentType())
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode == 201 {
			t.Fatalf("upload into symlinked assets root succeeded (201), want failure")
		}
		entries, err := os.ReadDir(outsideDir)
		if err != nil {
			t.Fatal(err)
		}
		if len(entries) != 1 || entries[0].Name() != "secret.txt" {
			t.Fatalf("upload wrote files into outside directory: %+v", entries)
		}
	})
}
