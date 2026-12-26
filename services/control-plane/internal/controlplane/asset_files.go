package controlplane

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
)

var errAssetPathInvalid = errors.New("asset path escapes assets root")

// validAssetFileID enforces flat, single-segment local asset filenames.
func validAssetFileID(id string) bool {
	if id == "" || id == "." || id == ".." || strings.ContainsAny(id, "/\\:\x00") {
		return false
	}
	return filepath.IsLocal(id) && filepath.Base(id) == id
}

// pathWithinDir checks that targetPath is strictly inside rootDir without relying on string prefixes.
func pathWithinDir(rootDir, targetPath string) bool {
	if rootDir == "" || targetPath == "" {
		return false
	}
	absRoot, err := filepath.Abs(rootDir)
	if err != nil {
		return false
	}
	absTarget, err := filepath.Abs(targetPath)
	if err != nil {
		return false
	}
	rel, err := filepath.Rel(absRoot, absTarget)
	if err != nil {
		return false
	}
	return rel != "." && filepath.IsLocal(rel)
}

func (a *API) openAssetsRoot() (*os.Root, string, error) {
	if a.Config.DataDir == "" {
		return nil, "", errAssetPathInvalid
	}
	absDataDir, err := filepath.Abs(a.Config.DataDir)
	if err != nil {
		return nil, "", err
	}
	realDataDir, err := filepath.EvalSymlinks(absDataDir)
	if err != nil {
		return nil, "", err
	}
	assetsDir := filepath.Join(realDataDir, "assets")
	info, err := os.Lstat(assetsDir)
	if err != nil {
		return nil, "", err
	}
	if info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
		return nil, "", errAssetPathInvalid
	}
	realAssetsDir, err := filepath.EvalSymlinks(assetsDir)
	if err != nil {
		return nil, "", err
	}
	rel, err := filepath.Rel(realDataDir, realAssetsDir)
	if err != nil || !pathWithinDir(realDataDir, realAssetsDir) || !strings.EqualFold(rel, "assets") {
		return nil, "", errAssetPathInvalid
	}
	root, err := os.OpenRoot(realAssetsDir)
	if err != nil {
		return nil, "", err
	}
	return root, realAssetsDir, nil
}

func (a *API) openAssetFile(id string) (*os.File, os.FileInfo, error) {
	if !validAssetFileID(id) {
		return nil, nil, errAssetPathInvalid
	}
	root, realAssetsDir, err := a.openAssetsRoot()
	if err != nil {
		return nil, nil, err
	}
	defer root.Close()
	candidate := filepath.Join(realAssetsDir, id)
	if !pathWithinDir(realAssetsDir, candidate) {
		return nil, nil, errAssetPathInvalid
	}
	resolved, err := filepath.EvalSymlinks(candidate)
	if err != nil {
		return nil, nil, err
	}
	if !pathWithinDir(realAssetsDir, resolved) {
		return nil, nil, errAssetPathInvalid
	}
	f, err := root.OpenFile(id, assetOpenReadFlags, 0)
	if err != nil {
		return nil, nil, err
	}
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() {
		_ = f.Close()
		if err != nil {
			return nil, nil, err
		}
		return nil, nil, errAssetPathInvalid
	}
	return f, info, nil
}
