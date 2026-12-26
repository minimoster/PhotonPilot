//go:build !unix

package controlplane

import "os"

const assetOpenReadFlags = os.O_RDONLY
