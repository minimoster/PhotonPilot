//go:build unix

package controlplane

import (
	"os"
	"syscall"
)

const assetOpenReadFlags = os.O_RDONLY | syscall.O_NONBLOCK
