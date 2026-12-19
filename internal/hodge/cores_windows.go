package hodge

import (
	"syscall"
	"unsafe"
)

// physicalCores counts the processor cores Windows reports
// (GetLogicalProcessorInformation, RelationProcessorCore). 0 means unknown.
func physicalCores() int {
	proc := syscall.NewLazyDLL("kernel32.dll").NewProc("GetLogicalProcessorInformation")
	if proc.Find() != nil {
		return 0
	}
	// SYSTEM_LOGICAL_PROCESSOR_INFORMATION: mask (pointer size), relationship
	// (4, padded to 8), a 16-byte union.
	const size = 32
	var n uint32
	proc.Call(0, uintptr(unsafe.Pointer(&n)))
	if n == 0 || n%size != 0 {
		return 0
	}
	buf := make([]byte, n)
	if r, _, _ := proc.Call(uintptr(unsafe.Pointer(&buf[0])), uintptr(unsafe.Pointer(&n))); r == 0 {
		return 0
	}
	cores := 0
	for off := 0; off+size <= int(n); off += size {
		if *(*uint32)(unsafe.Pointer(&buf[off+8])) == 0 { // RelationProcessorCore
			cores++
		}
	}
	return cores
}
