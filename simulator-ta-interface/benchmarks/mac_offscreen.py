"""Keep GLFW's display probe from waiting for a nonexistent desktop."""
import ctypes as c


def prepare():
    appkit = c.CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")
    ptr = c.c_void_p
    appkit.objc_getClass.restype = appkit.sel_registerName.restype = ptr
    sel = appkit.sel_registerName
    send = c.CFUNCTYPE(ptr, ptr, ptr)(("objc_msgSend", appkit))
    screens = send(appkit.objc_getClass(b"NSScreen"), sel(b"screens"))
    if send(screens, sel(b"count")):
        return
    app = send(appkit.objc_getClass(b"NSApplication"), sel(b"sharedApplication"))
    schedule = c.CFUNCTYPE(None, ptr, ptr, ptr, ptr, c.c_double)(("objc_msgSend", appkit))
    schedule(app, sel(b"performSelector:withObject:afterDelay:"), sel(b"stop:"), None, 0.01)
