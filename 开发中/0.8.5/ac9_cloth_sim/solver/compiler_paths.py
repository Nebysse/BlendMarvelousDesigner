# SPDX-License-Identifier: GPL-3.0-or-later
"""Windows ASCII aliases for the OpenCL driver."""
import contextlib
import functools
import hashlib
import inspect
import os
import sys
import tempfile
import threading
import types

MARK = 'AC9: compiler path not ASCII: '      # followed by one of KINDS
KINDS = ('runtime', 'temp', 'cache', 'contract')
DEVICE_PREFIX = 'AC9P_'
_BS = chr(92)                                 # a backslash
DEVICE_ROOT = _BS * 2 + '.' + _BS             # the device form NVRTC opens (the long-path form failed)
LONG_PREFIX = _BS * 2 + '?' + _BS             # Warp's long-path prefix on its cache folder
NT_PREFIX = _BS + '??' + _BS                  # how QueryDosDeviceW shows a folder target

_marked = set()


def _mark(kind):
    """One line per kind and process, read by core/gpu_failure.py."""
    if kind in _marked:
        return
    _marked.add(kind)
    print(MARK + kind, flush=True)


def _plain(path):
    r"""The path without Warp's long-path prefix \\?\ (a device name cannot point at a prefixed path)."""
    return path[4:] if path.startswith(LONG_PREFIX) else path


def _kernel32():
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.DefineDosDeviceW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR]
    k.DefineDosDeviceW.restype = wintypes.BOOL
    k.QueryDosDeviceW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    k.QueryDosDeviceW.restype = wintypes.DWORD
    return k, ctypes


def _device_target(k, ctypes, name):
    r"""What the session's device name points at ('\??\C:\...' for a folder), or None."""
    buf = ctypes.create_unicode_buffer(32768)
    n = k.QueryDosDeviceW(name, buf, len(buf))
    return buf.value if n else None


def _device_alias(path):
    r"""\\.\AC9P_<hash> for the existing folder `path`, defined for this logon session when it is not yet, or None."""
    if sys.platform != 'win32':
        return None
    target = os.path.normpath(_plain(path))
    if not os.path.isdir(target):
        return None
    name = DEVICE_PREFIX + hashlib.sha256(os.path.normcase(target).encode('utf-8')).hexdigest()[:16]
    k, ctypes = _kernel32()
    want = NT_PREFIX + target
    have = _device_target(k, ctypes, name)
    if have is None:
        if not k.DefineDosDeviceW(0x8, name, target):         # DDD_NO_BROADCAST_SYSTEM
            return None
        have = _device_target(k, ctypes, name)
    if have is None or os.path.normcase(have) != os.path.normcase(want):
        return None                       # a name of this session that points elsewhere: not ours to change
    alias = DEVICE_ROOT + name
    try:
        return alias if os.path.samefile(alias, target) else None
    except OSError:
        return None


def _short_path_name(path):
    """Windows' short (8.3) name of an existing path, or None."""
    if sys.platform != 'win32':
        return None
    from ctypes import wintypes
    k, ctypes = _kernel32()          # our own instance: Warp's appdirs calls the shared windll.kernel32 one
    get = k.GetShortPathNameW
    get.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    get.restype = wintypes.DWORD
    size = get(path, None, 0)
    if not size:
        return None
    buf = ctypes.create_unicode_buffer(size)
    n = get(path, buf, size)
    return buf.value if 0 < n < size else None


def ascii_alias(path, makers=None):
    """An ASCII spelling of the existing folder `path`: the path itself when it is ASCII, else its session device
    name, else its short name. When none is ASCII (not Windows, the name cannot be defined, no short name) the path
    comes back unchanged. `makers` stands in for the two in the tests."""
    if not path or path.isascii():
        return path
    for make in (makers if makers is not None else (_device_alias, _short_path_name)):
        try:
            s = make(path)
        except (OSError, AttributeError, ValueError):
            s = None
        if s and s.isascii():
            return s
    return path


