"""Opt-in, request-scoped local evidence capture for Mission 14.34B.

Capture is disabled unless configured by the operator. It never sends data to a
network service and writes append-only JSONL records under the current user's
LOCALAPPDATA tree. The token protects capture activation; it is never logged.
"""
from __future__ import annotations

import hmac
import json
import os
from pathlib import Path
import re
import stat
import struct
import threading
import base64
import ctypes
import math
import hashlib
from ctypes import wintypes
from typing import Any


REQUEST_ID = re.compile(r"^[0-9a-f-]{1,128}$", re.I)
DOCUMENT_ID = re.compile(r"^[0-9a-f]{20}$")
TOKEN_MIN_LENGTH = 32
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_SE_DACL_PROTECTED = 0x1000
_FULL_CONTROL_MASK = 0x001F01FF
_ACE_ACCESS_ALLOWED = 0
_ACE_OBJECT_INHERIT = 0x01
_ACE_CONTAINER_INHERIT = 0x02
_ACE_NO_PROPAGATE = 0x04
_ACE_INHERIT_ONLY = 0x08
_ACE_INHERITED = 0x10
_FILE_ATTRIBUTE_DIRECTORY = 0x10
_FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
_FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
_FILE_SHARE_READ = 0x1
_FILE_SHARE_WRITE = 0x2
_FILE_SHARE_DELETE = 0x4
SAFE_AUDIT_KEYS = {
    "evidence_reason", "semantic_entailment_verified", "model_calls", "claim_verification",
    "model_name", "model_digest_pinned", "reason", "claim_verdict", "fallback_mode",
    "cancelled", "deterministic_preview_available", "ollama_metadata_calls",
    "pipeline_failure_reason", "response_disposition",
}


class CaptureError(ValueError):
    pass


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _assert_contained_path(root: Path, local_app_data: Path, *, must_exist: bool) -> None:
    """Reject profile escapes and reparse components without resolving through them."""
    local = Path(os.path.abspath(os.fspath(local_app_data)))
    target = Path(os.path.abspath(os.fspath(root)))
    try:
        common = os.path.commonpath((os.path.normcase(str(local)), os.path.normcase(str(target))))
    except ValueError as exc:
        raise CaptureError("Capture output must remain under LOCALAPPDATA.") from exc
    if common != os.path.normcase(str(local)) or os.path.normcase(str(target)) == os.path.normcase(str(local)):
        raise CaptureError("Capture output must remain below LOCALAPPDATA.")

    components = list(reversed(target.parents)) + [target]
    for component in components:
        try:
            info = os.lstat(component)
        except FileNotFoundError as exc:
            if must_exist:
                raise CaptureError("Capture storage path is missing; provision it before capture.") from exc
            continue
        except OSError as exc:
            raise CaptureError("Capture storage path cannot be inspected safely.") from exc
        attributes = getattr(info, "st_file_attributes", 0)
        if stat.S_ISLNK(info.st_mode) or attributes & _FILE_ATTRIBUTE_REPARSE_POINT:
            raise CaptureError("Capture storage path contains a symlink or reparse point.")


def _sid_string(sid_pointer) -> str:
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    text = wintypes.LPWSTR()
    convert = advapi32.ConvertSidToStringSidW
    convert.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR)]
    convert.restype = wintypes.BOOL
    if not convert(sid_pointer, ctypes.byref(text)):
        raise CaptureError("Windows SID conversion failed.")
    try:
        return text.value
    finally:
        kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
        kernel32.LocalFree.restype = wintypes.HLOCAL
        kernel32.LocalFree(text)


def _current_user_sid() -> str:
    """Read the current process token SID using Windows token APIs."""
    if os.name != "nt":
        raise CaptureError("Capture ACL verification requires Windows.")
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                             wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), 0x0008, ctypes.byref(token)):
        raise CaptureError("Current Windows user SID could not be read.")
    try:
        needed = wintypes.DWORD()
        advapi32.GetTokenInformation(token, 1, None, 0, ctypes.byref(needed))
        if not needed.value:
            raise CaptureError("Current Windows user SID could not be read.")
        buffer = ctypes.create_string_buffer(needed.value)
        if not advapi32.GetTokenInformation(token, 1, buffer, needed, ctypes.byref(needed)):
            raise CaptureError("Current Windows user SID could not be read.")
        sid_pointer = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_void_p))[0]
        return _sid_string(sid_pointer)
    finally:
        kernel32.CloseHandle(token)


def _decode_allowed_ace(ace_bytes: bytes) -> dict[str, Any]:
    """Decode a basic ACCESS_ALLOWED_ACE only after validating every byte bound."""
    if len(ace_bytes) < 4:
        raise CaptureError("Capture DACL contains a truncated ACE header.")
    ace_type, flags, ace_size = struct.unpack_from("<BBH", ace_bytes, 0)
    if ace_size != len(ace_bytes) or ace_size < 4:
        raise CaptureError("Capture DACL contains an invalid ACE size.")
    if ace_type != _ACE_ACCESS_ALLOWED:
        raise CaptureError("Capture DACL contains an unsupported ACE type.")
    # ACCESS_ALLOWED_ACE layout: 4-byte header, 4-byte mask, then a SID.
    if ace_size < 16:
        raise CaptureError("Capture allow ACE is shorter than its minimum structure size.")
    mask = struct.unpack_from("<I", ace_bytes, 4)[0]
    sid_bytes = ace_bytes[8:]
    if len(sid_bytes) < 8:
        raise CaptureError("Capture allow ACE SID header is truncated.")
    revision, subauthority_count = sid_bytes[0], sid_bytes[1]
    if revision != 1 or subauthority_count > 15:
        raise CaptureError("Capture allow ACE SID header is malformed.")
    sid_size = 8 + (subauthority_count * 4)
    if sid_size != len(sid_bytes):
        raise CaptureError("Capture allow ACE SID exceeds its validated ACE bounds.")
    sid_buffer = ctypes.create_string_buffer(sid_bytes)
    sid = _sid_string(ctypes.cast(sid_buffer, ctypes.c_void_p))
    return {"sid": sid, "allow": True, "mask": int(mask), "flags": int(flags)}


def _validate_acl_layout(acl_size: int, bytes_in_use: int, ace_offsets_and_sizes) -> None:
    """Reject malformed ACL and ACE ranges before any variable-length dereference."""
    if acl_size < 8 or bytes_in_use < 8 or bytes_in_use > acl_size:
        raise CaptureError("Capture DACL header or used-byte count is malformed.")
    cursor = 8
    for offset, ace_size in ace_offsets_and_sizes:
        if (offset != cursor or offset % 4 != 0 or ace_size < 4
                or ace_size % 4 != 0 or offset + ace_size > bytes_in_use):
            raise CaptureError("Capture DACL ACE range is malformed or out of bounds.")
        cursor += ace_size
    if cursor != bytes_in_use:
        raise CaptureError("Capture DACL used-byte count does not match its ACE layout.")


def _read_windows_descriptor(path: Path) -> dict[str, Any]:
    """Return owner, DACL control and every basic allow/deny ACE from a path."""
    if os.name != "nt":
        raise CaptureError("Capture ACL verification requires Windows.")
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    owner = ctypes.c_void_p()
    dacl = ctypes.c_void_p()
    descriptor = ctypes.c_void_p()
    get_info = advapi32.GetNamedSecurityInfoW
    get_info.argtypes = [wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD,
                         ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
                         ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
                         ctypes.POINTER(ctypes.c_void_p)]
    get_info.restype = wintypes.DWORD
    # SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION
    result = get_info(str(path), 1, 0x1 | 0x4, ctypes.byref(owner), None,
                      ctypes.byref(dacl), None, ctypes.byref(descriptor))
    if result != 0 or not descriptor.value:
        if descriptor.value:
            kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
            kernel32.LocalFree.restype = wintypes.HLOCAL
            kernel32.LocalFree(descriptor)
        raise CaptureError("Capture security descriptor could not be read.")
    try:
        control = wintypes.WORD()
        revision = wintypes.DWORD()
        get_control = advapi32.GetSecurityDescriptorControl
        get_control.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.WORD), ctypes.POINTER(wintypes.DWORD)]
        get_control.restype = wintypes.BOOL
        if not get_control(descriptor, ctypes.byref(control), ctypes.byref(revision)):
            raise CaptureError("Capture DACL protection state could not be read.")
        if not dacl.value:
            raise CaptureError("Capture object has a null DACL.")

        class AclSizeInfo(ctypes.Structure):
            _fields_ = [("AceCount", wintypes.DWORD), ("AclBytesInUse", wintypes.DWORD),
                        ("AclBytesFree", wintypes.DWORD)]

        size_info = AclSizeInfo()
        get_acl_info = advapi32.GetAclInformation
        get_acl_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD]
        get_acl_info.restype = wintypes.BOOL
        if not get_acl_info(dacl, ctypes.byref(size_info), ctypes.sizeof(size_info), 2):
            raise CaptureError("Capture DACL entries could not be enumerated.")
        acl_header = ctypes.string_at(dacl.value, 8)
        acl_revision, _sbz1, acl_size, header_ace_count, _sbz2 = struct.unpack("<BBHHH", acl_header)
        if acl_revision not in (2, 4) or header_ace_count != size_info.AceCount:
            raise CaptureError("Capture ACL revision or ACE count is malformed.")
        get_ace = advapi32.GetAce
        get_ace.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)]
        get_ace.restype = wintypes.BOOL
        aces = []
        ace_offsets_and_sizes = []
        pending_aces = []
        for index in range(size_info.AceCount):
            ace_pointer = ctypes.c_void_p()
            if not get_ace(dacl, index, ctypes.byref(ace_pointer)) or not ace_pointer.value:
                raise CaptureError("Capture DACL entry could not be read completely.")
            offset = int(ace_pointer.value) - int(dacl.value)
            if offset < 8 or offset + 4 > size_info.AclBytesInUse or offset + 4 > acl_size:
                raise CaptureError("Capture DACL returned an ACE pointer outside its bounds.")
            header_bytes = ctypes.string_at(ace_pointer.value, 4)
            ace_size = struct.unpack_from("<H", header_bytes, 2)[0]
            ace_offsets_and_sizes.append((offset, ace_size))
            pending_aces.append((ace_pointer.value, ace_size))
        _validate_acl_layout(int(acl_size), int(size_info.AclBytesInUse), ace_offsets_and_sizes)
        for ace_address, ace_size in pending_aces:
            ace_bytes = ctypes.string_at(ace_address, ace_size)
            aces.append(_decode_allowed_ace(ace_bytes))
        return {"owner_sid": _sid_string(owner), "dacl_protected": bool(control.value & _SE_DACL_PROTECTED),
                "aces": aces}
    finally:
        kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
        kernel32.LocalFree.restype = wintypes.HLOCAL
        kernel32.LocalFree(descriptor)


class _FileTime(ctypes.Structure):
    _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]


class _ByHandleFileInformation(ctypes.Structure):
    _fields_ = [("attributes", wintypes.DWORD), ("creation", _FileTime),
                ("access", _FileTime), ("write", _FileTime), ("volume", wintypes.DWORD),
                ("size_high", wintypes.DWORD), ("size_low", wintypes.DWORD),
                ("links", wintypes.DWORD), ("index_high", wintypes.DWORD),
                ("index_low", wintypes.DWORD)]


def _query_handle_identity(raw_handle, *, directory: bool) -> dict[str, int]:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    info = _ByHandleFileInformation()
    query = kernel32.GetFileInformationByHandle
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ByHandleFileInformation)]
    query.restype = wintypes.BOOL
    if not query(raw_handle, ctypes.byref(info)):
        raise CaptureError("Capture filesystem object identity could not be queried.")
    attributes = int(info.attributes)
    if attributes & _FILE_ATTRIBUTE_REPARSE_POINT:
        raise CaptureError("Capture filesystem object is a reparse point.")
    if bool(attributes & _FILE_ATTRIBUTE_DIRECTORY) != directory:
        raise CaptureError("Capture filesystem object has the wrong type.")
    return {"volume": int(info.volume), "index": (int(info.index_high) << 32) | int(info.index_low),
            "links": int(info.links), "size": (int(info.size_high) << 32) | int(info.size_low),
            "attributes": attributes, "creation": (int(info.creation.high) << 32) | int(info.creation.low),
            "write": (int(info.write.high) << 32) | int(info.write.low)}


def _create_file_handle(path: Path, *, directory: bool, pin_directory: bool = False):
    if os.name != "nt":
        raise CaptureError("Capture identity verification requires Windows.")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel32.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    share = _FILE_SHARE_READ | _FILE_SHARE_WRITE
    if not pin_directory:
        share |= _FILE_SHARE_DELETE
    flags = _FILE_FLAG_OPEN_REPARSE_POINT
    if directory:
        flags |= _FILE_FLAG_BACKUP_SEMANTICS
    # FILE_READ_ATTRIBUTES, OPEN_EXISTING. A pinned directory handle deliberately
    # omits FILE_SHARE_DELETE so the directory itself cannot be renamed/replaced
    # while this capture session holds the handle.
    raw_handle = create(str(path), 0x80, share, None, 3, flags, None)
    invalid = ctypes.c_void_p(-1).value
    if raw_handle in (None, invalid):
        raise CaptureError("Capture filesystem object could not be opened safely.")
    return raw_handle


def _close_native_handle(raw_handle) -> None:
    if raw_handle is None:
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    if not kernel32.CloseHandle(raw_handle):
        raise CaptureError("Capture filesystem handle could not be closed.")


def _file_identity_from_handle(handle) -> dict[str, int]:
    if os.name != "nt":
        raise CaptureError("Capture file identity verification requires Windows.")
    import msvcrt
    return _query_handle_identity(wintypes.HANDLE(msvcrt.get_osfhandle(handle.fileno())), directory=False)


def _file_identity_from_path(path: Path) -> dict[str, int]:
    raw_handle = _create_file_handle(path, directory=False)
    try:
        return _query_handle_identity(raw_handle, directory=False)
    finally:
        _close_native_handle(raw_handle)


def _open_capture_directory_handle(path: Path):
    raw_handle = _create_file_handle(path, directory=True, pin_directory=True)
    try:
        identity = _query_handle_identity(raw_handle, directory=True)
        return raw_handle, identity
    except BaseException:
        try:
            _close_native_handle(raw_handle)
        except Exception:
            pass
        raise


def _directory_identity_from_path(path: Path) -> dict[str, int]:
    raw_handle = _create_file_handle(path, directory=True)
    try:
        return _query_handle_identity(raw_handle, directory=True)
    finally:
        _close_native_handle(raw_handle)


def _same_file_object(left: dict[str, int], right: dict[str, int]) -> bool:
    return left.get("volume") == right.get("volume") and left.get("index") == right.get("index")


def _assert_descriptor_policy(descriptor: dict[str, Any], *, user_sid: str, is_directory: bool) -> None:
    aces = descriptor.get("aces")
    if descriptor.get("owner_sid", "").casefold() != user_sid.casefold():
        raise CaptureError("Capture object owner does not match the intended operator.")
    if not isinstance(aces, list) or len(aces) != 1:
        raise CaptureError("Capture object DACL contains missing or unexpected ACEs.")
    ace = aces[0]
    if not ace.get("allow") or ace.get("sid", "").casefold() != user_sid.casefold() or ace.get("mask") != _FULL_CONTROL_MASK:
        raise CaptureError("Capture object DACL does not grant only operator FullControl.")
    flags = ace.get("flags", 0)
    if is_directory:
        required = _ACE_OBJECT_INHERIT | _ACE_CONTAINER_INHERIT
        if descriptor.get("dacl_protected") is not True or flags != required:
            raise CaptureError("Capture directory DACL protection or inheritance is noncompliant.")
    else:
        allowed_flags = _ACE_INHERITED | _ACE_OBJECT_INHERIT | _ACE_CONTAINER_INHERIT
        if (descriptor.get("dacl_protected") is not False or not flags & _ACE_INHERITED
                or flags & (_ACE_NO_PROPAGATE | _ACE_INHERIT_ONLY) or flags & ~allowed_flags):
            raise CaptureError("Capture file must inherit its approved, unprotected DACL.")


def _verify_capture_directory(root: Path, local_app_data: Path, *, directory_handle=None,
                              expected_identity=None) -> str:
    _assert_contained_path(root, local_app_data, must_exist=True)
    try:
        info = os.lstat(root)
    except OSError as exc:
        raise CaptureError("Capture directory is missing or inaccessible.") from exc
    if (not stat.S_ISDIR(info.st_mode) or
            getattr(info, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT):
        raise CaptureError("Capture root is not a directory.")
    own_handle = directory_handle is None
    if own_handle:
        directory_handle, opened_identity = _open_capture_directory_handle(root)
    else:
        opened_identity = _query_handle_identity(directory_handle, directory=True)
    try:
        path_before = _directory_identity_from_path(root)
        if (not _same_file_object(path_before, opened_identity) or
                (expected_identity is not None and
                 not _same_file_object(opened_identity, expected_identity))):
            raise CaptureError("Capture directory identity changed or was replaced.")
        user_sid = _current_user_sid()
        _assert_descriptor_policy(_read_windows_descriptor(root), user_sid=user_sid, is_directory=True)
        path_after = _directory_identity_from_path(root)
        handle_after = _query_handle_identity(directory_handle, directory=True)
        if (not _same_file_object(path_after, opened_identity) or
                not _same_file_object(handle_after, opened_identity)):
            raise CaptureError("Capture directory identity changed during ACL verification.")
        return user_sid
    finally:
        if own_handle:
            _close_native_handle(directory_handle)


def _verify_existing_capture_file(path: Path, *, local_app_data: Path,
                                  user_sid: str) -> dict[str, int]:
    _assert_contained_path(path, local_app_data, must_exist=True)
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise CaptureError("Existing capture entry is missing or inaccessible.") from exc
    if (not stat.S_ISREG(info.st_mode) or
            getattr(info, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT):
        raise CaptureError("Unexpected capture object is not a regular non-reparse file.")
    before = _file_identity_from_path(path)
    if before["links"] != 1:
        raise CaptureError("Existing capture file does not have exactly one hard link.")
    _assert_descriptor_policy(_read_windows_descriptor(path), user_sid=user_sid, is_directory=False)
    after = _file_identity_from_path(path)
    if before != after or after["links"] != 1:
        raise CaptureError("Existing capture file changed during directory validation.")
    return after


def _verify_capture_directory_entries(root: Path, local_app_data: Path,
                                      user_sid: str) -> dict[str, dict[str, int]]:
    """Reject any non-capture object and validate every existing capture file."""
    def enumerate_names() -> list[str]:
        try:
            with os.scandir(root) as entries:
                return sorted(entry.name for entry in entries)
        except OSError as exc:
            raise CaptureError("Capture directory could not be enumerated completely.") from exc

    names_before = enumerate_names()
    snapshot: dict[str, dict[str, int]] = {}
    for name in names_before:
        suffix = ".jsonl"
        request_id = name[:-len(suffix)] if name.casefold().endswith(suffix) else ""
        if not request_id or not REQUEST_ID.fullmatch(request_id):
            raise CaptureError("Capture directory contains an unexpected object name.")
        snapshot[name] = _verify_existing_capture_file(
            root / name, local_app_data=local_app_data, user_sid=user_sid)
    names_after = enumerate_names()
    if names_before != names_after:
        raise CaptureError("Capture directory entries changed during enumeration.")
    for name in names_after:
        current = _verify_existing_capture_file(
            root / name, local_app_data=local_app_data, user_sid=user_sid)
        if current != snapshot[name]:
            raise CaptureError("Capture directory object identity or metadata changed during enumeration.")
    return snapshot


def _verify_capture_file(path: Path, handle, *, local_app_data: Path, user_sid: str,
                         expected_identity=None) -> dict[str, int]:
    _assert_contained_path(path, local_app_data, must_exist=True)
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise CaptureError("Capture file is missing or inaccessible.") from exc
    if not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT:
        raise CaptureError("Capture file is not a regular, non-reparse file.")
    opened_identity = _file_identity_from_handle(handle)
    path_identity = _file_identity_from_path(path)
    if opened_identity != path_identity or opened_identity["links"] != 1:
        raise CaptureError("Capture file identity or single-hard-link policy failed.")
    if expected_identity is not None and not _same_file_object(opened_identity, expected_identity):
        raise CaptureError("Capture file identity changed during the session.")
    descriptor = _read_windows_descriptor(path)
    _assert_descriptor_policy(descriptor, user_sid=user_sid, is_directory=False)
    path_after = _file_identity_from_path(path)
    handle_after = _file_identity_from_handle(handle)
    if (not _same_file_object(path_after, opened_identity) or
            not _same_file_object(handle_after, opened_identity) or
            path_after["links"] != 1 or handle_after["links"] != 1):
        raise CaptureError("Capture file identity changed during security validation.")
    return opened_identity


def _dpapi(data: bytes, *, protect: bool) -> bytes:
    """Encrypt/decrypt one event with Windows DPAPI for the current user."""
    if os.name != "nt":
        raise CaptureError("Evaluation capture requires Windows user-scoped DPAPI encryption.")
    source_buffer = ctypes.create_string_buffer(data)
    source = _DataBlob(len(data), ctypes.cast(source_buffer, ctypes.POINTER(ctypes.c_ubyte)))
    output = _DataBlob()
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    if protect:
        call = crypt32.CryptProtectData
        call.argtypes = [ctypes.POINTER(_DataBlob), wintypes.LPCWSTR, ctypes.POINTER(_DataBlob),
                         wintypes.LPVOID, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(_DataBlob)]
        call.restype = wintypes.BOOL
        ok = call(ctypes.byref(source), "Krith evaluation evidence", None, None, None,
                  0x1, ctypes.byref(output))
    else:
        description = wintypes.LPWSTR()
        call = crypt32.CryptUnprotectData
        call.argtypes = [ctypes.POINTER(_DataBlob), ctypes.POINTER(wintypes.LPWSTR),
                         ctypes.POINTER(_DataBlob), wintypes.LPVOID, wintypes.LPVOID,
                         wintypes.DWORD, ctypes.POINTER(_DataBlob)]
        call.restype = wintypes.BOOL
        ok = call(ctypes.byref(source), ctypes.byref(description), None, None, None,
                  0x1, ctypes.byref(output))
        if description:
            kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
            kernel32.LocalFree.restype = wintypes.HLOCAL
            kernel32.LocalFree(description)
    if not ok:
        raise CaptureError(f"Windows DPAPI operation failed (winerror {ctypes.get_last_error()}).")
    try:
        return ctypes.string_at(output.pbData, output.cbData)
    finally:
        kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
        kernel32.LocalFree.restype = wintypes.HLOCAL
        kernel32.LocalFree(output.pbData)


def read_capture_file(path: str | Path, *, unprotect_event=None) -> list[dict[str, Any]]:
    """Decrypt a local DPAPI JSONL capture as the same Windows user."""
    events = []
    try:
        decrypt = unprotect_event or (lambda data: _dpapi(data, protect=False))
        for line in Path(path).read_text(encoding="ascii").splitlines():
            if line:
                payload = decrypt(base64.b64decode(line, validate=True))
                event = json.loads(payload.decode("utf-8"))
                if not isinstance(event, dict):
                    raise CaptureError("Decrypted capture event is not an object.")
                events.append(event)
    except (OSError, UnicodeError, ValueError) as exc:
        if isinstance(exc, CaptureError):
            raise
        raise CaptureError(f"Capture could not be decrypted or parsed ({type(exc).__name__}).") from exc
    return events


class EvaluationCapture:
    def __init__(self, *, root: str | Path, local_app_data: str | Path, token: str,
                 document_id: str, case_ids: set[str] | frozenset[str]):
        if not isinstance(token, str) or len(token) < TOKEN_MIN_LENGTH:
            raise CaptureError("Evaluation capture token must be at least 32 characters.")
        if not isinstance(document_id, str) or not DOCUMENT_ID.fullmatch(document_id):
            raise CaptureError("Evaluation capture requires one valid selected document ID.")
        if not case_ids or not all(isinstance(item, str) and item for item in case_ids):
            raise CaptureError("An explicit evaluation case allowlist is required.")
        self.local_app_data = Path(os.path.abspath(os.fspath(Path(local_app_data).expanduser())))
        self.root = Path(os.path.abspath(os.fspath(Path(root).expanduser())))
        _assert_contained_path(self.root, self.local_app_data, must_exist=False)
        self._token = token
        self.document_id = document_id
        self.case_ids = frozenset(case_ids)

    @classmethod
    def from_environment(cls, case_ids: set[str] | frozenset[str]) -> "EvaluationCapture":
        local = os.environ.get("LOCALAPPDATA")
        if not local:
            raise CaptureError("LOCALAPPDATA is required for evaluation capture.")
        if not Path(local).is_absolute():
            raise CaptureError("LOCALAPPDATA must be an absolute path for evaluation capture.")
        override = os.environ.get("KRITH_M1434B_CAPTURE_ROOT")
        if override is not None and override.strip() and not Path(override).is_absolute():
            raise CaptureError("KRITH_M1434B_CAPTURE_ROOT must be an absolute path.")
        if override is not None and not override.strip():
            raise CaptureError("KRITH_M1434B_CAPTURE_ROOT cannot contain only whitespace.")
        root = override if override else str(Path(local) / "Krith" / "Mission14_34B" / "captures")
        return cls(root=root, local_app_data=local,
            token=os.environ.get("KRITH_M1434B_CAPTURE_TOKEN", ""),
            document_id=os.environ.get("KRITH_M1434B_DOCUMENT_ID", ""),
            case_ids=case_ids)

    def begin(self, *, request_id: str, case_id: str, question: str,
              document_id: str, token: str | None) -> "CaptureSession":
        if not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id):
            raise CaptureError("Capture request ID is malformed.")
        if case_id not in self.case_ids:
            raise CaptureError("Capture case ID is outside the frozen evaluation allowlist.")
        if document_id != self.document_id:
            raise CaptureError("Capture is restricted to the configured evaluation document.")
        if not isinstance(token, str) or not hmac.compare_digest(token, self._token):
            raise CaptureError("Evaluation capture authorization failed.")
        if not isinstance(question, str) or not question.strip():
            raise CaptureError("Capture question is invalid.")
        path = self.root / f"{request_id}.jsonl"
        _assert_contained_path(self.root, self.local_app_data, must_exist=True)
        directory_handle, directory_identity = _open_capture_directory_handle(self.root)
        handle = None
        session = None
        file_identity = None
        try:
            operator_sid = _verify_capture_directory(self.root, self.local_app_data,
                directory_handle=directory_handle, expected_identity=directory_identity)
            before_entries = _verify_capture_directory_entries(
                self.root, self.local_app_data, operator_sid)
            if _verify_capture_directory(self.root, self.local_app_data,
                    directory_handle=directory_handle, expected_identity=directory_identity) != operator_sid:
                raise CaptureError("Capture directory owner changed before file creation.")
            handle = path.open("x", encoding="utf-8", newline="\n")
            file_identity = None
            file_identity = _file_identity_from_handle(handle)
            if file_identity["links"] != 1:
                raise CaptureError("New capture file does not have exactly one hard link.")
            _verify_capture_file(path, handle, local_app_data=self.local_app_data,
                                 user_sid=operator_sid, expected_identity=file_identity)
            after_entries = _verify_capture_directory_entries(
                self.root, self.local_app_data, operator_sid)
            expected_entries = dict(before_entries)
            expected_entries[path.name] = file_identity
            if after_entries != expected_entries:
                raise CaptureError("Capture directory changed while the new file was created.")

            def validate_storage(_directory_handle=directory_handle,
                                 _directory_identity=directory_identity,
                                 _file_handle=handle,
                                 _operator_sid=operator_sid,
                                 _file_identity=file_identity) -> None:
                if _verify_capture_directory(self.root, self.local_app_data,
                        directory_handle=_directory_handle,
                        expected_identity=_directory_identity) != _operator_sid:
                    raise CaptureError("Capture operator SID changed during the session.")
                _verify_capture_file(path, _file_handle, local_app_data=self.local_app_data,
                                     user_sid=_operator_sid, expected_identity=_file_identity)
                _verify_capture_directory_entries(self.root, self.local_app_data, _operator_sid)
                _verify_capture_directory(self.root, self.local_app_data,
                    directory_handle=_directory_handle, expected_identity=_directory_identity)

            session = CaptureSession(handle, request_id=request_id, case_id=case_id,
                question=question, document_id=document_id, path=path,
                directory_handle=directory_handle, validate_storage=validate_storage)
            handle = None
            directory_handle = None  # ownership transferred to CaptureSession
            session.write("request_started", {"request_id": request_id, "case_id": case_id,
                "question": question, "selected_document_id": document_id})
            return session
        except FileExistsError as exc:
            if directory_handle is not None:
                try:
                    _close_native_handle(directory_handle)
                except Exception:
                    pass
                directory_handle = None
            raise CaptureError("Capture request ID already exists; records are never overwritten.") from exc
        except BaseException:
            if session is not None:
                try:
                    session.close()
                except Exception:
                    pass
            elif handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
            try:
                if file_identity is not None and _same_file_object(
                        _file_identity_from_path(path), file_identity):
                    path.unlink()
            except Exception:
                pass
            if directory_handle is not None:
                try:
                    _close_native_handle(directory_handle)
                except Exception:
                    pass
            raise


class CaptureSession:
    def __init__(self, handle, *, request_id: str, case_id: str, question: str,
                 document_id: str, path: str | Path, directory_handle=None, validate_storage=None):
        self._handle = handle
        self.path = Path(path)
        self.request_id = request_id
        self.case_id = case_id
        self.question = question
        self.document_id = document_id
        self.evaluation_run_id: str | None = None
        self._lock = threading.Lock()
        self._closed = False
        self._validate_storage = validate_storage
        self._directory_handle = directory_handle

    def observe(self, stage: str, value: dict[str, Any]) -> None:
        if stage == "retrieved":
            passages = value.get("passages", [])
            self.write("retrieved_passages", {"passages": [_passage(item, self.document_id) for item in passages]})
        elif stage == "retrieval_diagnostics":
            self.write("retrieval_diagnostics", _retrieval_diagnostics(value))
        elif stage == "consent_status":
            if (not isinstance(value, dict) or value.get("status") != "GRANT_VALIDATED"
                    or value.get("validation_stage") != "evaluation_request_admission"
                    or not _valid_run_id(value.get("run_id"))
                    or not isinstance(value.get("model_name"), str)):
                raise CaptureError("Consent diagnostic event is malformed.")
            if self.evaluation_run_id is not None:
                raise CaptureError("Duplicate consent diagnostic event is not allowed.")
            self.evaluation_run_id = value["run_id"]
            self.write("consent_status", {"status": value["status"],
                "validation_stage": value["validation_stage"], "run_id": value["run_id"],
                "model_name": value["model_name"]})
        elif stage == "generation_budget":
            budget = _generation_budget_event(value)
            if (self.evaluation_run_id != budget["run_id"]
                    or budget["request_id"] != self.request_id
                    or budget["case_id"] != self.case_id):
                raise CaptureError("Generation budget diagnostic does not match its consent/request context.")
            self.write("generation_budget", budget)
        elif stage == "evidence_validation":
            self.write("evidence_validation", _validation(value))
        elif stage == "approved_evidence":
            self.write("approved_evidence", _validation(value))
        else:
            raise CaptureError("Unknown evidence capture stage.")

    def finish(self, response, *, latency_ms: float) -> str:
        audit = getattr(response, "audit", {})
        safe_audit = {key: audit[key] for key in SAFE_AUDIT_KEYS if isinstance(audit, dict) and key in audit}
        self.write("pipeline_response", {
            "status": getattr(response, "status", None),
            "answer": getattr(response, "answer", None),
            "accepted": getattr(response, "accepted", False),
            "document_id": getattr(response, "document_id", None),
            "generation_mode": getattr(response, "generation_mode", None),
            "citations": list(getattr(response, "citations", ()) or ()),
            "claims": list(getattr(response, "claims", ()) or ()),
            "audit": safe_audit,
            "latency_ms": float(latency_ms),
        })
        self.close()
        digest = hashlib.sha256()
        try:
            with self.path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
        except OSError as exc:
            raise CaptureError("Durable capture could not be hashed for completion receipt.") from exc
        return digest.hexdigest()

    def fail(self, exc: BaseException, *, latency_ms: float | None = None) -> None:
        if self._closed:
            return
        self.write("request_error", {"error_type": type(exc).__name__,
                                     "latency_ms": float(latency_ms) if latency_ms is not None else None})
        self.close()

    def write(self, event: str, payload: dict[str, Any]) -> None:
        with self._lock:
            if self._closed:
                raise CaptureError("Capture session is closed.")
            if self._validate_storage is not None:
                self._validate_storage()
            row = {"request_id": self.request_id, "case_id": self.case_id,
                   "event": event, **payload}
            plaintext = json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            try:
                protected = _dpapi(plaintext, protect=True)
            except BaseException as exc:
                self._close_resources()
                if not isinstance(exc, Exception):
                    raise
                raise CaptureError("Capture encryption failed; no plaintext was written.") from exc
            encrypted = base64.b64encode(protected).decode("ascii")
            start = self._handle.tell()
            try:
                self._handle.write(encrypted + "\n")
                self._handle.flush()
                os.fsync(self._handle.fileno())
            except Exception as exc:
                # A failed fsync must not leave a response-shaped event that
                # looks committed. Roll back only the append made by this call;
                # if rollback durability cannot be established, poison/close
                # the session so no later event can turn it into a valid log.
                try:
                    self._handle.seek(start)
                    self._handle.truncate()
                    self._handle.flush()
                    os.fsync(self._handle.fileno())
                except Exception as rollback_error:
                    self._close_resources()
                    raise CaptureError(
                        "Capture append and rollback durability both failed; record is unusable.") from rollback_error
                raise CaptureError("Capture event was not durable; its append was rolled back.") from exc

    def close(self) -> None:
        with self._lock:
            self._close_resources()

    def _close_resources(self) -> None:
        if self._closed:
            # The file may already have been closed by the DPAPI failure path;
            # still release a directory handle if one remains.
            raw_directory_handle = self._directory_handle
            if raw_directory_handle is not None:
                _close_native_handle(raw_directory_handle)
                self._directory_handle = None
            return
        self._closed = True
        try:
            self._handle.close()
        finally:
            raw_directory_handle = self._directory_handle
            if raw_directory_handle is not None:
                _close_native_handle(raw_directory_handle)
                self._directory_handle = None


def _passage(value: Any, selected_document_id: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CaptureError("Retrieved passage is malformed; capture stopped.")
    metadata = value.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    source_document = metadata.get("document_id")
    if source_document not in (None, selected_document_id):
        raise CaptureError("Cross-document passage rejected by evaluation capture.")
    return {
        "text": value.get("text") if isinstance(value.get("text"), str) else None,
        "page": metadata.get("page") if type(metadata.get("page")) is int else None,
        "document_id": source_document,
        "chunk_id": metadata.get("chunk_id") if isinstance(metadata.get("chunk_id"), str) else None,
        "source": metadata.get("source") if isinstance(metadata.get("source"), str) else None,
    }


def _valid_run_id(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 32
            and all(char in "0123456789abcdef" for char in value))


def _retrieval_diagnostics(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CaptureError("Retrieval diagnostic event is malformed.")
    stage = value.get("stage")
    status = value.get("status")
    if stage not in {"dense", "bm25", "rrf", "reranker"} or status not in {"OK", "SKIPPED", "ERROR"}:
        raise CaptureError("Retrieval diagnostic stage or status is invalid.")
    count = value.get("candidate_count")
    candidates = value.get("candidates", [])
    if (type(count) is not int or count < 0 or not isinstance(candidates, list)
            or len(candidates) > 30 or count != len(candidates)):
        raise CaptureError("Retrieval diagnostic candidate summary is invalid.")
    checked = []
    for item in candidates:
        if not isinstance(item, dict):
            raise CaptureError("Retrieval diagnostic candidate is malformed.")
        row = {}
        for key in ("rank", "chunk_index", "chunk_id", "page", "score", "dense_rank", "bm25_rank"):
            if key in item:
                field = item[key]
                if key in {"rank", "chunk_index", "page", "dense_rank", "bm25_rank"}:
                    if field is not None and (type(field) is not int or field < 0):
                        raise CaptureError("Retrieval diagnostic rank or page is invalid.")
                elif key == "chunk_id":
                    if field is not None and (not isinstance(field, str) or len(field) > 128):
                        raise CaptureError("Retrieval diagnostic chunk reference is invalid.")
                elif key == "score":
                    if field is not None and (isinstance(field, bool) or not isinstance(field, (int, float))
                                              or not math.isfinite(field)):
                        raise CaptureError("Retrieval diagnostic score is invalid.")
                row[key] = field
        checked.append(row)
    result = {"stage": stage, "status": status, "candidate_count": count,
              "candidates": checked}
    for key in ("candidate_limit", "nonzero_count", "input_candidate_count", "top_k"):
        if key in value:
            field = value[key]
            if field is not None and (type(field) is not int or field < 0):
                raise CaptureError("Retrieval diagnostic count is invalid.")
            result[key] = field
    if "reason_code" in value:
        if not isinstance(value["reason_code"], str) or len(value["reason_code"]) > 64:
            raise CaptureError("Retrieval diagnostic reason code is invalid.")
        result["reason_code"] = value["reason_code"]
    if "error_type" in value:
        if not isinstance(value["error_type"], str) or len(value["error_type"]) > 80:
            raise CaptureError("Retrieval diagnostic error type is invalid.")
        result["error_type"] = value["error_type"]
    config = value.get("config")
    if config is not None:
        allowed = {"candidate_k", "rrf_k", "dense_weight", "bm25_weight", "top_k"}
        if not isinstance(config, dict) or not set(config).issubset(allowed):
            raise CaptureError("Retrieval diagnostic configuration is invalid.")
        for key, field in config.items():
            if isinstance(field, bool) or not isinstance(field, (int, float)) or not math.isfinite(field) or field < 0:
                raise CaptureError("Retrieval diagnostic configuration value is invalid.")
        result["config"] = dict(config)
    return result


def _generation_budget_event(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("status") != "VERIFIED":
        raise CaptureError("Generation budget diagnostic is unavailable or invalid.")
    run_id, case_id, request_id = value.get("run_id"), value.get("case_id"), value.get("request_id")
    attempt_count = value.get("dispatch_attempt_count")
    attempt_no = value.get("attempt_no")
    state = value.get("dispatch_state")
    limit = value.get("run_attempt_limit")
    if (not _valid_run_id(run_id) or not isinstance(case_id, str) or not case_id
            or request_id is None or not isinstance(request_id, str)
            or type(attempt_count) is not int or attempt_count not in {0, 1}
            or type(limit) is not int or limit != 8
            or state not in {"NOT_RESERVED", "RESERVED", "COMPLETED", "ERROR"}
            or (attempt_count == 0 and (attempt_no is not None or state != "NOT_RESERVED"))
            or (attempt_count == 1 and (type(attempt_no) is not int or attempt_no < 1 or state == "NOT_RESERVED"))):
        raise CaptureError("Generation budget dispatch fields are inconsistent.")
    request_state = value.get("request_state")
    if request_state not in {"STARTED", "COMPLETED", "ERROR"}:
        raise CaptureError("Generation budget request state is invalid.")
    error_type = value.get("dispatch_error_type")
    if error_type is not None and (not isinstance(error_type, str) or len(error_type) > 80):
        raise CaptureError("Generation budget error type is invalid.")
    return {"status": "VERIFIED", "run_id": run_id, "case_id": case_id,
        "request_id": request_id, "request_state": request_state,
        "dispatch_attempt_count": attempt_count, "attempt_no": attempt_no,
        "dispatch_state": state, "dispatch_error_type": error_type,
        "run_attempt_limit": limit}


def _validation(result: Any) -> dict[str, Any]:
    requirements = []
    for item in getattr(result, "requirements", ()) or ():
        if isinstance(item, dict):
            requirements.append({key: item.get(key) for key in (
                "requirement_id", "kind", "supported", "supporting_chunk_ids",
                "required_facets", "matched_facets")})
    return {
        "status": getattr(result, "status", None),
        "reason": getattr(result, "reason", None),
        "supporting_chunk_ids": [x.get("metadata", {}).get("chunk_id")
                                  for x in (getattr(result, "supporting_chunks", ()) or ())
                                  if isinstance(x, dict)],
        "supporting_quotes": list(getattr(result, "supporting_quotes", ()) or ()),
        "requirements": requirements,
    }
