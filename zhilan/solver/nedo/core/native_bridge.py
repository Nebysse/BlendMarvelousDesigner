"""ctypes bridge to required compiled libnedo_core (C99/AVX2 + OpenCL/TensorCore GPU) library."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from .collision import ContactPairs, ContactSnapshot
from .network import History, LearnedOptimizer, MeshGraph


_C_F32_P = ctypes.POINTER(ctypes.c_float)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)
_C_I64_P = ctypes.POINTER(ctypes.c_int64)
_C_U8_P = ctypes.POINTER(ctypes.c_uint8)


def native_lib_path() -> Path:
    sys_name = platform.system()
    if sys_name == "Darwin":
        ext = "dylib"
    elif sys_name == "Windows":
        ext = "dll"
    else:
        ext = "so"
    arch = platform.machine().lower()
    return Path(__file__).resolve().parent / "native" / f"libnedo_core_{arch}.{ext}"


def _unload_cached_backend() -> None:
    global _CACHED_BACKEND, _TRIED_LOAD
    backend = _CACHED_BACKEND
    _CACHED_BACKEND = None
    _TRIED_LOAD = False
    if backend is not None:
        backend._closed = True
        backend.has_gpu_release_mesh = False
        lib = getattr(backend, "lib", None)
        backend.lib = None
        if lib is not None and platform.system() == "Windows":
            try:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)
            except Exception:
                pass


def _find_vs_vcvars() -> tuple[Path, str] | None:
    """Locate Visual Studio vcvars64.bat / vcvarsall.bat on Windows."""
    arch = platform.machine().lower()
    vs_arch = "arm64" if arch in ("arm64", "aarch64") else "x64"
    no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    install_roots: list[Path] = []
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / (
        r"Microsoft Visual Studio\Installer\vswhere.exe"
    )
    if vswhere.is_file():
        try:
            res = subprocess.run(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                capture_output=True,
                text=True,
                encoding="mbcs",
                errors="replace",
                check=False,
                creationflags=no_win,
            )
            for line in res.stdout.splitlines():
                p = Path(line.strip())
                if p.is_dir():
                    install_roots.append(p)
        except Exception:
            pass

    for env_key in ("ProgramFiles", "ProgramFiles(x86)"):
        base = Path(os.environ.get(env_key, "")) / "Microsoft Visual Studio"
        if base.is_dir():
            for ver_dir in sorted(base.iterdir(), reverse=True):
                if not ver_dir.is_dir():
                    continue
                for ed_dir in ver_dir.iterdir():
                    if ed_dir.is_dir() and ed_dir not in install_roots:
                        install_roots.append(ed_dir)

    for root in install_roots:
        aux = root / "VC" / "Auxiliary" / "Build"
        if vs_arch == "x64":
            vc64 = aux / "vcvars64.bat"
            if vc64.is_file():
                return vc64, ""
        vcall = aux / "vcvarsall.bat"
        if vcall.is_file():
            return vcall, vs_arch
    return None


def _install_dll_windows(tmp_dll: Path, dst: Path) -> None:
    """Copy newly built DLL to dst, handling locked DLLs in running Blender processes."""
    _unload_cached_backend()
    # Clean up any previously rotated stale backups that are no longer locked
    for stale in dst.parent.glob(f"{dst.name}.old*"):
        try:
            stale.unlink()
        except OSError:
            pass
    try:
        shutil.copy2(tmp_dll, dst)
        return
    except PermissionError:
        pass
    # On Windows, a loaded DLL can be renamed while mapped so the new DLL can take its path
    for idx in range(100):
        backup = dst.with_name(f"{dst.name}.old.{os.getpid()}.{idx}")
        if not backup.exists():
            dst.rename(backup)
            break
    shutil.copy2(tmp_dll, dst)


def _cpu_supports_avx2() -> bool:
    """Detect AVX2+FMA support on Windows x64 via Win32 IsProcessorFeaturePresent."""
    if platform.machine().lower() not in ("amd64", "x86_64"):
        return False
    try:
        # PF_AVX2_INSTRUCTIONS_AVAILABLE = 40 (Windows 10/11)
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
    except Exception:
        return False


def _compile_windows(src: Path, dst: Path) -> tuple[bool, str]:
    """Compile nedo_core.c on Windows using MSVC (cl.exe), clang, or gcc."""
    no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    errors: list[str] = []
    use_avx2 = _cpu_supports_avx2()
    msvc_arch = ["/arch:AVX2"] if use_avx2 else []
    gnu_arch = ["-mavx2", "-mfma"] if use_avx2 else []

    with tempfile.TemporaryDirectory(prefix="nedo_build_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        tmp_dll = tmp_path / dst.name
        tmp_obj = tmp_path / "nedo_core.obj"

        # 1. Try MSVC cl.exe (already in environment or via Visual Studio vcvars)
        vcvars = _find_vs_vcvars()
        cl_in_env = shutil.which("cl") if os.environ.get("INCLUDE") else None
        if cl_in_env or vcvars is not None:
            for omp_flags in (["/openmp"], []):
                if cl_in_env:
                    cmd = [
                        cl_in_env, "/nologo", "/utf-8", "/O2", *msvc_arch, "/fp:fast", "/LD", *omp_flags,
                        str(src), f"/Fe:{tmp_dll}", f"/Fo:{tmp_obj}",
                    ]
                    res = subprocess.run(
                        cmd, capture_output=True, text=True, encoding="mbcs", errors="replace",
                        check=False, cwd=tmp_dir, creationflags=no_win,
                    )
                else:
                    vc_bat, vc_arg = vcvars
                    call_line = f'call "{vc_bat}" {vc_arg} >nul' if vc_arg else f'call "{vc_bat}" >nul'
                    extra_str = " ".join([*msvc_arch, *omp_flags])
                    bat_file = tmp_path / "build_nedo.bat"
                    bat_file.write_text(
                        "@echo off\r\n"
                        f"{call_line}\r\n"
                        "if errorlevel 1 exit /b %errorlevel%\r\n"
                        f'cl /nologo /utf-8 /O2 /fp:fast /LD {extra_str} "{src}" /Fe:"{tmp_dll}" /Fo:"{tmp_obj}"\r\n',
                        encoding="mbcs",
                    )
                    res = subprocess.run(
                        ["cmd", "/c", str(bat_file)],
                        capture_output=True, text=True, encoding="mbcs", errors="replace",
                        check=False, cwd=tmp_dir, creationflags=no_win,
                    )
                if res.returncode == 0 and tmp_dll.is_file():
                    _install_dll_windows(tmp_dll, dst)
                    return True, f"Built {dst.name} with MSVC"
                out_msg = (res.stderr or res.stdout or "").strip()
                errors.append(f"MSVC ({' '.join(omp_flags) or 'no-omp'}): {out_msg}")

        # 2. Try clang / gcc (in PATH or common install directories)
        candidates: list[tuple[str, str]] = []
        for tool in ("clang", "gcc"):
            found = shutil.which(tool)
            if found:
                candidates.append((tool, found))
        for tool, path_str in (
            ("clang", r"C:\Program Files\LLVM\bin\clang.exe"),
            ("clang", r"C:\msys64\clang64\bin\clang.exe"),
            ("gcc", r"C:\msys64\ucrt64\bin\gcc.exe"),
            ("gcc", r"C:\msys64\mingw64\bin\gcc.exe"),
            ("gcc", r"C:\mingw64\bin\gcc.exe"),
        ):
            if Path(path_str).is_file() and all(p != path_str for _, p in candidates):
                candidates.append((tool, path_str))

        for tool, exe in candidates:
            flag_sets = (["-fopenmp"], []) if tool == "gcc" else ([],)
            for extra in flag_sets:
                cmd = [exe, "-O3", *gnu_arch, "-ffast-math", "-shared", *extra, str(src), "-o", str(tmp_dll)]
                if tool == "gcc":
                    cmd.append("-lm")
                res = subprocess.run(
                    cmd, capture_output=True, text=True, encoding="mbcs", errors="replace",
                    check=False, cwd=tmp_dir, creationflags=no_win,
                )
                if res.returncode == 0 and tmp_dll.is_file():
                    _install_dll_windows(tmp_dll, dst)
                    return True, f"Built {dst.name} with {tool}"
                out_msg = (res.stderr or res.stdout or "").strip()
                errors.append(f"{tool}: {out_msg}")

    if errors:
        return False, f"Compiler failed: {errors[-1]}"
    return False, "C compiler (MSVC cl.exe / clang / gcc) not found."


def compile_native_library() -> tuple[bool, str]:
    """Compile nedo_core.c into a platform shared library. Returns (success, message)."""
    src = Path(__file__).resolve().parent / "native" / "nedo_core.c"
    dst = native_lib_path()
    if not src.exists():
        return False, f"Source not found: {src}"

    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            return _compile_windows(src, dst)
        except Exception as exc:
            return False, str(exc)

    if sys_name == "Darwin":
        cmd = [
            "clang", "-O3", "-ffast-math", "-fblocks", "-shared", "-fPIC",
            str(src), "-o", str(dst),
            "-framework", "Accelerate", "-lm",
        ]
    elif sys_name == "Linux":
        cmd = ["cc", "-O3", "-ffast-math", "-shared", "-fPIC", str(src), "-o", str(dst), "-lm"]
    else:
        return False, f"Unsupported platform: {sys_name}"

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            return False, f"Compiler failed ({res.returncode}): {res.stderr.strip()}"
        _unload_cached_backend()
        return True, f"Built {dst.name}"
    except FileNotFoundError:
        return False, "C compiler (clang/cc) not found."
    except Exception as exc:
        return False, str(exc)


class NativeBackend:
    def __init__(self, lib_path: Path):
        from .frame import Frame
        self.lib = ctypes.CDLL(str(lib_path))
        self.frame = Frame(self.lib)
        self.lib_path = lib_path
        self._closed: bool = False

        self.lib.nedo_backend_info.restype = ctypes.c_char_p
        self.name = self.lib.nedo_backend_info().decode("utf-8", errors="replace")

        self.lib.nedo_vertex_grad.argtypes = [
            ctypes.c_int, _C_F32_P, _C_F32_P, _C_F32_P, _C_F32_P,
            ctypes.c_float, _C_F32_P, _C_F32_P,
            ctypes.c_int, _C_F32_P, _C_F32_P, _C_F32_P,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            _C_F32_P,
        ]
        self.lib.nedo_vertex_grad.restype = None
        if hasattr(self.lib, "nedo_surface_points"):
            self.lib.nedo_surface_points.argtypes = [
                ctypes.c_int, ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P, _C_F32_P, _C_F32_P,
            ]
            self.lib.nedo_surface_points.restype = None
        if hasattr(self.lib, "nedo_gpu_set_surface"):
            self.lib.nedo_gpu_set_surface.argtypes = [
                ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                _C_I32_P, _C_F32_P, _C_F32_P, _C_I32_P, _C_I32_P,
            ]
            self.lib.nedo_gpu_set_surface.restype = ctypes.c_int
        if hasattr(self.lib, "nedo_gpu_set_shell"):
            self.lib.nedo_gpu_set_shell.argtypes = [
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                _C_I32_P, _C_F32_P, _C_F32_P, _C_I32_P, _C_I32_P, _C_I32_P, _C_F32_P,
            ]
            self.lib.nedo_gpu_set_shell.restype = ctypes.c_int

        self.lib.nedo_cloth_elasticity_grad.argtypes = [
            _C_F32_P, ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
            ctypes.c_int, _C_I32_P, _C_F32_P,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            _C_F32_P,
        ]
        self.lib.nedo_cloth_elasticity_grad.restype = None

        self.lib.nedo_tet_elasticity_grad.argtypes = [
            _C_F32_P, ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
            ctypes.c_float, ctypes.c_float, _C_F32_P,
        ]
        self.lib.nedo_tet_elasticity_grad.restype = None

        if hasattr(self.lib, "nedo_stitch_grad"):
            self.lib.nedo_stitch_grad.argtypes = [
                _C_F32_P, ctypes.c_int, _C_I32_P, _C_F32_P, ctypes.c_float, _C_F32_P,
            ]
            self.lib.nedo_stitch_grad.restype = None

        if hasattr(self.lib, "nedo_wind_force"):
            self.lib.nedo_wind_force.argtypes = [
                ctypes.c_int, _C_F32_P, ctypes.c_int, _C_I32_P,
                _C_F32_P, ctypes.c_float, _C_F32_P,
            ]
            self.lib.nedo_wind_force.restype = None

        self.lib.nedo_detect_self_contacts.argtypes = [
            ctypes.c_int, _C_F32_P,
            ctypes.c_int, _C_I32_P,
            ctypes.c_int, _C_I32_P,
            ctypes.c_int, _C_I64_P,
            ctypes.c_int, _C_I64_P,
            ctypes.c_float, ctypes.c_int,
            _C_I32_P, _C_I32_P, _C_I32_P, _C_I32_P, _C_I32_P,
        ]
        self.lib.nedo_detect_self_contacts.restype = None
        if hasattr(self.lib, "nedo_detect_self_contacts_v2"):
            self.lib.nedo_detect_self_contacts_v2.argtypes = [
                ctypes.c_int, _C_F32_P,
                ctypes.c_int, _C_I32_P,
                ctypes.c_int, _C_I32_P,
                ctypes.c_int, _C_I64_P,
                ctypes.c_int, _C_I64_P,
                _C_I32_P,
                ctypes.c_float, ctypes.c_int,
                _C_I32_P, _C_I32_P, _C_I32_P, _C_I32_P, _C_I32_P,
            ]
            self.lib.nedo_detect_self_contacts_v2.restype = None

        self.lib.nedo_cloth_contact_grad.argtypes = [
            _C_F32_P, _C_F32_P, _C_I32_P, _C_I32_P,
            ctypes.c_int, _C_I32_P, _C_I32_P,
            ctypes.c_int, _C_I32_P, _C_I32_P,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, _C_F32_P,
        ]
        self.lib.nedo_cloth_contact_grad.restype = None

        if hasattr(self.lib, "nedo_cloth_elasticity_grad_per_face"):
            self.lib.nedo_cloth_elasticity_grad_per_face.argtypes = [
                _C_F32_P, ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P, _C_F32_P,
                ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
            ]
            self.lib.nedo_cloth_elasticity_grad_per_face.restype = None

        if hasattr(self.lib, "nedo_tet_elasticity_grad_per_tet"):
            self.lib.nedo_tet_elasticity_grad_per_tet.argtypes = [
                _C_F32_P, ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P, _C_F32_P, _C_F32_P,
            ]
            self.lib.nedo_tet_elasticity_grad_per_tet.restype = None

        if hasattr(self.lib, "nedo_cloth_contact_grad_v2"):
            self.lib.nedo_cloth_contact_grad_v2.argtypes = [
                _C_F32_P, _C_F32_P, _C_F32_P, _C_I32_P, _C_I32_P,
                ctypes.c_int, _C_I32_P, _C_I32_P,
                ctypes.c_int, _C_I32_P, _C_I32_P,
                ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_float, ctypes.c_float, _C_F32_P,
            ]
            self.lib.nedo_cloth_contact_grad_v2.restype = None

        self.lib.nedo_dat_project.argtypes = [
            ctypes.c_int, _C_F32_P, _C_F32_P, _C_F32_P, _C_I32_P, _C_I32_P,
            ctypes.c_int, _C_I32_P, _C_I32_P,
            ctypes.c_int, _C_I32_P, _C_I32_P,
            ctypes.c_float, ctypes.c_float, _C_F32_P,
        ]
        self.lib.nedo_dat_project.restype = ctypes.c_int

        if hasattr(self.lib, "nedo_audit_intersections"):
            self.lib.nedo_audit_intersections.argtypes = [
                _C_F32_P, ctypes.c_int, _C_I32_P, ctypes.c_int,
            ]
            self.lib.nedo_audit_intersections.restype = ctypes.c_int

        self.lib.nedo_network_forward_d1.argtypes = [
            ctypes.c_int, ctypes.c_int,
            _C_F32_P, _C_F32_P, _C_F32_P, _C_F32_P, _C_U8_P,
            _C_I32_P, _C_I32_P,
            *([_C_F32_P] * 24),
            _C_F32_P, _C_F32_P, _C_F32_P,
        ]
        self.lib.nedo_network_forward_d1.restype = ctypes.c_int

        # Optional runtime OpenCL GPU accelerator exports
        self.has_gpu: bool = False
        self.gpu_name: str = ""
        self.has_gpu_release_mesh: bool = False
        if hasattr(self.lib, "nedo_gpu_available"):
            self.lib.nedo_gpu_available.restype = ctypes.c_int
            self.lib.nedo_gpu_info.restype = ctypes.c_char_p
            self.lib.nedo_gpu_network_forward_d1.argtypes = [
                ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                _C_F32_P, _C_F32_P, _C_F32_P, _C_F32_P, _C_U8_P,
                _C_I32_P, _C_I32_P,
                *([_C_F32_P] * 24),
                _C_F32_P, _C_F32_P, _C_F32_P,
            ]
            self.lib.nedo_gpu_network_forward_d1.restype = ctypes.c_int
            self.lib.nedo_gpu_solve_substep_d1.argtypes = [
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                _C_F32_P, _C_F32_P, _C_F32_P,
                _C_F32_P, _C_F32_P, _C_F32_P,
                _C_F32_P, _C_U8_P, ctypes.c_int, _C_F32_P,
                _C_I32_P, _C_I32_P,
                ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
                ctypes.c_int, _C_I32_P, _C_F32_P,
                ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
                ctypes.c_float, ctypes.c_float,
                ctypes.c_float, _C_F32_P,
                ctypes.c_int, _C_F32_P, _C_F32_P, _C_F32_P,
                ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                *([_C_F32_P] * 24),
            ]
            self.lib.nedo_gpu_solve_substep_d1.restype = ctypes.c_int
            if hasattr(self.lib, "nedo_gpu_step_frame_d1"):
                self.lib.nedo_gpu_step_frame_d1.argtypes = [
                    ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    _C_F32_P, _C_F32_P, _C_F32_P,
                    _C_F32_P, _C_F32_P, _C_F32_P,
                    _C_F32_P, _C_U8_P, ctypes.c_int, _C_F32_P,
                    _C_I32_P, _C_I32_P,
                    ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
                    ctypes.c_int, _C_I32_P, _C_F32_P,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
                    ctypes.c_float, ctypes.c_float,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float, _C_F32_P,
                    *([_C_F32_P] * 24),
                ]
                self.lib.nedo_gpu_step_frame_d1.restype = ctypes.c_int
            if hasattr(self.lib, "nedo_gpu_set_colliders"):
                self.lib.nedo_gpu_set_colliders.argtypes = [
                    ctypes.c_uint64, ctypes.c_int,
                    ctypes.c_int, _C_F32_P, _C_F32_P,
                    ctypes.c_int, _C_I32_P,
                ]
                self.lib.nedo_gpu_set_colliders.restype = ctypes.c_int
            self.has_gpu_collider_layers = hasattr(self.lib, "nedo_gpu_set_collider_layers")
            if self.has_gpu_collider_layers:
                self.lib.nedo_gpu_set_collider_layers.argtypes = [
                    ctypes.c_uint64, ctypes.c_int, _C_F32_P, ctypes.c_int, _C_I32_P,
                    ctypes.c_uint64, ctypes.c_int, _C_F32_P, _C_F32_P, ctypes.c_int, _C_I32_P,
                ]
                self.lib.nedo_gpu_set_collider_layers.restype = ctypes.c_int
            if hasattr(self.lib, "nedo_gpu_set_grab"):
                self.lib.nedo_gpu_set_grab.argtypes = [
                    ctypes.c_uint64, ctypes.c_int, _C_F32_P,
                ]
                self.lib.nedo_gpu_set_grab.restype = ctypes.c_int
            if hasattr(self.lib, "nedo_gpu_set_tiny_diag"):
                self.lib.nedo_gpu_set_tiny_diag.argtypes = [
                    ctypes.c_uint64, ctypes.c_int, _C_F32_P,
                ]
                self.lib.nedo_gpu_set_tiny_diag.restype = ctypes.c_int
            if hasattr(self.lib, "nedo_gpu_set_no_self_body"):
                self.lib.nedo_gpu_set_no_self_body.argtypes = [
                    ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, _C_I32_P,
                ]
                self.lib.nedo_gpu_set_no_self_body.restype = ctypes.c_int
            if hasattr(self.lib, "nedo_gpu_release_mesh"):
                self.lib.nedo_gpu_release_mesh.argtypes = [ctypes.c_uint64]
                self.lib.nedo_gpu_release_mesh.restype = ctypes.c_int
                self.has_gpu_release_mesh = True
            if hasattr(self.lib, "nedo_gpu_release_unused"):
                self.lib.nedo_gpu_release_unused.argtypes = []
                self.lib.nedo_gpu_release_unused.restype = None
                self.lib.nedo_gpu_retire_rigid_world.argtypes = [ctypes.c_uint64]
                self.lib.nedo_gpu_retire_rigid_world.restype = None
            if hasattr(self.lib, "nedo_gpu_step_frame_v2"):
                self.lib.nedo_gpu_step_frame_v2.argtypes = [
                    ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    _C_F32_P, _C_F32_P, _C_F32_P,
                    _C_F32_P, _C_F32_P, _C_F32_P,
                    _C_F32_P, _C_U8_P, ctypes.c_int, _C_F32_P,
                    _C_I32_P, _C_I32_P,
                    ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
                    ctypes.c_int, _C_I32_P,
                    ctypes.c_int, _C_I64_P,
                    ctypes.c_int, _C_I64_P,
                    ctypes.c_int, _C_I32_P, _C_F32_P,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
                    ctypes.c_float, ctypes.c_float,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float, _C_F32_P,
                    ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    *([_C_F32_P] * 24),
                ]
                self.lib.nedo_gpu_step_frame_v2.restype = ctypes.c_int
            if hasattr(self.lib, "nedo_gpu_step_frame_v3"):
                self.lib.nedo_gpu_step_frame_v3.argtypes = [
                    ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    _C_F32_P, _C_F32_P, _C_F32_P,
                    _C_F32_P, _C_F32_P, _C_F32_P,
                    _C_F32_P, _C_U8_P, ctypes.c_int,
                    _C_F32_P, _C_F32_P,
                    _C_I32_P, _C_I32_P,
                    ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
                    ctypes.c_int, _C_I32_P,
                    ctypes.c_int, _C_I64_P,
                    ctypes.c_int, _C_I64_P,
                    ctypes.c_int, _C_I32_P, _C_F32_P,
                    ctypes.c_int, _C_I32_P, _C_F32_P, ctypes.c_float,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
                    ctypes.c_float, ctypes.c_float,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float, _C_F32_P,
                    _C_F32_P, ctypes.c_float,
                    ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    *([_C_F32_P] * 24),
                ]
                self.lib.nedo_gpu_step_frame_v3.restype = ctypes.c_int
            if hasattr(self.lib, "nedo_gpu_step_frame_v4"):
                self.lib.nedo_gpu_step_frame_v4.argtypes = [
                    ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                    ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    _C_F32_P, _C_F32_P, _C_F32_P,
                    _C_F32_P, _C_F32_P, _C_F32_P,
                    _C_F32_P, _C_U8_P, ctypes.c_int,
                    _C_F32_P, _C_F32_P,
                    _C_I32_P, _C_I32_P,
                    ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P, _C_F32_P,
                    ctypes.c_int, _C_I32_P,
                    ctypes.c_int, _C_I64_P,
                    ctypes.c_int, _C_I64_P,
                    ctypes.c_int, _C_I32_P, _C_F32_P,
                    ctypes.c_int, _C_I32_P, _C_F32_P, ctypes.c_float,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P, _C_F32_P,
                    ctypes.c_float, ctypes.c_float,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float, _C_F32_P,
                    _C_F32_P, ctypes.c_float,
                    ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    *([_C_F32_P] * 24),
                ]
                self.lib.nedo_gpu_step_frame_v4.restype = ctypes.c_int
            try:
                self.has_gpu = bool(self.lib.nedo_gpu_available())
                self.gpu_name = self.lib.nedo_gpu_info().decode("utf-8", errors="replace")
            except Exception:
                self.has_gpu = False
                self.gpu_name = ""

        # Reusable contact candidate buffers
        self._max_pairs = 65536
        self._vt_v_buf = np.empty(self._max_pairs, dtype=np.int32)
        self._vt_f_buf = np.empty(self._max_pairs, dtype=np.int32)
        self._ee_a_buf = np.empty(self._max_pairs, dtype=np.int32)
        self._ee_b_buf = np.empty(self._max_pairs, dtype=np.int32)
        self._counts_buf = np.zeros(2, dtype=np.int32)
        self._weight_ptr_cache: tuple[int, int, list] | None = None

    _NULL_F32 = ctypes.cast(0, _C_F32_P)
    _NULL_I32 = ctypes.cast(0, _C_I32_P)
    _NULL_I64 = ctypes.cast(0, _C_I64_P)

    @classmethod
    def _f32(cls, arr: np.ndarray | None) -> ctypes.POINTER(ctypes.c_float):
        if arr is None or arr.size == 0:
            return cls._NULL_F32
        return ctypes.cast(arr.__array_interface__["data"][0], _C_F32_P)

    @classmethod
    def _i32(cls, arr: np.ndarray | None) -> ctypes.POINTER(ctypes.c_int32):
        if arr is None or arr.size == 0:
            return cls._NULL_I32
        return ctypes.cast(arr.__array_interface__["data"][0], _C_I32_P)

    @classmethod
    def _i64(cls, arr: np.ndarray | None) -> ctypes.POINTER(ctypes.c_int64):
        if arr is None or arr.size == 0:
            return cls._NULL_I64
        return ctypes.cast(arr.__array_interface__["data"][0], _C_I64_P)

    def supports_network(self, net: LearnedOptimizer) -> bool:
        return net.depth == 1

    def vertex_gradient(
        self,
        x: np.ndarray,
        inertial: np.ndarray,
        current: np.ndarray,
        mass: np.ndarray,
        dt: float,
        gravity_vec: np.ndarray,
        wind_force: np.ndarray | None,
        body_points: np.ndarray | None,
        body_disp: np.ndarray | None,
        body_normals: np.ndarray | None,
        body_radius: float,
        body_stiffness: float,
        friction: float,
        friction_eps: float,
        out_grad: np.ndarray,
    ) -> None:
        if body_points is not None and body_points.size > 0:
            if body_points.ndim == 2:
                bp = np.ascontiguousarray(body_points[:, None, :], dtype=np.float32)
                bd = np.ascontiguousarray(body_disp[:, None, :], dtype=np.float32)
                bn = np.ascontiguousarray(body_normals[:, None, :], dtype=np.float32)
                k = 1
            else:
                bp = body_points if (body_points.dtype == np.float32 and body_points.flags.c_contiguous) else np.ascontiguousarray(body_points, dtype=np.float32)
                bd = body_disp if (body_disp.dtype == np.float32 and body_disp.flags.c_contiguous) else np.ascontiguousarray(body_disp, dtype=np.float32)
                bn = body_normals if (body_normals.dtype == np.float32 and body_normals.flags.c_contiguous) else np.ascontiguousarray(body_normals, dtype=np.float32)
                k = bp.shape[1]
        else:
            bp = bd = bn = None
            k = 0
        self.lib.nedo_vertex_grad(
            len(x), self._f32(x), self._f32(inertial), self._f32(current), self._f32(mass),
            float(dt), self._f32(gravity_vec), self._f32(wind_force),
            k, self._f32(bp), self._f32(bd), self._f32(bn),
            float(body_radius), float(body_stiffness), float(friction), float(friction_eps),
            self._f32(out_grad),
        )

    def cloth_elasticity_gradient(
        self,
        x: np.ndarray,
        faces: np.ndarray,
        dm_inv: np.ndarray,
        area: np.ndarray,
        hinges: np.ndarray,
        bending_weight: np.ndarray,
        mu: float,
        bulk: float,
        slope: float,
        grad: np.ndarray,
        face_mat: np.ndarray | None = None,
    ) -> None:
        if face_mat is not None and len(face_mat) == len(faces) and hasattr(self.lib, "nedo_cloth_elasticity_grad_per_face"):
            fm = np.ascontiguousarray(face_mat, dtype=np.float32)
            self.lib.nedo_cloth_elasticity_grad_per_face(
                self._f32(x),
                len(faces), self._i32(faces), self._f32(dm_inv), self._f32(area), self._f32(fm),
                len(hinges), self._i32(hinges), self._f32(bending_weight),
                self._f32(grad),
            )
            return
        self.lib.nedo_cloth_elasticity_grad(
            self._f32(x),
            len(faces), self._i32(faces), self._f32(dm_inv), self._f32(area),
            len(hinges), self._i32(hinges), self._f32(bending_weight),
            float(mu), float(bulk), float(slope), self._f32(grad),
        )

    def tet_gradient(
        self,
        x: np.ndarray,
        tets: np.ndarray,
        dm_inv: np.ndarray,
        volume: np.ndarray,
        mu: float,
        lam: float,
        grad: np.ndarray,
        tet_lame: np.ndarray | None = None,
    ) -> None:
        if tet_lame is not None and len(tet_lame) == len(tets) and hasattr(self.lib, "nedo_tet_elasticity_grad_per_tet"):
            tl = np.ascontiguousarray(tet_lame, dtype=np.float32)
            self.lib.nedo_tet_elasticity_grad_per_tet(
                self._f32(x), len(tets), self._i32(tets), self._f32(dm_inv), self._f32(volume),
                self._f32(tl), self._f32(grad),
            )
            return
        self.lib.nedo_tet_elasticity_grad(
            self._f32(x), len(tets), self._i32(tets), self._f32(dm_inv), self._f32(volume),
            float(mu), float(lam), self._f32(grad),
        )

    def detect_self_contacts(
        self,
        positions: np.ndarray,
        faces: np.ndarray,
        edges: np.ndarray,
        vt_filter: np.ndarray,
        ee_filter: np.ndarray,
        query_radius: float,
        no_self_body: np.ndarray | None = None,
    ) -> ContactPairs:
        if no_self_body is not None and hasattr(self.lib, "nedo_detect_self_contacts_v2"):
            nsb = (
                no_self_body
                if (no_self_body.dtype == np.int32 and no_self_body.flags.c_contiguous)
                else np.ascontiguousarray(no_self_body, dtype=np.int32)
            )
            self.lib.nedo_detect_self_contacts_v2(
                len(positions), self._f32(positions),
                len(faces), self._i32(faces),
                len(edges), self._i32(edges),
                len(vt_filter), self._i64(vt_filter),
                len(ee_filter), self._i64(ee_filter),
                self._i32(nsb),
                float(query_radius), self._max_pairs,
                self._i32(self._vt_v_buf), self._i32(self._vt_f_buf),
                self._i32(self._ee_a_buf), self._i32(self._ee_b_buf),
                self._i32(self._counts_buf),
            )
        else:
            self.lib.nedo_detect_self_contacts(
                len(positions), self._f32(positions),
                len(faces), self._i32(faces),
                len(edges), self._i32(edges),
                len(vt_filter), self._i64(vt_filter),
                len(ee_filter), self._i64(ee_filter),
                float(query_radius), self._max_pairs,
                self._i32(self._vt_v_buf), self._i32(self._vt_f_buf),
                self._i32(self._ee_a_buf), self._i32(self._ee_b_buf),
                self._i32(self._counts_buf),
            )
        n_vt = int(self._counts_buf[0])
        n_ee = int(self._counts_buf[1])
        return ContactPairs(
            self._vt_v_buf[:n_vt].copy(),
            self._vt_f_buf[:n_vt].copy(),
            self._ee_a_buf[:n_ee].copy(),
            self._ee_b_buf[:n_ee].copy(),
        )

    def cloth_contact_gradient(
        self,
        x: np.ndarray,
        current: np.ndarray,
        faces: np.ndarray,
        edges: np.ndarray,
        pairs: ContactPairs,
        radius: float,
        stiffness: float,
        friction: float,
        friction_eps: float,
        dt: float,
        edge_eps: float,
        grad: np.ndarray,
        mass: np.ndarray | None = None,
    ) -> None:
        if mass is not None and hasattr(self.lib, "nedo_cloth_contact_grad_v2"):
            self.lib.nedo_cloth_contact_grad_v2(
                self._f32(x), self._f32(current), self._f32(mass), self._i32(faces), self._i32(edges),
                len(pairs.vertex_ids), self._i32(pairs.vertex_ids), self._i32(pairs.face_ids),
                len(pairs.edge_a), self._i32(pairs.edge_a), self._i32(pairs.edge_b),
                float(radius), float(stiffness), float(friction), float(friction_eps),
                float(dt), float(edge_eps), self._f32(grad),
            )
            return
        self.lib.nedo_cloth_contact_grad(
            self._f32(x), self._f32(current), self._i32(faces), self._i32(edges),
            len(pairs.vertex_ids), self._i32(pairs.vertex_ids), self._i32(pairs.face_ids),
            len(pairs.edge_a), self._i32(pairs.edge_a), self._i32(pairs.edge_b),
            float(radius), float(stiffness), float(friction), float(friction_eps),
            float(dt), float(edge_eps), self._f32(grad),
        )

    def dat_project(
        self,
        snapshot: ContactSnapshot,
        proposed: np.ndarray,
        current: np.ndarray,
        faces: np.ndarray,
        edges: np.ndarray,
        query_radius: float,
        gamma: float,
    ) -> tuple[np.ndarray, bool]:
        out = np.empty_like(current, dtype=np.float32)
        pairs = snapshot.contacts
        refresh = self.lib.nedo_dat_project(
            len(current),
            self._f32(snapshot.reference), self._f32(proposed), self._f32(current),
            self._i32(faces), self._i32(edges),
            len(pairs.vertex_ids), self._i32(pairs.vertex_ids), self._i32(pairs.face_ids),
            len(pairs.edge_a), self._i32(pairs.edge_a), self._i32(pairs.edge_b),
            float(query_radius), float(gamma), self._f32(out),
        )
        return out, bool(refresh)

    def audit_intersections(self, positions: np.ndarray, faces: np.ndarray) -> int:
        """Count exact intersecting non-adjacent triangle pairs (paper penetration-free audit)."""
        if not hasattr(self.lib, "nedo_audit_intersections") or len(faces) < 2:
            return 0
        pos_c = positions if (positions.dtype == np.float32 and positions.flags.c_contiguous) else np.ascontiguousarray(positions, dtype=np.float32)
        fac_c = faces if (faces.dtype == np.int32 and faces.flags.c_contiguous) else np.ascontiguousarray(faces, dtype=np.int32)
        return int(self.lib.nedo_audit_intersections(self._f32(pos_c), len(pos_c), self._i32(fac_c), len(fac_c)))

    def surface_points(self, surface, pos, bias=None):
        if bias is None:
            bias = surface.bias
        if hasattr(self.lib, "nedo_surface_points"):
            out = np.empty((surface.count, 3), np.float32)
            self.lib.nedo_surface_points(
                surface.count, surface.stride, self._i32(surface.ids), self._f32(surface.weights),
                self._f32(bias), self._f32(np.ascontiguousarray(pos, dtype=np.float32)), self._f32(out))
            return out
        return bias[:, :3] + np.einsum("nij,ni->nj", pos[surface.ids], surface.weights)

    def gpu_set_surface(self, mesh_id, surface):
        if not self.has_gpu or not hasattr(self.lib, "nedo_gpu_set_surface"):
            return False
        if self.lib.nedo_gpu_set_surface(
                mesh_id, surface.n, surface.count, len(surface.slots), int(surface.dynamic), surface.stride,
                self._i32(surface.ids), self._f32(surface.weights), self._f32(surface.bias),
                self._i32(surface.ptr), self._i32(surface.slots)) != 0:
            return False
        shell = surface.shell
        if shell is None:
            return True
        if not hasattr(self.lib, "nedo_gpu_set_shell"):
            raise RuntimeError("碰撞偏移需要匹配的 NeDO 动态库，请重新安装并重启 Blender。")
        if self.lib.nedo_gpu_set_shell(
                mesh_id, shell.token, shell.count, len(shell.ring), int(shell.dirty), self._i32(shell.ids),
                self._f32(shell.weights), self._f32(shell.bias), self._i32(shell.spans), self._i32(shell.ring),
                self._i32(shell.ends), self._f32(shell.mix)) != 0:
            return False
        shell.dirty = False
        return True

    def gpu_set_colliders(
        self,
        collider_sig: int,
        is_static: bool,
        prev_verts: np.ndarray | None,
        curr_verts: np.ndarray | None,
        tris: np.ndarray | None,
    ) -> bool:
        """Upload/cache merged collider mesh + build flat binary BVH in GPU VRAM."""
        if not self.has_gpu or not hasattr(self.lib, "nedo_gpu_set_colliders"):
            return False
        if curr_verts is None or tris is None or len(tris) == 0 or len(curr_verts) == 0:
            rc = self.lib.nedo_gpu_set_colliders(0, 1, 0, self._f32(None), self._f32(None), 0, self._i32(None))
            return rc == 0
        cv = curr_verts if (curr_verts.dtype == np.float32 and curr_verts.flags.c_contiguous) else np.ascontiguousarray(curr_verts, dtype=np.float32)
        pv = cv if prev_verts is None else (prev_verts if (prev_verts.dtype == np.float32 and prev_verts.flags.c_contiguous) else np.ascontiguousarray(prev_verts, dtype=np.float32))
        tr = tris if (tris.dtype == np.int32 and tris.flags.c_contiguous) else np.ascontiguousarray(tris, dtype=np.int32)
        rc = self.lib.nedo_gpu_set_colliders(
            int(collider_sig), 1 if is_static else 0,
            len(cv), self._f32(pv), self._f32(cv),
            len(tr), self._i32(tr),
        )
        return rc == 0

    def gpu_set_collider_layers(
        self,
        static_data: tuple[np.ndarray, np.ndarray, int] | None,
        dyn_data: tuple[np.ndarray, np.ndarray, np.ndarray, int] | None,
    ) -> bool:
        """Upload/cache static (BVH + 3D SDF) and dynamic (BVH refit) collider layers independently."""
        if not self.has_gpu or not getattr(self, "has_gpu_collider_layers", False):
            return False
        if static_data is None or len(static_data[0]) == 0 or len(static_data[1]) == 0:
            s_sig, s_nv, s_v_p, s_nt, s_t_p = 0, 0, self._NULL_F32, 0, self._NULL_I32
        else:
            sv, st, s_sig = static_data
            sv = sv if (sv.dtype == np.float32 and sv.flags.c_contiguous) else np.ascontiguousarray(sv, dtype=np.float32)
            st = st if (st.dtype == np.int32 and st.flags.c_contiguous) else np.ascontiguousarray(st, dtype=np.int32)
            s_nv, s_v_p, s_nt, s_t_p = len(sv), self._f32(sv), len(st), self._i32(st)
        if dyn_data is None or len(dyn_data[1]) == 0 or len(dyn_data[2]) == 0:
            d_sig, d_nv, d_p_p, d_c_p, d_nt, d_t_p = 0, 0, self._NULL_F32, self._NULL_F32, 0, self._NULL_I32
        else:
            dp, dc, dt, d_sig = dyn_data
            dc = dc if (dc.dtype == np.float32 and dc.flags.c_contiguous) else np.ascontiguousarray(dc, dtype=np.float32)
            dp = dc if dp is None else (dp if (dp.dtype == np.float32 and dp.flags.c_contiguous) else np.ascontiguousarray(dp, dtype=np.float32))
            dt = dt if (dt.dtype == np.int32 and dt.flags.c_contiguous) else np.ascontiguousarray(dt, dtype=np.int32)
            d_nv, d_p_p, d_c_p, d_nt, d_t_p = len(dc), self._f32(dp), self._f32(dc), len(dt), self._i32(dt)
        rc = self.lib.nedo_gpu_set_collider_layers(
            int(s_sig), int(s_nv), s_v_p, int(s_nt), s_t_p,
            int(d_sig), int(d_nv), d_p_p, d_c_p, int(d_nt), d_t_p,
        )
        return rc == 0

    def _weight_ptrs(self, net: LearnedOptimizer) -> list:
        key_id = id(net)
        key_ptr = net.enc_w0.__array_interface__["data"][0]
        cached = self._weight_ptr_cache
        if cached is not None and cached[0] == key_id and cached[1] == key_ptr:
            return cached[2]
        b0 = net.blocks[0]
        ptrs = [
            self._f32(net.enc_w0), self._f32(net.enc_b0),
            self._f32(net.enc_w2), self._f32(net.enc_b2),
            self._f32(b0["norm1_w"]), self._f32(b0["norm1_b"]),
            self._f32(b0["proj_w"]), self._f32(b0["proj_b"]),
            self._f32(b0["norm2_w"]), self._f32(b0["norm2_b"]),
            self._f32(b0["mlp_w0"]), self._f32(b0["mlp_b0"]),
            self._f32(b0["mlp_w2"]), self._f32(b0["mlp_b2"]),
            self._f32(net.out_norm_w), self._f32(net.out_norm_b),
            self._f32(net.dir_w0), self._f32(net.dir_b0),
            self._f32(net.dir_w2), self._f32(net.dir_b2),
            self._f32(net.scl_w0), self._f32(net.scl_b0),
            self._f32(net.scl_w2), self._f32(net.scl_b2),
        ]
        self._weight_ptr_cache = (key_id, key_ptr, ptrs)
        return ptrs

    def network_forward(
        self,
        net: LearnedOptimizer,
        grad: np.ndarray,
        history: History,
        pinned: np.ndarray,
        graph: MeshGraph,
        mesh_id: int = 0,
    ) -> tuple[np.ndarray, History]:
        if not self.has_gpu:
            raise RuntimeError("NeDO 需要支持 OpenCL 的显卡，请检查驱动。")
        n = len(grad)
        raw_grad = np.empty((n, 3), dtype=np.float32)
        update = np.empty((n, 3), dtype=np.float32)
        log_scale = np.empty((1, 3), dtype=np.float32)
        pin_u8 = (
            pinned.view(np.uint8)
            if (pinned.dtype == np.bool_ and pinned.flags.c_contiguous)
            else np.ascontiguousarray(pinned, dtype=np.uint8)
        )
        w_ptrs = self._weight_ptrs(net)

        rc = self.lib.nedo_gpu_network_forward_d1(
            int(mesh_id or id(graph)), int(id(net)),
            n, net.width, len(graph.neighbors),
            self._f32(grad),
            self._f32(history.last_gradient),
            self._f32(history.last_update),
            self._f32(history.log_scale),
            pin_u8.ctypes.data_as(_C_U8_P),
            self._i32(graph.neighbors),
            self._i32(graph.row_ptr),
            *w_ptrs,
            self._f32(raw_grad),
            self._f32(update),
            self._f32(log_scale),
        )
        if rc != 0:
            raise RuntimeError(f"显卡执行神经网络失败，错误码为 {rc}。")
        return update, History(raw_grad, update, log_scale)

    def stitch_gradient(
        self,
        x: np.ndarray,
        stitch_indices: np.ndarray,
        stitch_ratios: np.ndarray,
        stiffness: float,
        grad: np.ndarray,
    ) -> None:
        if len(stitch_indices) == 0 or stiffness <= 0.0:
            return
        self.lib.nedo_stitch_grad(
            self._f32(x), len(stitch_indices),
            self._i32(stitch_indices), self._f32(stitch_ratios),
            float(stiffness), self._f32(grad),
        )

    def wind_force(
        self,
        x: np.ndarray,
        faces: np.ndarray,
        wind_dir: np.ndarray,
        wind_strength: float,
        out_force: np.ndarray,
    ) -> None:
        self.lib.nedo_wind_force(
            len(x), self._f32(x), len(faces), self._i32(faces),
            self._f32(wind_dir), float(wind_strength), self._f32(out_force),
        )

    def gpu_solve_substep(
        self,
        mesh_id: int,
        geom_version: int,
        net: LearnedOptimizer,
        graph: MeshGraph,
        is_volumetric: bool,
        iterations: int,
        candidate: np.ndarray,
        inertial: np.ndarray,
        current: np.ndarray,
        history: History,
        mass: np.ndarray,
        pinned: np.ndarray,
        pin_target_full: np.ndarray | None,
        faces: np.ndarray | None,
        dm_inv: np.ndarray | None,
        area: np.ndarray | None,
        hinges: np.ndarray | None,
        bending_weight: np.ndarray | None,
        cloth_mu: float,
        cloth_bulk: float,
        cloth_slope: float,
        tets: np.ndarray | None,
        tet_dm_inv: np.ndarray | None,
        tet_volume: np.ndarray | None,
        tet_mu: float,
        tet_lam: float,
        dt: float,
        gravity_vec: np.ndarray,
        body_points: np.ndarray | None,
        body_disp: np.ndarray | None,
        body_normals: np.ndarray | None,
        body_radius: float,
        body_stiffness: float,
        friction: float,
        friction_eps: float,
    ) -> bool:
        if not self.has_gpu or not self.supports_network(net) or net.width > 512:
            return False

        if body_points is not None and body_points.size > 0:
            if body_points.ndim == 2:
                bp = np.ascontiguousarray(body_points[:, None, :], dtype=np.float32)
                bd = np.ascontiguousarray(body_disp[:, None, :], dtype=np.float32)
                bn = np.ascontiguousarray(body_normals[:, None, :], dtype=np.float32)
                k = 1
            else:
                bp = body_points if (body_points.dtype == np.float32 and body_points.flags.c_contiguous) else np.ascontiguousarray(body_points, dtype=np.float32)
                bd = body_disp if (body_disp.dtype == np.float32 and body_disp.flags.c_contiguous) else np.ascontiguousarray(body_disp, dtype=np.float32)
                bn = body_normals if (body_normals.dtype == np.float32 and body_normals.flags.c_contiguous) else np.ascontiguousarray(body_normals, dtype=np.float32)
                k = bp.shape[1]
        else:
            bp = bd = bn = None
            k = 0

        pin_u8 = (
            pinned.view(np.uint8)
            if (pinned.dtype == np.bool_ and pinned.flags.c_contiguous)
            else np.ascontiguousarray(pinned, dtype=np.uint8)
        )
        has_pins = 1 if (pin_target_full is not None and pin_target_full.size > 0) else 0
        rc = self.lib.nedo_gpu_solve_substep_d1(
            int(mesh_id), int(geom_version), int(id(net)),
            1 if is_volumetric else 0, int(iterations),
            len(candidate), net.width, len(graph.neighbors),
            self._f32(candidate), self._f32(inertial), self._f32(current),
            self._f32(history.last_gradient), self._f32(history.last_update), self._f32(history.log_scale),
            self._f32(mass), pin_u8.ctypes.data_as(_C_U8_P), has_pins, self._f32(pin_target_full),
            self._i32(graph.neighbors), self._i32(graph.row_ptr),
            0 if faces is None else len(faces), self._i32(faces), self._f32(dm_inv), self._f32(area),
            0 if hinges is None else len(hinges), self._i32(hinges), self._f32(bending_weight),
            float(cloth_mu), float(cloth_bulk), float(cloth_slope),
            0 if tets is None else len(tets), self._i32(tets), self._f32(tet_dm_inv), self._f32(tet_volume),
            float(tet_mu), float(tet_lam),
            float(dt), self._f32(gravity_vec),
            k, self._f32(bp), self._f32(bd), self._f32(bn),
            float(body_radius), float(body_stiffness), float(friction), float(friction_eps),
            *self._weight_ptrs(net),
        )
        return rc == 0

    def gpu_step_frame(
        self,
        mesh_id: int,
        geom_version: int,
        net: LearnedOptimizer,
        graph: MeshGraph,
        is_volumetric: bool,
        substeps: int,
        iterations: int,
        init_mode: int,
        positions: np.ndarray,
        velocity: np.ndarray,
        prev_velocity: np.ndarray,
        history: History,
        mass: np.ndarray,
        pinned: np.ndarray,
        pin_target_full: np.ndarray | None,
        faces: np.ndarray | None,
        dm_inv: np.ndarray | None,
        area: np.ndarray | None,
        hinges: np.ndarray | None,
        bending_weight: np.ndarray | None,
        cloth_mu: float,
        cloth_bulk: float,
        cloth_slope: float,
        tets: np.ndarray | None,
        tet_dm_inv: np.ndarray | None,
        tet_volume: np.ndarray | None,
        tet_mu: float,
        tet_lam: float,
        dt: float,
        damping_rate: float,
        gravity_mag: float,
        gravity_vec: np.ndarray,
    ) -> bool:
        if (
            not self.has_gpu
            or not self.supports_network(net)
            or net.width > 512
            or not hasattr(self.lib, "nedo_gpu_step_frame_d1")
        ):
            return False
        pin_u8 = (
            pinned.view(np.uint8)
            if (pinned.dtype == np.bool_ and pinned.flags.c_contiguous)
            else np.ascontiguousarray(pinned, dtype=np.uint8)
        )
        has_pins = 1 if (pin_target_full is not None and pin_target_full.size > 0) else 0
        rc = self.lib.nedo_gpu_step_frame_d1(
            int(mesh_id), int(geom_version), int(id(net)),
            1 if is_volumetric else 0, int(substeps), int(iterations), int(init_mode),
            len(positions), net.width, len(graph.neighbors),
            self._f32(positions), self._f32(velocity), self._f32(prev_velocity),
            self._f32(history.last_gradient), self._f32(history.last_update), self._f32(history.log_scale),
            self._f32(mass), pin_u8.ctypes.data_as(_C_U8_P), has_pins, self._f32(pin_target_full),
            self._i32(graph.neighbors), self._i32(graph.row_ptr),
            0 if faces is None else len(faces), self._i32(faces), self._f32(dm_inv), self._f32(area),
            0 if hinges is None else len(hinges), self._i32(hinges), self._f32(bending_weight),
            float(cloth_mu), float(cloth_bulk), float(cloth_slope),
            0 if tets is None else len(tets), self._i32(tets), self._f32(tet_dm_inv), self._f32(tet_volume),
            float(tet_mu), float(tet_lam),
            float(dt), float(damping_rate), float(gravity_mag), self._f32(gravity_vec),
            *self._weight_ptrs(net),
        )
        return rc == 0

    def gpu_step_frame_v2(
        self,
        mesh_id: int,
        geom_version: int,
        net: LearnedOptimizer,
        graph: MeshGraph,
        is_volumetric: bool,
        substeps: int,
        iterations: int,
        init_mode: int,
        positions: np.ndarray,
        velocity: np.ndarray,
        prev_velocity: np.ndarray,
        history: History,
        mass: np.ndarray,
        pinned: np.ndarray,
        pin_target_full: np.ndarray | None,
        faces: np.ndarray | None,
        dm_inv: np.ndarray | None,
        area: np.ndarray | None,
        edges: np.ndarray | None,
        vt_filter: np.ndarray | None,
        ee_filter: np.ndarray | None,
        hinges: np.ndarray | None,
        bending_weight: np.ndarray | None,
        cloth_mu: float,
        cloth_bulk: float,
        cloth_slope: float,
        tets: np.ndarray | None,
        tet_dm_inv: np.ndarray | None,
        tet_volume: np.ndarray | None,
        tet_mu: float,
        tet_lam: float,
        dt: float,
        damping_rate: float,
        gravity_mag: float,
        gravity_vec: np.ndarray,
        use_gpu_colliders: bool,
        body_radius: float,
        body_stiffness: float,
        friction: float,
        friction_eps: float,
        enable_self_collision: bool,
        enable_dat: bool,
        sc_radius: float,
        sc_stiffness: float,
        sc_friction: float,
        query_radius: float,
        dat_gamma: float,
        edge_eps: float,
    ) -> bool:
        if (
            not self.has_gpu
            or not self.supports_network(net)
            or net.width > 512
            or not hasattr(self.lib, "nedo_gpu_step_frame_v2")
        ):
            return False
        pin_u8 = (
            pinned.view(np.uint8)
            if (pinned.dtype == np.bool_ and pinned.flags.c_contiguous)
            else np.ascontiguousarray(pinned, dtype=np.uint8)
        )
        has_pins = 1 if (pin_target_full is not None and pin_target_full.size > 0) else 0
        rc = self.lib.nedo_gpu_step_frame_v2(
            int(mesh_id), int(geom_version), int(id(net)),
            1 if is_volumetric else 0, int(substeps), int(iterations), int(init_mode),
            len(positions), net.width, len(graph.neighbors),
            self._f32(positions), self._f32(velocity), self._f32(prev_velocity),
            self._f32(history.last_gradient), self._f32(history.last_update), self._f32(history.log_scale),
            self._f32(mass), pin_u8.ctypes.data_as(_C_U8_P), has_pins, self._f32(pin_target_full),
            self._i32(graph.neighbors), self._i32(graph.row_ptr),
            0 if faces is None else len(faces), self._i32(faces), self._f32(dm_inv), self._f32(area),
            0 if edges is None else len(edges), self._i32(edges),
            0 if vt_filter is None else len(vt_filter), self._i64(vt_filter),
            0 if ee_filter is None else len(ee_filter), self._i64(ee_filter),
            0 if hinges is None else len(hinges), self._i32(hinges), self._f32(bending_weight),
            float(cloth_mu), float(cloth_bulk), float(cloth_slope),
            0 if tets is None else len(tets), self._i32(tets), self._f32(tet_dm_inv), self._f32(tet_volume),
            float(tet_mu), float(tet_lam),
            float(dt), float(damping_rate), float(gravity_mag), self._f32(gravity_vec),
            1 if use_gpu_colliders else 0, float(body_radius), float(body_stiffness), float(friction), float(friction_eps),
            1 if enable_self_collision else 0, 1 if enable_dat else 0,
            float(sc_radius), float(sc_stiffness), float(sc_friction),
            float(query_radius), float(dat_gamma), float(edge_eps),
            *self._weight_ptrs(net),
        )
        return rc == 0

    def gpu_step_frame_v3(
        self,
        mesh_id: int,
        geom_version: int,
        state_version: int,
        net: LearnedOptimizer,
        graph: MeshGraph,
        is_volumetric: bool,
        substeps: int,
        iterations: int,
        init_mode: int,
        reuse_contacts: bool,
        readback_full: bool,
        positions: np.ndarray,
        velocity: np.ndarray,
        prev_velocity: np.ndarray,
        history: History,
        mass: np.ndarray,
        pinned: np.ndarray,
        pin_prev_full: np.ndarray | None,
        pin_curr_full: np.ndarray | None,
        faces: np.ndarray | None,
        dm_inv: np.ndarray | None,
        area: np.ndarray | None,
        edges: np.ndarray | None,
        vt_filter: np.ndarray | None,
        ee_filter: np.ndarray | None,
        hinges: np.ndarray | None,
        bending_weight: np.ndarray | None,
        stitch_indices: np.ndarray | None,
        stitch_ratios: np.ndarray | None,
        stitch_stiffness: float,
        cloth_mu: float,
        cloth_bulk: float,
        cloth_slope: float,
        tets: np.ndarray | None,
        tet_dm_inv: np.ndarray | None,
        tet_volume: np.ndarray | None,
        tet_mu: float,
        tet_lam: float,
        dt: float,
        damping_rate: float,
        gravity_mag: float,
        gravity_vec: np.ndarray,
        wind_dir: np.ndarray | None,
        wind_strength: float,
        use_gpu_colliders: bool,
        body_radius: float,
        body_stiffness: float,
        friction: float,
        friction_eps: float,
        enable_self_collision: bool,
        enable_dat: bool,
        sc_radius: float,
        sc_stiffness: float,
        sc_friction: float,
        query_radius: float,
        dat_gamma: float,
        edge_eps: float,
    ) -> bool:
        if (
            not self.has_gpu
            or not self.supports_network(net)
            or net.width > 512
            or not hasattr(self.lib, "nedo_gpu_step_frame_v3")
        ):
            return False
        pin_u8 = (
            pinned.view(np.uint8)
            if (pinned.dtype == np.bool_ and pinned.flags.c_contiguous)
            else np.ascontiguousarray(pinned, dtype=np.uint8)
        )
        has_pins = 1 if (pin_curr_full is not None and pin_curr_full.size > 0) else 0
        effective_readback_full = bool(readback_full) or not self.has_gpu_release_mesh
        rc = self.lib.nedo_gpu_step_frame_v3(
            int(mesh_id), int(geom_version), int(state_version), int(id(net)),
            1 if is_volumetric else 0, int(substeps), int(iterations), int(init_mode),
            1 if reuse_contacts else 0, 1 if effective_readback_full else 0,
            len(positions), net.width, len(graph.neighbors),
            self._f32(positions), self._f32(velocity), self._f32(prev_velocity),
            self._f32(history.last_gradient), self._f32(history.last_update), self._f32(history.log_scale),
            self._f32(mass), pin_u8.ctypes.data_as(_C_U8_P), has_pins,
            self._f32(pin_prev_full if pin_prev_full is not None else pin_curr_full),
            self._f32(pin_curr_full),
            self._i32(graph.neighbors), self._i32(graph.row_ptr),
            0 if faces is None else len(faces), self._i32(faces), self._f32(dm_inv), self._f32(area),
            0 if edges is None else len(edges), self._i32(edges),
            0 if vt_filter is None else len(vt_filter), self._i64(vt_filter),
            0 if ee_filter is None else len(ee_filter), self._i64(ee_filter),
            0 if hinges is None else len(hinges), self._i32(hinges), self._f32(bending_weight),
            0 if stitch_indices is None else len(stitch_indices),
            self._i32(stitch_indices), self._f32(stitch_ratios), float(stitch_stiffness),
            float(cloth_mu), float(cloth_bulk), float(cloth_slope),
            0 if tets is None else len(tets), self._i32(tets), self._f32(tet_dm_inv), self._f32(tet_volume),
            float(tet_mu), float(tet_lam),
            float(dt), float(damping_rate), float(gravity_mag), self._f32(gravity_vec),
            self._f32(wind_dir), float(wind_strength),
            1 if use_gpu_colliders else 0, float(body_radius), float(body_stiffness), float(friction), float(friction_eps),
            1 if enable_self_collision else 0, 1 if enable_dat else 0,
            float(sc_radius), float(sc_stiffness), float(sc_friction),
            float(query_radius), float(dat_gamma), float(edge_eps),
            *self._weight_ptrs(net),
        )
        return rc == 0

    def gpu_step_frame_v4(
        self,
        mesh_id: int,
        geom_version: int,
        state_version: int,
        net: LearnedOptimizer,
        graph: MeshGraph,
        num_cloth_verts: int,
        num_cloth_faces: int,
        substeps: int,
        iterations: int,
        init_mode: int,
        reuse_contacts: bool,
        readback_full: bool,
        positions: np.ndarray,
        velocity: np.ndarray,
        prev_velocity: np.ndarray,
        history: History,
        log_scale6: np.ndarray,
        mass: np.ndarray,
        pinned: np.ndarray,
        pin_prev_full: np.ndarray | None,
        pin_curr_full: np.ndarray | None,
        faces: np.ndarray | None,
        dm_inv: np.ndarray | None,
        area: np.ndarray | None,
        cloth_face_mat: np.ndarray | None,
        edges: np.ndarray | None,
        vt_filter: np.ndarray | None,
        ee_filter: np.ndarray | None,
        hinges: np.ndarray | None,
        bending_weight: np.ndarray | None,
        stitch_indices: np.ndarray | None,
        stitch_ratios: np.ndarray | None,
        stitch_stiffness: float,
        cloth_mu: float,
        cloth_bulk: float,
        cloth_slope: float,
        tets: np.ndarray | None,
        tet_dm_inv: np.ndarray | None,
        tet_volume: np.ndarray | None,
        tet_lame: np.ndarray | None,
        tet_mu: float,
        tet_lam: float,
        dt: float,
        damping_rate: float,
        gravity_mag: float,
        gravity_vec: np.ndarray,
        wind_dir: np.ndarray | None,
        wind_strength: float,
        use_gpu_colliders: bool,
        body_radius: float,
        body_stiffness: float,
        friction: float,
        friction_eps: float,
        enable_self_collision: bool,
        enable_dat: bool,
        sc_radius: float,
        sc_stiffness: float,
        sc_friction: float,
        query_radius: float,
        dat_gamma: float,
        edge_eps: float,
    ) -> bool:
        if (
            not self.has_gpu
            or not self.supports_network(net)
            or net.width > 512
            or not hasattr(self.lib, "nedo_gpu_step_frame_v4")
        ):
            return False
        pin_u8 = (
            pinned.view(np.uint8)
            if (pinned.dtype == np.bool_ and pinned.flags.c_contiguous)
            else np.ascontiguousarray(pinned, dtype=np.uint8)
        )
        has_pins = 1 if (pin_curr_full is not None and pin_curr_full.size > 0) else 0
        effective_readback_full = bool(readback_full) or not self.has_gpu_release_mesh
        rc = self.lib.nedo_gpu_step_frame_v4(
            int(mesh_id), int(geom_version), int(state_version), int(id(net)),
            int(num_cloth_verts), int(num_cloth_faces),
            int(substeps), int(iterations), int(init_mode),
            1 if reuse_contacts else 0, 1 if effective_readback_full else 0,
            len(positions), net.width, len(graph.neighbors),
            self._f32(positions), self._f32(velocity), self._f32(prev_velocity),
            self._f32(history.last_gradient), self._f32(history.last_update), self._f32(log_scale6),
            self._f32(mass), pin_u8.ctypes.data_as(_C_U8_P), has_pins,
            self._f32(pin_prev_full if pin_prev_full is not None else pin_curr_full),
            self._f32(pin_curr_full),
            self._i32(graph.neighbors), self._i32(graph.row_ptr),
            0 if faces is None else len(faces), self._i32(faces), self._f32(dm_inv), self._f32(area),
            self._f32(cloth_face_mat),
            0 if edges is None else len(edges), self._i32(edges),
            0 if vt_filter is None else len(vt_filter), self._i64(vt_filter),
            0 if ee_filter is None else len(ee_filter), self._i64(ee_filter),
            0 if hinges is None else len(hinges), self._i32(hinges), self._f32(bending_weight),
            0 if stitch_indices is None else len(stitch_indices),
            self._i32(stitch_indices), self._f32(stitch_ratios), float(stitch_stiffness),
            float(cloth_mu), float(cloth_bulk), float(cloth_slope),
            0 if tets is None else len(tets), self._i32(tets), self._f32(tet_dm_inv), self._f32(tet_volume),
            self._f32(tet_lame), float(tet_mu), float(tet_lam),
            float(dt), float(damping_rate), float(gravity_mag), self._f32(gravity_vec),
            self._f32(wind_dir), float(wind_strength),
            1 if use_gpu_colliders else 0, float(body_radius), float(body_stiffness), float(friction), float(friction_eps),
            1 if enable_self_collision else 0, 1 if enable_dat else 0,
            float(sc_radius), float(sc_stiffness), float(sc_friction),
            float(query_radius), float(dat_gamma), float(edge_eps),
            *self._weight_ptrs(net),
        )
        if rc == -2:
            raise RuntimeError("接触点过多，请增大网格间距或减少重叠裁片。")
        return rc == 0

    def retire_rigid_world(self, world_id: int) -> None:
        if self.lib is not None and hasattr(self.lib, "nedo_gpu_retire_rigid_world"):
            self.lib.nedo_gpu_retire_rigid_world(world_id)

    def release_unused(self) -> None:
        if self.lib is not None and hasattr(self.lib, "nedo_gpu_release_unused"):
            self.lib.nedo_gpu_release_unused()

    def gpu_release_mesh(self, mesh_id: int) -> bool:
        if (
            sys is None
            or sys.is_finalizing()
            or self._closed
            or self.lib is None
            or not self.has_gpu
            or not self.has_gpu_release_mesh
            or mesh_id <= 0
        ):
            return False
        try:
            return self.lib.nedo_gpu_release_mesh(int(mesh_id)) == 0
        except Exception:
            return False

    def gpu_set_grab(self, mesh_id: int, grab_tgt_k: np.ndarray | None) -> bool:
        if not self.has_gpu or not hasattr(self.lib, "nedo_gpu_set_grab"):
            return False
        if grab_tgt_k is None or grab_tgt_k.size == 0:
            return self.lib.nedo_gpu_set_grab(0, 0, None) == 0
        arr = np.ascontiguousarray(grab_tgt_k, dtype=np.float32)
        return self.lib.nedo_gpu_set_grab(int(mesh_id), int(arr.shape[0]), self._f32(arr)) == 0

    def gpu_set_tiny_diag(self, mesh_id: int, diag: np.ndarray | None) -> bool:
        if not self.has_gpu or not hasattr(self.lib, "nedo_gpu_set_tiny_diag"):
            return False
        if diag is None or diag.size == 0:
            return self.lib.nedo_gpu_set_tiny_diag(0, 0, None) == 0
        arr = np.ascontiguousarray(diag, dtype=np.float32)
        return self.lib.nedo_gpu_set_tiny_diag(int(mesh_id), int(arr.shape[0]), self._f32(arr)) == 0

    def gpu_set_no_self_body(self, mesh_id: int, geom_version: int, no_self_body: np.ndarray | None) -> bool:
        if not self.has_gpu or not hasattr(self.lib, "nedo_gpu_set_no_self_body"):
            return False
        if no_self_body is None or no_self_body.size == 0 or mesh_id == 0:
            return self.lib.nedo_gpu_set_no_self_body(0, 0, 0, None) == 0
        arr = (
            no_self_body
            if (no_self_body.dtype == np.int32 and no_self_body.flags.c_contiguous)
            else np.ascontiguousarray(no_self_body, dtype=np.int32)
        )
        return self.lib.nedo_gpu_set_no_self_body(
            int(mesh_id), int(geom_version), int(arr.shape[0]), self._i32(arr)
        ) == 0


_CACHED_BACKEND: NativeBackend | None = None
_TRIED_LOAD = False


def peek_native_backend() -> NativeBackend | None:
    """Return already-loaded NativeBackend without blocking UI draw() with DLL/OpenCL init."""
    return _CACHED_BACKEND


def get_native_backend(force_reload: bool = False) -> NativeBackend | None:
    global _CACHED_BACKEND, _TRIED_LOAD
    if _CACHED_BACKEND is not None and not force_reload:
        return _CACHED_BACKEND
    if _TRIED_LOAD and not force_reload:
        return None
    _TRIED_LOAD = True
    path = native_lib_path()
    if not path.is_file():
        return None
    try:
        _CACHED_BACKEND = NativeBackend(path)
        return _CACHED_BACKEND
    except Exception:
        return None


def require_native_backend() -> NativeBackend:
    """AC9 ships the built DLL. Rebuilding is an explicit developer action."""
    backend = get_native_backend()
    if backend is None:
        raise RuntimeError("无法加载 NeDO 的 64 位动态库，请重新安装织岚并重启 Blender。")
    return backend
