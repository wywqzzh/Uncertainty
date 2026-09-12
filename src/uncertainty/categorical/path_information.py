"""Exact node-value / optimal-path joint probabilities and mutual information."""

from __future__ import annotations

import math
import ctypes
import hashlib
import os
import platform
import shlex
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import config as numba_config, njit


@njit(cache=True)
def node_path_joint_probabilities(beliefs: np.ndarray, paths: np.ndarray) -> np.ndarray:
    """Return J[node, value, path] with shape (14, 6, 8).

    Beliefs are normalized independent-node probabilities for values 1..6.
    Paths use TaskGeometry's grouped (8, 3) order and external node IDs 1..14.
    Each latent value assignment splits mass uniformly among optimal paths.
    """
    # Outcome 0/1: only the left/right leaf wins; outcome 2: both tie.
    leaf_outcomes = np.zeros((4, 7, 3), dtype=np.float64)
    branch_outcomes = np.zeros((4, 13, 3), dtype=np.float64)
    branch_below = np.zeros((4, 13), dtype=np.float64)
    leaf_below = np.zeros((8, 7), dtype=np.float64)
    for branch in range(4):
        left, right = paths[2 * branch, 2] - 1, paths[2 * branch + 1, 2] - 1
        parent = paths[2 * branch, 1] - 1
        left_below, right_below = 0.0, 0.0
        for leaf_value in range(1, 7):
            left_prob, right_prob = beliefs[left, leaf_value - 1], beliefs[right, leaf_value - 1]
            leaf_below[2 * branch, leaf_value], leaf_below[2 * branch + 1, leaf_value] = (
                left_below,
                right_below,
            )
            win, other_win, tie = left_prob * right_below, right_prob * left_below, left_prob * right_prob
            (
                leaf_outcomes[branch, leaf_value, 0],
                leaf_outcomes[branch, leaf_value, 1],
                leaf_outcomes[branch, leaf_value, 2],
            ) = (win, other_win, tie)
            left_below += left_prob
            right_below += right_prob
            for value in range(1, 7):
                value_prob = beliefs[parent, value - 1]
                branch_outcomes[branch, value + leaf_value, 0] += value_prob * win
                branch_outcomes[branch, value + leaf_value, 1] += value_prob * other_win
                branch_outcomes[branch, value + leaf_value, 2] += value_prob * tie
        below = 0.0
        for score in range(2, 13):
            branch_below[branch, score] = below
            below += (
                branch_outcomes[branch, score, 0]
                + branch_outcomes[branch, score, 1]
                + branch_outcomes[branch, score, 2]
            )

    # Membership includes a path whenever it ties for best, without dividing
    # by the tie count. The outside weights apply the global tie correction.
    subtree_mass = np.zeros((2, 13, 5), dtype=np.float64)
    subtree_membership = np.zeros((2, 13, 5, 4), dtype=np.float64)
    root_mass = np.zeros((2, 19, 5), dtype=np.float64)
    root_membership = np.zeros((2, 19, 5, 4), dtype=np.float64)
    root_below = np.zeros((2, 19), dtype=np.float64)
    for side in range(2):
        root = paths[4 * side, 0] - 1
        left, right = 2 * side, 2 * side + 1
        for score in range(2, 13):
            left_win, right_win, left_tie = (
                branch_outcomes[left, score, 0],
                branch_outcomes[left, score, 1],
                branch_outcomes[left, score, 2],
            )
            sibling_left, sibling_right, sibling_tie = (
                branch_outcomes[right, score, 0],
                branch_outcomes[right, score, 1],
                branch_outcomes[right, score, 2],
            )
            left_unique, right_unique = left_win + right_win, sibling_left + sibling_right
            left_below, right_below = branch_below[left, score], branch_below[right, score]
            subtree_mass[side, score, 1] = left_unique * right_below + right_unique * left_below
            subtree_mass[side, score, 2] = (
                left_tie * right_below + sibling_tie * left_below + left_unique * right_unique
            )
            subtree_mass[side, score, 3] = left_tie * right_unique + sibling_tie * left_unique
            subtree_mass[side, score, 4] = left_tie * sibling_tie
            subtree_membership[side, score, 1, 0], subtree_membership[side, score, 1, 1] = (
                left_win * right_below,
                right_win * right_below,
            )
            subtree_membership[side, score, 1, 2], subtree_membership[side, score, 1, 3] = (
                sibling_left * left_below,
                sibling_right * left_below,
            )
            subtree_membership[side, score, 2, 0], subtree_membership[side, score, 2, 1] = (
                left_tie * right_below + left_win * right_unique,
                left_tie * right_below + right_win * right_unique,
            )
            subtree_membership[side, score, 2, 2], subtree_membership[side, score, 2, 3] = (
                sibling_tie * left_below + sibling_left * left_unique,
                sibling_tie * left_below + sibling_right * left_unique,
            )
            subtree_membership[side, score, 3, 0], subtree_membership[side, score, 3, 1] = (
                left_tie * right_unique + left_win * sibling_tie,
                left_tie * right_unique + right_win * sibling_tie,
            )
            subtree_membership[side, score, 3, 2], subtree_membership[side, score, 3, 3] = (
                sibling_tie * left_unique + sibling_left * left_tie,
                sibling_tie * left_unique + sibling_right * left_tie,
            )
            for path in range(4):
                subtree_membership[side, score, 4, path] = left_tie * sibling_tie
            for value in range(1, 7):
                value_prob = beliefs[root, value - 1]
                for ties in range(1, 5):
                    root_mass[side, score + value, ties] += value_prob * subtree_mass[side, score, ties]
                    for path in range(4):
                        root_membership[side, score + value, ties, path] += (
                            value_prob * subtree_membership[side, score, ties, path]
                        )
        below = 0.0
        for score in range(3, 19):
            root_below[side, score] = below
            for ties in range(1, 5):
                below += root_mass[side, score, ties]

    joint = np.zeros((14, 6, 8), dtype=np.float64)
    win_weights = np.zeros((19, 5), dtype=np.float64)
    other_weights = np.zeros((19, 5, 4), dtype=np.float64)
    subtree_win = np.zeros((13, 5), dtype=np.float64)
    subtree_other = np.zeros((13, 5, 4), dtype=np.float64)
    # Reuse outside weights for all paths at once. A branch's own paths share
    # one winning weight; its six external paths need only the branch tie count.
    branch_win = np.zeros((13, 3), dtype=np.float64)
    branch_other = np.zeros((13, 3, 6), dtype=np.float64)
    leaf_win = np.zeros((7, 3), dtype=np.float64)
    leaf_other = np.zeros((7, 3, 6), dtype=np.float64)
    above = np.zeros(6, dtype=np.float64)
    above_winners = np.zeros(4, dtype=np.float64)
    inverse_ties = np.zeros(9, dtype=np.float64)
    for ties in range(1, 9):
        inverse_ties[ties] = 1.0 / ties
    left_above = np.zeros(6, dtype=np.float64)
    right_above = np.zeros(6, dtype=np.float64)
    for side in range(2):
        root = paths[4 * side, 0] - 1
        other = 1 - side
        own_offset, other_offset = 4 * side, 4 * other
        above_winners.fill(0.0)
        for score in range(18, 2, -1):
            for ties in range(1, 5):
                win = root_below[other, score] * inverse_ties[ties]
                for path in range(4):
                    other_weights[score, ties, path] = above_winners[path]
                for other_ties in range(1, 5):
                    inverse = inverse_ties[ties + other_ties]
                    win += root_mass[other, score, other_ties] * inverse
                    for path in range(4):
                        other_weights[score, ties, path] += (
                            root_membership[other, score, other_ties, path] * inverse
                        )
                win_weights[score, ties] = win
            for other_ties in range(1, 5):
                for path in range(4):
                    above_winners[path] += (
                        root_membership[other, score, other_ties, path] * inverse_ties[other_ties]
                    )
        subtree_win.fill(0.0)
        subtree_other.fill(0.0)
        for score in range(2, 13):
            for value in range(1, 7):
                value_prob = beliefs[root, value - 1]
                for ties in range(1, 5):
                    win = value_prob * win_weights[score + value, ties]
                    subtree_win[score, ties] += win
                    for path in range(4):
                        joint[root, value - 1, own_offset + path] += (
                            subtree_membership[side, score, ties, path] * win
                        )
                        other_win = value_prob * other_weights[score + value, ties, path]
                        subtree_other[score, ties, path] += other_win
                        joint[root, value - 1, other_offset + path] += (
                            subtree_mass[side, score, ties] * other_win
                        )
        for local in range(2):
            branch = 2 * side + local
            sibling = 2 * side + 1 - local
            parent = paths[2 * branch, 1] - 1
            left, right = paths[2 * branch, 2] - 1, paths[2 * branch + 1, 2] - 1
            own = 2 * branch
            sib = 2 * sibling
            above.fill(0.0)
            for score in range(12, 1, -1):
                sibling_left, sibling_right, sibling_tie = (
                    branch_outcomes[sibling, score, 0],
                    branch_outcomes[sibling, score, 1],
                    branch_outcomes[sibling, score, 2],
                )
                right_unique = sibling_left + sibling_right
                right_below = branch_below[sibling, score]
                for ties in range(1, 3):
                    branch_win[score, ties] = (
                        right_below * subtree_win[score, ties]
                        + right_unique * subtree_win[score, ties + 1]
                        + sibling_tie * subtree_win[score, ties + 2]
                    )
                    branch_other[score, ties, 0] = (
                        above[0]
                        + sibling_left * subtree_win[score, ties + 1]
                        + sibling_tie * subtree_win[score, ties + 2]
                    )
                    branch_other[score, ties, 1] = (
                        above[1]
                        + sibling_right * subtree_win[score, ties + 1]
                        + sibling_tie * subtree_win[score, ties + 2]
                    )
                    for path in range(4):
                        branch_other[score, ties, 2 + path] = (
                            above[2 + path]
                            + right_below * subtree_other[score, ties, path]
                            + right_unique * subtree_other[score, ties + 1, path]
                            + sibling_tie * subtree_other[score, ties + 2, path]
                        )
                above[0] += sibling_left * subtree_win[score, 1] + sibling_tie * subtree_win[score, 2]
                above[1] += sibling_right * subtree_win[score, 1] + sibling_tie * subtree_win[score, 2]
                for path in range(4):
                    above[2 + path] += (
                        right_unique * subtree_other[score, 1, path]
                        + sibling_tie * subtree_other[score, 2, path]
                    )
            leaf_win.fill(0.0)
            leaf_other.fill(0.0)
            for leaf_value in range(1, 7):
                left_win, right_win, tie = (
                    leaf_outcomes[branch, leaf_value, 0],
                    leaf_outcomes[branch, leaf_value, 1],
                    leaf_outcomes[branch, leaf_value, 2],
                )
                unique = left_win + right_win
                for value in range(1, 7):
                    value_prob = beliefs[parent, value - 1]
                    score = value + leaf_value
                    win_unique, win_tied = (
                        value_prob * branch_win[score, 1],
                        value_prob * branch_win[score, 2],
                    )
                    leaf_win[leaf_value, 1] += win_unique
                    leaf_win[leaf_value, 2] += win_tied
                    joint[parent, value - 1, own] += left_win * win_unique + tie * win_tied
                    joint[parent, value - 1, own + 1] += right_win * win_unique + tie * win_tied
                    for path in range(6):
                        other_unique, other_tied = (
                            value_prob * branch_other[score, 1, path],
                            value_prob * branch_other[score, 2, path],
                        )
                        leaf_other[leaf_value, 1, path] += other_unique
                        leaf_other[leaf_value, 2, path] += other_tied
                        target = sib + path if path < 2 else other_offset + path - 2
                        joint[parent, value - 1, target] += unique * other_unique + tie * other_tied
            left_wins_above, right_wins_above = 0.0, 0.0
            left_above.fill(0.0)
            right_above.fill(0.0)
            for leaf_value in range(6, 0, -1):
                left_prob, right_prob = beliefs[left, leaf_value - 1], beliefs[right, leaf_value - 1]
                left_below, right_below = (
                    leaf_below[2 * branch, leaf_value],
                    leaf_below[2 * branch + 1, leaf_value],
                )
                win_unique, win_tied = leaf_win[leaf_value, 1], leaf_win[leaf_value, 2]
                joint[left, leaf_value - 1, own] = left_prob * (
                    right_below * win_unique + right_prob * win_tied
                )
                joint[left, leaf_value - 1, own + 1] = left_prob * (right_wins_above + right_prob * win_tied)
                joint[right, leaf_value - 1, own] = right_prob * (left_wins_above + left_prob * win_tied)
                joint[right, leaf_value - 1, own + 1] = right_prob * (
                    left_below * win_unique + left_prob * win_tied
                )
                for path in range(6):
                    target = sib + path if path < 2 else other_offset + path - 2
                    other_unique, other_tied = (
                        leaf_other[leaf_value, 1, path],
                        leaf_other[leaf_value, 2, path],
                    )
                    joint[left, leaf_value - 1, target] = left_prob * (
                        right_below * other_unique + right_prob * other_tied + right_above[path]
                    )
                    joint[right, leaf_value - 1, target] = right_prob * (
                        left_below * other_unique + left_prob * other_tied + left_above[path]
                    )
                    left_above[path] += left_prob * other_unique
                    right_above[path] += right_prob * other_unique
                left_wins_above += left_prob * win_unique
                right_wins_above += right_prob * win_unique
    return joint


@njit(cache=True)
def _fill_path_mutual_information(
    beliefs: np.ndarray,
    paths: np.ndarray,
    information: np.ndarray,
) -> None:
    """Fill normalized node/path mutual information without allocating its output."""
    joint = node_path_joint_probabilities(beliefs, paths)
    path_probabilities = np.zeros(8, dtype=np.float64)
    for value in range(6):
        for path in range(8):
            path_probabilities[path] += joint[0, value, path]
    log_paths = np.zeros(8, dtype=np.float64)
    for path in range(8):
        if path_probabilities[path] > 0.0:
            log_paths[path] = math.log(path_probabilities[path])
    for node in range(14):
        information[node] = 0.0
        for value in range(6):
            if beliefs[node, value] == 0.0:
                continue
            log_belief = math.log(beliefs[node, value])
            for path in range(8):
                probability = joint[node, value, path]
                if probability > 0.0:
                    information[node] += probability * (math.log(probability) - log_belief - log_paths[path])
        information[node] /= math.log(8.0)
        if -1e-12 < information[node] < 0.0:
            information[node] = 0.0


@njit(cache=True)
def path_mutual_information(beliefs: np.ndarray, paths: np.ndarray) -> np.ndarray:
    """Return I(node value; optimal path) / log(8) for each of the 14 nodes."""
    information = np.empty(14, dtype=np.float64)
    _fill_path_mutual_information(beliefs, paths, information)
    return information


def validate_information_geometry(paths: np.ndarray) -> None:
    """The native algorithm specializes the task's node and path order."""
    expected = np.array([
        [1, 3, 7], [1, 3, 8], [1, 4, 9], [1, 4, 10],
        [2, 5, 11], [2, 5, 12], [2, 6, 13], [2, 6, 14],
    ])
    if not np.array_equal(paths, expected):
        raise ValueError("Batched path information requires the canonical task paths and node order.")


@njit(cache=True)
def _reference_information_batch(beliefs: np.ndarray, out: np.ndarray) -> None:
    paths = np.array([
        [1, 3, 7], [1, 3, 8], [1, 4, 9], [1, 4, 10],
        [2, 5, 11], [2, 5, 12], [2, 6, 13], [2, 6, 14],
    ])
    for row in range(beliefs.shape[0]):
        _fill_path_mutual_information(beliefs[row], paths, out[row])


@lru_cache(maxsize=1)
def information_batch_kernel():
    """Load the single-thread SIMD kernel once, or use Python in JIT debug mode.

    The internal caller supplies contiguous float64 (B,14,6)/(B,14) arrays.
    No compiler or native library is needed when path information is disabled.
    """
    if numba_config.DISABLE_JIT:
        return None, "python-reference"
    library = _native_library()
    function = library.fill_node_information
    function.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    function.restype = None
    library.node_information_lanes.restype = ctypes.c_int
    function.native_library = library
    return function, f"simd{library.node_information_lanes()}"


@lru_cache(maxsize=1)
def _native_library():
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise RuntimeError("Native path information requires Linux x86-64.")
    source = Path(__file__).with_name("node_mi.c")
    # Prefer the system toolchain so environment-specific compiler wrappers do not
    # change the native build.
    compiler = shlex.split(os.environ["CC"]) if os.environ.get("CC") else [
        shutil.which("cc", path=os.defpath) or "cc"
    ]
    version = subprocess.check_output([*compiler, "--version"], text=True)
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n", 1)[0]
    cpu = "\n".join(line for line in cpu.splitlines() if line.startswith(("model name", "flags")))
    flags = [
        "-O3",
        "-march=native",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-fno-signed-zeros",
        "-fassociative-math",
        "-ffp-contract=fast",
        "-fPIC",
        "-shared",
        "-Wl,-z,defs",
    ]
    links = ["-lm"]
    signature = source.read_bytes() + repr((compiler, version, cpu, platform.libc_ver(), flags, links)).encode()
    digest = hashlib.sha256(signature).hexdigest()[:20]
    cache = source.parent / ".cache"
    cache.mkdir(exist_ok=True)
    library_path = cache / f"node_mi_{digest}.so"
    if not library_path.exists():
        with tempfile.TemporaryDirectory(prefix="build_", dir=cache) as temporary:
            target = Path(temporary) / library_path.name
            result = subprocess.run(
                [*compiler, *flags, str(source), "-o", str(target), *links],
                capture_output=True, text=True, timeout=180,
            )
            if result.returncode:
                raise RuntimeError(f"Native MI build failed:\n{result.stderr}")
            target.replace(library_path)
    return ctypes.CDLL(str(library_path))


@lru_cache(maxsize=1)
def conditionals_batch_kernel():
    """Load the conditional-probability export without changing the MI ABI."""
    if numba_config.DISABLE_JIT:
        return None, "python-reference"
    library = _native_library()
    function = library.fill_node_conditionals
    function.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    function.restype = None
    library.node_information_lanes.restype = ctypes.c_int
    lanes = library.node_information_lanes()

    function.native_library = library
    return function, f"simd{lanes}"


@njit(cache=True)
def node_path_conditionals(beliefs: np.ndarray, paths: np.ndarray) -> np.ndarray:
    """Reference W[node,value,path], including zero-support conditioning values."""
    joint = node_path_joint_probabilities(beliefs, paths)
    for node in range(14):
        for value in range(6):
            if beliefs[node, value] > 0.0:
                joint[node, value] /= beliefs[node, value]
            else:
                fixed = beliefs.copy()
                fixed[node] = 0.0
                fixed[node, value] = 1.0
                conditioned = node_path_joint_probabilities(fixed, paths)
                joint[node, value] = conditioned[node, value]
    return joint


@njit(cache=True)
def fill_node_conditionals_batch(beliefs, out, native_function):
    """Fill a contiguous (B,14,6,8) workspace; B is bounded by the caller."""
    if native_function is None:
        paths = np.array([[1,3,7], [1,3,8], [1,4,9], [1,4,10],
                          [2,5,11], [2,5,12], [2,6,13], [2,6,14]])
        for row in range(beliefs.shape[0]):
            out[row] = node_path_conditionals(beliefs[row], paths)
    elif beliefs.shape[0]:
        native_function(beliefs.ctypes, out.ctypes, beliefs.shape[0])


@njit(cache=True)
def fill_path_information_batch(beliefs: np.ndarray, out: np.ndarray, native_function) -> None:
    """Pass the function pointer as an argument so Numba can cache replay code."""
    if native_function is None:
        _reference_information_batch(beliefs, out)
    elif beliefs.shape[0]:
        native_function(beliefs.ctypes, out.ctypes, beliefs.shape[0])
