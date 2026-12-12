# mola_kiss_icp_wrapper: AI agent context

## What this package is

A CLI, `mola-lidar-odometry-cli-kiss`, that runs KISS-ICP LiDAR odometry on any
MOLA dataset source (rawlog, ROS 1 and ROS 2 bags, KITTI, KITTI-360, MulRan,
Paris-Luco) and writes the trajectory as a TUM file. It is a baseline for
comparisons with MOLA's own odometry. See `README.md` for the options and how
they map to the KISS-ICP parameters.

## Layout

| path | what |
|---|---|
| `apps/mola-lidar-odometry-cli-kiss.cpp` | the whole wrapper; the dataset is replayed with `mola::OfflineReplay` (mola_kernel; a plain loop with older versions) into a small `RawDataConsumer` adapter that calls `RegisterFrame()` |
| `submodules/kiss-icp` | git submodule: KISS-ICP's C++ core, branch `v1.3.0-mola` of `MOLAorg/kiss-icp-optional-tbb`. Upstream code, do not reformat |

Each input flag exists only if its MOLA input package was found at build time
(CMake defines `HAVE_MOLA_INPUT_*`).

## Build and test

On the development server, in the shared colcon workspace:

```bash
cd ~/ros2_ws
colcon build --packages-select mola_kiss_icp_wrapper
colcon test --packages-select mola_kiss_icp_wrapper
colcon test-result --verbose
```

Elsewhere, clone with `--recurse-submodules` into the `src/` of a ROS 2 colcon
workspace, then:

```bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-up-to mola_kiss_icp_wrapper
colcon test --packages-select mola_kiss_icp_wrapper
```

Tests: a smoke test (`cli_help`: the CLI links, loads and parses its
arguments), and `regression_kitti_00_extract` (`test/*.sh`, needs
`mola_test_datasets` and `mola_input_rawlog`): one pose per scan of the 3-scan KITTI fragment, the last
one within 10 cm of the ground truth. CI: `.github/workflows/build-ros.yml` (colcon build and tests)
and `check-clang-format.yml` (only `apps/`).

## Code style

- clang-format-14 with the repo's `.clang-format`, on `apps/` only.
- Braces on every `if`/`for`/`while`, never one-line statements.
- One variable per declaration.
- Anonymous namespaces instead of `static` for file-local symbols.
- American spelling. No long dashes. Comments short and generic.

## Key dependencies

`mola_kernel`, `mp2p_icp` (`mp2p_icp_filters`), MRPT 3 (`mrpt_maps`; released
in rosdistro as `mrpt3`, MRPT 2.x is not supported), CLI11, and the optional
MOLA input packages. KISS-ICP needs TBB and Eigen; Sophus and robin-map are
fetched at configure time if not installed (CMake 3.24 or newer).

## ABI and versions

- A shared library would get the SOVERSION `MAJOR.MINOR` of `package.xml`, so a
  patch release must keep its ABI. Changing the layout of a public type or an
  exported signature needs a minor bump (`catkin_prepare_release --bump minor`).
  Today the package installs only the CLI.
- A `version_gte` in `package.xml` must never exceed the version in the
  dependency's own `package.xml`: the release pipeline cannot satisfy it.
- **Compatibility gates:** when code is gated by a header check, feature macro or version test (`__has_include`, `*_HAS_*`, `MRPT_VERSION >= ...`) only so it builds against dependency versions already released in the active ROS 2 distros, add it to "Compatibility gates" below (gate, dependency, first version with it, date). About once a month, check whether every active (non-EOL) ROS 2 distro ships that version (`ros/rosdistro` `<distro>/distribution.yaml`, then the binary sync); once all do, delete the fallback code and the entry.

## Compatibility gates

Last checked 2026-11-30, against the binary sync of humble, jazzy, kilted (active until its EOL is
announced) and lyrical, and rosdistro for rolling (no synced binaries for its platform yet).
MRPT is the `mrpt3` release: MRPT 3 is required, so tests against MRPT 2.x versions are dead code.

(`HAVE_MOLA_INPUT_*` marks optional inputs: not a gate.)

| Gate | Used in | Provided by | First version | Added | In all active distros |
|---|---|---|---|---|---|
| `__has_include(<mola_kernel/utils/OfflineReplay.h>)` (`MOLA_KISS_CLI_HAS_OFFLINE_REPLAY`) | `mola-lidar-odometry-cli-kiss.cpp` | mola_kernel | 3.9.0 | 2026-12-12 | no: jazzy (3.4.0) |
