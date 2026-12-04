# DeltaStream / MetaStream for the ORBIT mesh system

<p align="center">
  <img src="https://github.com/user-attachments/assets/b8cb1ed1-82bb-48f7-b439-09991be9dc59" />
</p>

## ORBIT dataset baseline

The supported path in this repository is dataset-only. It keeps the published
algorithms (full Draco point clouds for MetaStream; five-frame keyframes plus
MPEG-4 motion/removal/residual records for DeltaStream) but removes RealSense,
LiveScan3D and Cereal from the run path.

Convert the nine active `vstream.config.OBJECTS` sequences into four stable
640x480 RGB-D views and lossless reconstructed point clouds per object. The
converter uses every visible NVIDIA GPU (one persistent renderer per GPU),
batches the four cameras, parallelizes OBJ/texture loading and lossless output
on CPU workers, and resumes complete frames by default:

```shell
python -m baselines.DeltaStream.orbitstream.converter \
  --output-dir /data/orbit-rgbd
```

Each camera frame produces `rgb_*.png` (uint8 RGB), `depth_*.png` (uint16
millimetres), `points_*.npz`, and `points_*.ply`. The NPZ point-cloud file
contains packed float32 camera-space metre positions, uint8 RGB colors, and
uint32 source-pixel indices.
It is deliberately uncompressed/lossless so server input is fast and exact;
`manifest.json` records the format and fixed calibration. The server reads
these prepared clouds directly for MetaStream frames and DeltaStream residual
selection, so RGB-D reconstruction is outside the timed encoding/streaming run.

The binary PLY copy contains XYZ, RGB, and GPU-generated smooth normals
transformed into ORBIT world space and opens directly in MeshLab. The normals
allow MeshLab to shade the points consistently with the source mesh. The four
PLYs for a source frame are calibrated
partial views of the same object; import all four as layers to see the complete
multi-view cloud. They align spatially but are intentionally not deduplicated,
so overlapping surfaces may contain points from more than one camera.

For convenience, the converter also concatenates those four views into a
single MeshLab-ready file for every source frame:

```text
frames/<object>/combined/points_<frame>.ply
```

This combined file has the same world-space coordinates and vertex colors. It
retains overlapping points rather than applying a geometry-changing merge or
voxel filter.

The scientific baseline remains 640x480. For a separate higher-density
visualization dataset (four times as many candidate pixels), run:

```shell
python -m baselines.DeltaStream.orbitstream.converter \
  --output-dir /data/orbit-rgbd-hq \
  --width 1280 --height 960 --supersample 2
```

This changes the baseline input resolution and should therefore use a separate
output directory and be reported as a different experiment. In MeshLab, use
per-vertex color and increase the rendered point size if gaps remain. Disable
lighting when comparing the raw texture colors; the converter deliberately does
not apply a brightness or gamma boost to the scientific RGB values.

Useful controls are `--gpus all` (the default),
`--mesh-loaders-per-gpu`, `--io-workers-per-gpu`, `--png-compression`, and
`--supersample {1,2,4}`. Linear texture filtering is the quality default.
`--overwrite` regenerates existing triplets; without it, an interrupted run
continues from the artifacts already on disk. `conversion.json` reports the
actual source/camera rate, output bytes, point count, and per-stage totals.

Run either live baseline. `--workers` bounds preparation/encoding parallelism;
the server restores manifest order before its blocking TCP send and never drops
a dependency frame. If 36 streams miss 30 fps, `server_frames.jsonl` records the
achieved rate.

Build the small Draco helper once so the position/color quantization and the
original `SetSpeedOptions(7, 10)` are exact:

```shell
cmake -S baselines/DeltaStream -B baselines/DeltaStream/build
cmake --build baselines/DeltaStream/build -j
```

```shell
python -m baselines.DeltaStream.orbitstream.server \
  --mode deltastream \
  --dataset-manifest /data/orbit-rgbd/manifest.json \
  --port 12345 --fps 30 --workers 12 \
  --draco-encoder baselines/DeltaStream/build/orbitstream_draco_encoder \
  --output-dir system/Server/server_results/my_run
```

Set `pipeline` in the Quest override file to `mesh`, `metastream`, or
`deltastream` (or `vivo` for the ViVo server). Baseline modes use `baselineHost` and `baselinePort` for media
while retaining `serverUrl` for broadcast creation and telemetry. `mesh` is the
default and retains the existing ladder/MCKP implementation.

To give MetaStream and DeltaStream the same five-level, 4x4x4 tile policy as
ViVo, first prepare the shared tile catalogue (see `baselines/ViVo/readme.md`),
then run against the highest-level manifest:

```shell
python -m baselines.DeltaStream.orbitstream.server \
  --mode deltastream \
  --dataset-manifest datasets/ORBIT_datasets_rgbd/level_0/manifest.json \
  --ladder-root datasets/ORBIT_datasets_rgbd \
  --tile-catalog datasets/ORBIT_vivo_tiles/catalog.json \
  --abr-bandwidth-mbps 100 \
  --port 12345 --fps 30 --workers 36 \
  --draco-encoder baselines/DeltaStream/build/orbitstream_draco_encoder \
  --output-dir system/Server/server_results/deltastream-tiled
```

Use `--mode metastream` for MetaStream. The connection header publishes stable
tile bounds, point counts, and five prepared Draco sizes. The Quest client uses
its current world-space pose and `baselineAbrBandwidthMbps`; the shared ViVo selector applies
distance visibility, nested 60/90/120-degree view frusta, occlusion visibility,
then global density degradation until the capacity budget fits, and returns the
object/tile/representation map in feedback. MetaStream can
change the map each frame. DeltaStream changes it only at five-frame keyframes
and keeps every intervening dependency delta.

Every run writes the exact `packets.v4ds` byte stream. Replay and QoE evaluation
use the same protocol/reconstruction rules as Quest:

```shell
python -m baselines.DeltaStream.orbitstream.replay \
  --packets RUN/packets.v4ds --dataset-manifest /data/orbit-rgbd/manifest.json \
  --output-dir RUN/replay

python -m baselines.DeltaStream.orbitstream.evaluation \
  --packets RUN/packets.v4ds --dataset-manifest /data/orbit-rgbd/manifest.json \
  --presentations RUN/baseline_frames.jsonl --output RUN/baseline_qoe.jsonl
```

`python -m baselines.DeltaStream.orbitstream.summarize --output comparison.json
RUN...` produces comparable mesh/MetaStream/DeltaStream summaries.

## Legacy upstream capture implementation

The original code is retained below but excluded from default CMake builds. To
configure it explicitly, pass `-DDELTASTREAM_BUILD_LEGACY_CAPTURE=ON`. It still
has its upstream RealSense/Open3D/Cereal requirements and is not used by ORBIT.
This cloned directory has no obvious project-level license file; verify the
upstream license before redistributing the adapted baseline.

### OS Support
DeltaStream supports the following operating systems:
- Ubuntu 20.04

## Getting Started

### Prerequisites
`Open3D` and `Cereal` are required to build the project. 
The following steps will guide you through the installation of these dependencies.

#### Build Tools
Install system packages needed build the project.
```shell
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    apt-transport-https \
    g++ git wget curl \
    lsb-release zip unzip tar \
    software-properties-common \
    pkg-config autoconf automake libtool \
    libc++-dev libc++abi-dev libsystemd-dev \
    nasm libudev-dev libglu1-mesa-dev
```

Install CMake version 3.29 or higher if it's not installed already.
```shell
# Install the latest CMake version
sudo apt-get remove --purge --auto-remove cmake
wget -O - https://apt.kitware.com/keys/kitware-archive-latest.asc 2>/dev/null | gpg --dearmor - | sudo tee /etc/apt/trusted.gpg.d/kitware.gpg >/dev/null
sudo apt-add-repository "deb https://apt.kitware.com/ubuntu/ $(lsb_release -cs) main"
sudo apt-get update
sudo apt-get install kitware-archive-keyring -y
sudo rm /etc/apt/trusted.gpg.d/kitware.gpg
sudo apt-get update
sudo apt-get install cmake -y
```
If `sudo apt-get update` results in an error, try running the following command:
```shell
# Replace the 1A127079A92F09ED with the key in the error message
sudo apt-key adv --keyserver keyserver.ubuntu.com --recv-keys 1A127079A92F09ED
```

Install OpenCV as a system package.
```shell
sudo apt-get install libopencv-dev -y
```

Install Intel RealSense SDK as a system package.
```shell
sudo mkdir -p /etc/apt/keyrings
sudo curl -sSf https://librealsense.intel.com/Debian/librealsense.pgp | sudo tee /etc/apt/keyrings/librealsense.pgp > /dev/null
echo "deb [signed-by=/etc/apt/keyrings/librealsense.pgp] https://librealsense.intel.com/Debian/apt-repo `lsb_release -cs` main" | \
      sudo tee /etc/apt/sources.list.d/librealsense.list
sudo apt-get update
sudo apt-get install -y librealsense2-dev
```

#### Manually Installed Dependencies
```shell
cd /path/to/deltastream
mkdir libs
cd libs

# Open3D
wget https://github.com/isl-org/Open3D/releases/download/v0.18.0/open3d-devel-linux-x86_64-cxx11-abi-0.18.0.tar.xz
tar -xf open3d-devel-linux-x86_64-cxx11-abi-0.18.0.tar.xz
mv open3d-devel-linux-x86_64-cxx11-abi-0.18.0 open3d
rm open3d-devel-linux-x86_64-cxx11-abi-0.18.0.tar.xz

# Cereal
wget https://github.com/USCiLab/cereal/archive/refs/tags/v1.3.2.tar.gz
tar -xf v1.3.2.tar.gz
mv cereal-1.3.2/include/cereal ./
rm -rf cereal-1.3.2 v1.3.2.tar.gz
```

DeltaStream uses [vcpkg](https://vcpkg.io/en/index.html) to manage most of its dependencies.
The following steps will guide you through the installation of `vcpkg` and the required dependencies.

(Credits: [Tutorial: Install and use packages with CMake](https://learn.microsoft.com/en-us/vcpkg/get_started/get-started?pivots=shell-bash)

```shell 
# Navigate to the directory where you want to install vcpkg (e.g., your home directory)
cd /path/to/desired/vcpkg/install/directory
git clone https://github.com/microsoft/vcpkg.git
cd vcpkg && ./bootstrap-vcpkg.sh
export VCPKG_ROOT=/path/to/vcpkg # Replace /path/to/vcpkg with the path to the vcpkg directory
export PATH=$VCPKG_ROOT:$PATH
```
> The commands to set environment variables is only valid for the current terminal session. 
> To make the changes permanent, add the above two lines to your shell's configuration file (e.g., ~/.bashrc, ~/.zshrc)

### Build and Run
```shell
cd /path/to/deltastream
mkdir build && mkdir output
cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake
cmake --build . --config Release
```

Run the server.
```shell
./server <port>
```

Run the client.
```shell
./client <server_ip> <server_port>
```

### Docker Quickstart
Coming soon


### Parameter Configuration

Update the following parameters in the `config.h` file according to your settings:

1. **StreamMode**: Choose one of the following modes:
   - `LiveScan3D`
   - `MetaStream`
   - `DeltaStream`
2. **num_cameras**: Specify the number of cameras being used. We used four cameras.
3. **depth_filters_per_cam**: Set the maximum depth for each camera.

Note that the server must be connected to Intel RealSense cameras.

You can also test with your own dataset by setting `img_mode=true`.

Update the following parameters in the `client.cpp` file according to your settings:

1. **transformation_matrix**: Define the transformation matrix for each camera to align multiple cameras into the world coordinate system.


### Client
We tested the client on [Intel Core i7-9750H @ 2.60GHz](https://www.cpubenchmark.net/cpu.php?id=3425&cpu=Intel+Core+i7-9750H+%40+2.60GHz), which has lower compuatational capabilities compared to [Apple Vision Pro](https://www.apple.com/apple-vision-pro/specs/) [M2 Chip](https://www.cpubenchmark.net/cpu.php?cpu=Apple+M2+8+Core+3500+MHz&id=4922).
