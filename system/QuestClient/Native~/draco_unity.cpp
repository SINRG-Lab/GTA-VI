#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "draco/attributes/geometry_attribute.h"
#include "draco/compression/decode.h"
#include "draco/core/decoder_buffer.h"
#include "draco/mesh/mesh.h"
#include "draco/point_cloud/point_cloud.h"

#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

struct Vs4dMesh {
  std::vector<float> positions;
  std::vector<float> normals;
  std::vector<float> uvs;
  std::vector<float> colors;
  std::vector<int32_t> indices;
};

struct Vs4dPointCloud {
  std::vector<float> positions;
  std::vector<uint8_t> colors;
};

struct Vs4dMotion {
  int32_t block_index;
  float delta_x;
  float delta_y;
  float delta_z;
  int32_t source_x;
  int32_t source_y;
};

struct Vs4dCameraState {
  float fx = 0;
  float fy = 0;
  float cx = 0;
  float cy = 0;
  float camera_to_world[16] = {};
  Vs4dPointCloud cloud;
};

struct Vs4dDeltaState {
  int32_t width;
  int32_t height;
  int32_t block_size;
  std::unordered_map<uint32_t, Vs4dCameraState> cameras;
  std::mutex mutex;
};

struct Vs4dLivoCamera {
  int32_t first_point = 0, point_count = 0;
  int32_t view_index = 0;
  float fx = 0, fy = 0, cx = 0, cy = 0;
  float camera_to_world[16] = {};
};

struct Vs4dLivoState {
  int32_t view_width, view_height, max_depth_mm;
  std::unordered_map<uint32_t, Vs4dLivoCamera> cameras;
  std::unordered_map<int32_t, Vs4dPointCloud> objects;
  std::mutex mutex;
};

static uint32_t StreamKey(int32_t object_id, int32_t camera_id) {
  return (static_cast<uint32_t>(object_id) << 16) |
         static_cast<uint32_t>(camera_id & 0xffff);
}

template <int Components>
static bool CopyAttribute(const draco::PointCloud &mesh,
                          draco::GeometryAttribute::Type type,
                          std::vector<float> *output) {
  const int id = mesh.GetNamedAttributeId(type);
  if (id < 0) return false;
  const draco::PointAttribute *attribute = mesh.attribute(id);
  output->resize(static_cast<size_t>(mesh.num_points()) * Components);
  for (draco::PointIndex point(0); point < mesh.num_points(); ++point) {
    const auto value = attribute->mapped_index(point);
    if (!attribute->ConvertValue<float, Components>(
            value, output->data() + static_cast<size_t>(point.value()) * Components)) {
      output->clear();
      return false;
    }
  }
  return true;
}

EXPORT Vs4dMesh *vs4d_draco_decode(const uint8_t *data, int32_t size) {
  if (!data || size <= 0) return nullptr;
  draco::DecoderBuffer buffer;
  buffer.Init(reinterpret_cast<const char *>(data), size);
  draco::Decoder decoder;
  auto result = decoder.DecodeMeshFromBuffer(&buffer);
  if (!result.ok()) return nullptr;
  std::unique_ptr<draco::Mesh> mesh = std::move(result).value();
  auto *out = new Vs4dMesh();
  if (!CopyAttribute<3>(*mesh, draco::GeometryAttribute::POSITION, &out->positions)) {
    delete out;
    return nullptr;
  }
  CopyAttribute<3>(*mesh, draco::GeometryAttribute::NORMAL, &out->normals);
  CopyAttribute<2>(*mesh, draco::GeometryAttribute::TEX_COORD, &out->uvs);
  CopyAttribute<3>(*mesh, draco::GeometryAttribute::COLOR, &out->colors);
  out->indices.resize(static_cast<size_t>(mesh->num_faces()) * 3);
  for (draco::FaceIndex face(0); face < mesh->num_faces(); ++face) {
    const auto &f = mesh->face(face);
    for (int corner = 0; corner < 3; ++corner) {
      out->indices[static_cast<size_t>(face.value()) * 3 + corner] = f[corner].value();
    }
  }
  return out;
}

EXPORT void vs4d_draco_counts(const Vs4dMesh *mesh, int32_t *vertices,
                              int32_t *indices, int32_t *has_normals,
                              int32_t *has_uvs, int32_t *has_colors) {
  if (!mesh) return;
  *vertices = static_cast<int32_t>(mesh->positions.size() / 3);
  *indices = static_cast<int32_t>(mesh->indices.size());
  *has_normals = mesh->normals.empty() ? 0 : 1;
  *has_uvs = mesh->uvs.empty() ? 0 : 1;
  *has_colors = mesh->colors.empty() ? 0 : 1;
}

EXPORT void vs4d_draco_copy(const Vs4dMesh *mesh, float *positions,
                            float *normals, float *uvs, float *colors,
                            int32_t *indices) {
  if (!mesh) return;
  if (positions) std::memcpy(positions, mesh->positions.data(), mesh->positions.size() * sizeof(float));
  if (normals && !mesh->normals.empty()) std::memcpy(normals, mesh->normals.data(), mesh->normals.size() * sizeof(float));
  if (uvs && !mesh->uvs.empty()) std::memcpy(uvs, mesh->uvs.data(), mesh->uvs.size() * sizeof(float));
  if (colors && !mesh->colors.empty()) std::memcpy(colors, mesh->colors.data(), mesh->colors.size() * sizeof(float));
  if (indices) std::memcpy(indices, mesh->indices.data(), mesh->indices.size() * sizeof(int32_t));
}

EXPORT void vs4d_draco_release(Vs4dMesh *mesh) { delete mesh; }

EXPORT Vs4dPointCloud *vs4d_draco_decode_points(const uint8_t *data,
                                                 int32_t size) {
  if (!data || size <= 0) return nullptr;
  draco::DecoderBuffer buffer;
  buffer.Init(reinterpret_cast<const char *>(data), size);
  draco::Decoder decoder;
  auto result = decoder.DecodePointCloudFromBuffer(&buffer);
  if (!result.ok()) return nullptr;
  std::unique_ptr<draco::PointCloud> cloud = std::move(result).value();
  auto *out = new Vs4dPointCloud();
  if (!CopyAttribute<3>(*cloud, draco::GeometryAttribute::POSITION,
                        &out->positions)) {
    delete out;
    return nullptr;
  }
  const int color_id = cloud->GetNamedAttributeId(draco::GeometryAttribute::COLOR);
  out->colors.resize(static_cast<size_t>(cloud->num_points()) * 3, 255);
  if (color_id >= 0) {
    const draco::PointAttribute *color = cloud->attribute(color_id);
    for (draco::PointIndex point(0); point < cloud->num_points(); ++point) {
      float value[3] = {1, 1, 1};
      if (!color->ConvertValue<float, 3>(color->mapped_index(point), value)) continue;
      const float scale = std::max(value[0], std::max(value[1], value[2])) <= 1.0f
                              ? 255.0f
                              : 1.0f;
      for (int component = 0; component < 3; ++component) {
        const float converted = std::max(0.0f, std::min(255.0f, value[component] * scale));
        out->colors[static_cast<size_t>(point.value()) * 3 + component] =
            static_cast<uint8_t>(converted + 0.5f);
      }
    }
  }
  return out;
}

EXPORT int32_t vs4d_points_count(const Vs4dPointCloud *cloud) {
  return cloud ? static_cast<int32_t>(cloud->positions.size() / 3) : 0;
}

EXPORT void vs4d_points_copy(const Vs4dPointCloud *cloud, float *positions,
                              uint8_t *colors) {
  if (!cloud) return;
  if (positions)
    std::memcpy(positions, cloud->positions.data(),
                cloud->positions.size() * sizeof(float));
  if (colors)
    std::memcpy(colors, cloud->colors.data(), cloud->colors.size());
}

EXPORT void vs4d_points_release(Vs4dPointCloud *cloud) { delete cloud; }

EXPORT Vs4dDeltaState *vs4d_delta_create(int32_t width, int32_t height,
                                          int32_t block_size) {
  if (width <= 0 || height <= 0 || block_size <= 0 || width % block_size ||
      height % block_size)
    return nullptr;
  return new Vs4dDeltaState{width, height, block_size};
}

EXPORT void vs4d_delta_release(Vs4dDeltaState *state) { delete state; }

EXPORT void vs4d_delta_reset(Vs4dDeltaState *state) {
  if (!state) return;
  std::lock_guard<std::mutex> lock(state->mutex);
  for (auto &[key, camera] : state->cameras) camera.cloud = Vs4dPointCloud();
}

EXPORT int32_t vs4d_delta_set_camera(Vs4dDeltaState *state, int32_t object_id,
                                      int32_t camera_id, float fx, float fy,
                                      float cx, float cy,
                                      const float *camera_to_world) {
  if (!state || !camera_to_world || fx <= 0 || fy <= 0) return 0;
  std::lock_guard<std::mutex> lock(state->mutex);
  auto &camera = state->cameras[StreamKey(object_id, camera_id)];
  camera.fx = fx;
  camera.fy = fy;
  camera.cx = cx;
  camera.cy = cy;
  std::memcpy(camera.camera_to_world, camera_to_world, 16 * sizeof(float));
  return 1;
}

static int32_t ProjectedBlock(const Vs4dDeltaState *state,
                              const Vs4dCameraState &camera,
                              const float *point, float *u, float *v) {
  if (point[2] <= 0) return -1;
  *u = point[0] / point[2] * camera.fx + camera.cx;
  *v = point[1] / point[2] * camera.fy + camera.cy;
  if (*u < 0 || *u >= state->width || *v < 0 || *v >= state->height) return -1;
  return static_cast<int32_t>(*v / state->block_size) *
             (state->width / state->block_size) +
         static_cast<int32_t>(*u / state->block_size);
}

EXPORT int32_t vs4d_delta_apply(Vs4dDeltaState *state, int32_t object_id,
                                 int32_t camera_id, int32_t keyframe,
                                 const Vs4dPointCloud *residual,
                                 const int32_t *removals, int32_t removal_count,
                                 const Vs4dMotion *motions,
                                 int32_t motion_count) {
  if (!state || removal_count < 0 || motion_count < 0 ||
      (removal_count && !removals) || (motion_count && !motions))
    return 0;
  std::lock_guard<std::mutex> lock(state->mutex);
  auto found = state->cameras.find(StreamKey(object_id, camera_id));
  if (found == state->cameras.end()) return 0;
  auto &camera = found->second;
  if (keyframe) {
    if (removal_count || motion_count) return 0;
    camera.cloud = residual ? *residual : Vs4dPointCloud();
    return 1;
  }
  // A tile/representation bucket may remain empty for an entire GOP. It still
  // receives dependency records so ordering is explicit; applying its delta is
  // a valid no-op rather than a reconstruction failure.
  if (camera.cloud.positions.empty() && !residual) return 1;

  Vs4dPointCloud next;
  const int32_t points = static_cast<int32_t>(camera.cloud.positions.size() / 3);
  std::vector<float> projected_u(points, -1);
  std::vector<float> projected_v(points, -1);
  std::vector<int32_t> blocks(points, -1);
  for (int32_t index = 0; index < points; ++index)
    blocks[index] = ProjectedBlock(state, camera,
                                    camera.cloud.positions.data() + index * 3,
                                    &projected_u[index], &projected_v[index]);

  for (int32_t motion_index = 0; motion_index < motion_count; ++motion_index) {
    const auto &motion = motions[motion_index];
    const float x0 = motion.source_x - state->block_size * 0.5f;
    const float y0 = motion.source_y - state->block_size * 0.5f;
    for (int32_t index = 0; index < points; ++index) {
      if (projected_u[index] < x0 || projected_u[index] >= x0 + state->block_size ||
          projected_v[index] < y0 || projected_v[index] >= y0 + state->block_size)
        continue;
      const float *point = camera.cloud.positions.data() + index * 3;
      next.positions.insert(next.positions.end(),
                            {point[0] + motion.delta_x,
                             point[1] + motion.delta_y,
                             point[2] + motion.delta_z});
      const uint8_t *color = camera.cloud.colors.data() + index * 3;
      next.colors.insert(next.colors.end(), color, color + 3);
    }
  }
  if (residual) {
    next.positions.insert(next.positions.end(), residual->positions.begin(),
                          residual->positions.end());
    next.colors.insert(next.colors.end(), residual->colors.begin(),
                       residual->colors.end());
  }
  for (int32_t index = 0; index < points; ++index) {
    bool remove = false;
    for (int32_t removal = 0; removal < removal_count; ++removal)
      if (blocks[index] == removals[removal]) {
        remove = true;
        break;
      }
    if (remove) continue;
    const float *point = camera.cloud.positions.data() + index * 3;
    const uint8_t *color = camera.cloud.colors.data() + index * 3;
    next.positions.insert(next.positions.end(), point, point + 3);
    next.colors.insert(next.colors.end(), color, color + 3);
  }
  camera.cloud = std::move(next);
  return 1;
}

EXPORT int32_t vs4d_delta_object_count(Vs4dDeltaState *state,
                                        int32_t object_id) {
  if (!state) return 0;
  std::lock_guard<std::mutex> lock(state->mutex);
  int64_t result = 0;
  for (const auto &[key, camera] : state->cameras)
    if (static_cast<int32_t>(key >> 16) == object_id)
      result += camera.cloud.positions.size() / 3;
  return result > INT32_MAX ? 0 : static_cast<int32_t>(result);
}

EXPORT int32_t vs4d_delta_copy_object(Vs4dDeltaState *state,
                                       int32_t object_id, float *positions,
                                       uint8_t *colors, int32_t capacity) {
  if (!state || !positions || !colors || capacity < 0) return 0;
  std::lock_guard<std::mutex> lock(state->mutex);
  int32_t written = 0;
  for (const auto &[key, camera] : state->cameras) {
    if (static_cast<int32_t>(key >> 16) != object_id) continue;
    const int32_t count = static_cast<int32_t>(camera.cloud.positions.size() / 3);
    if (written + count > capacity) return 0;
    for (int32_t index = 0; index < count; ++index) {
      const float *p = camera.cloud.positions.data() + index * 3;
      // Column-major semantic matrix, flattened row-major on the wire.
      positions[(written + index) * 3 + 0] =
          camera.camera_to_world[0] * p[0] + camera.camera_to_world[1] * p[1] +
          camera.camera_to_world[2] * p[2] + camera.camera_to_world[3];
      positions[(written + index) * 3 + 1] =
          camera.camera_to_world[4] * p[0] + camera.camera_to_world[5] * p[1] +
          camera.camera_to_world[6] * p[2] + camera.camera_to_world[7];
      positions[(written + index) * 3 + 2] =
          camera.camera_to_world[8] * p[0] + camera.camera_to_world[9] * p[1] +
          camera.camera_to_world[10] * p[2] + camera.camera_to_world[11];
    }
    std::memcpy(colors + written * 3, camera.cloud.colors.data(),
                camera.cloud.colors.size());
    written += count;
  }
  return written;
}

EXPORT int32_t vs4d_delta_copy_object_packed(Vs4dDeltaState *state,
                                              int32_t object_id,
                                              float *positions,
                                              uint32_t *rgba,
                                              int32_t capacity) {
  if (!state || !positions || !rgba || capacity < 0) return 0;
  std::lock_guard<std::mutex> lock(state->mutex);
  int32_t written = 0;
  for (const auto &[key, camera] : state->cameras) {
    if (static_cast<int32_t>(key >> 16) != object_id) continue;
    const int32_t count = static_cast<int32_t>(camera.cloud.positions.size() / 3);
    if (written + count > capacity) return 0;
    for (int32_t index = 0; index < count; ++index) {
      const float *p = camera.cloud.positions.data() + index * 3;
      positions[(written + index) * 3 + 0] =
          camera.camera_to_world[0] * p[0] + camera.camera_to_world[1] * p[1] +
          camera.camera_to_world[2] * p[2] + camera.camera_to_world[3];
      positions[(written + index) * 3 + 1] =
          camera.camera_to_world[4] * p[0] + camera.camera_to_world[5] * p[1] +
          camera.camera_to_world[6] * p[2] + camera.camera_to_world[7];
      positions[(written + index) * 3 + 2] =
          camera.camera_to_world[8] * p[0] + camera.camera_to_world[9] * p[1] +
          camera.camera_to_world[10] * p[2] + camera.camera_to_world[11];
      const uint8_t *color = camera.cloud.colors.data() + index * 3;
      rgba[written + index] = static_cast<uint32_t>(color[0]) |
                              (static_cast<uint32_t>(color[1]) << 8) |
                              (static_cast<uint32_t>(color[2]) << 16) |
                              0xff000000u;
    }
    written += count;
  }
  return written;
}

EXPORT Vs4dLivoState *vs4d_livo_create(int32_t width, int32_t height,
                                        int32_t max_depth_mm) {
  if (width <= 0 || height <= 0 || max_depth_mm <= 0) return nullptr;
  return new Vs4dLivoState{width, height, max_depth_mm};
}

EXPORT void vs4d_livo_release(Vs4dLivoState *state) { delete state; }

EXPORT void vs4d_livo_begin_frame(Vs4dLivoState *state) {
  if (!state) return;
  std::lock_guard<std::mutex> lock(state->mutex);
  for (auto &[object_id, cloud] : state->objects) {
    cloud.positions.clear();
    cloud.colors.clear();
  }
}

EXPORT int32_t vs4d_livo_set_camera(Vs4dLivoState *state, int32_t object_id,
                                     int32_t camera_id, int32_t view_index,
                                     float fx, float fy, float cx, float cy,
                                     const float *camera_to_world) {
  if (!state || !camera_to_world || view_index < 0 || fx <= 0 || fy <= 0) return 0;
  std::lock_guard<std::mutex> lock(state->mutex);
  auto &camera = state->cameras[StreamKey(object_id, camera_id)];
  camera.view_index = view_index;
  camera.fx = fx; camera.fy = fy; camera.cx = cx; camera.cy = cy;
  std::memcpy(camera.camera_to_world, camera_to_world, 16 * sizeof(float));
  return 1;
}

static uint16_t LivoDigit(uint8_t luma) {
  return static_cast<uint16_t>(std::max(0, std::min(219,
      static_cast<int32_t>(luma) - 16)));
}

// The two luma planes are exact base-220 digits. Codes below this boundary are
// deliberately invalid, so codec noise cannot create camera-origin sheets.
static constexpr uint16_t kLivoDepthRadix = 220;
static constexpr uint16_t kLivoDepthPayloadRange = (1u << 15) - 1;
static constexpr uint16_t kLivoDepthValidOffset =
    kLivoDepthRadix * kLivoDepthRadix - kLivoDepthPayloadRange - 1;

static uint8_t ClampByte(float value) {
  return static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, value)) + 0.5f);
}

EXPORT int32_t vs4d_livo_apply_object(
    Vs4dLivoState *state, int32_t object_id,
    const uint8_t *color_nv12, int32_t color_bytes, int32_t color_width,
    int32_t color_height, int32_t color_frame,
    const uint8_t *depth_nv12, int32_t depth_bytes, int32_t depth_width,
    int32_t depth_height, int32_t depth_frame) {
  if (!state || !color_nv12 || !depth_nv12 || color_frame < 0 || depth_frame < 0 ||
      color_width <= 0 || color_height <= 0 || color_width % 2 != 0 ||
      color_height % 2 != 0 ||
      (depth_width != color_width * 2 && depth_width != color_width) || depth_height != color_height) return 0;
  const bool metric_depth = depth_width == color_width;
  std::lock_guard<std::mutex> lock(state->mutex);
  int32_t camera_count = 0;
  for (const auto &entry : state->cameras)
    if (static_cast<int32_t>(entry.first >> 16) == object_id) ++camera_count;
  if (!camera_count) return 0;
  const int32_t columns = static_cast<int32_t>(std::ceil(std::sqrt(camera_count)));
  const int32_t rows = (camera_count + columns - 1) / columns;
  const int32_t view_width = color_width / columns;
  const int32_t view_height = color_height / rows;
  if (color_width % columns || color_height % rows ||
      view_width > state->view_width || view_height > state->view_height) return 0;
  const int64_t color_frame_bytes = static_cast<int64_t>(color_width) * color_height * 3 / 2;
  const int64_t depth_frame_bytes = metric_depth ? static_cast<int64_t>(depth_width) * depth_height * 2
      : static_cast<int64_t>(depth_width) * depth_height * 3 / 2;
  if ((static_cast<int64_t>(color_frame) + 1) * color_frame_bytes > color_bytes ||
      (static_cast<int64_t>(depth_frame) + 1) * depth_frame_bytes > depth_bytes) return 0;
  const uint8_t *color_y = color_nv12 + color_frame * color_frame_bytes;
  const uint8_t *color_uv = color_y + color_width * color_height;
  const uint8_t *depth_y = depth_nv12 + depth_frame * depth_frame_bytes;
  auto &cloud = state->objects[object_id];
  cloud.positions.clear();
  cloud.colors.clear();
  const size_t maximum_points = static_cast<size_t>(view_width) * view_height * camera_count;
  cloud.positions.reserve(maximum_points * 3);
  cloud.colors.reserve(maximum_points * 3);
  for (auto &[key, camera] : state->cameras) {
    if (static_cast<int32_t>(key >> 16) != object_id) continue;
    if (camera.view_index >= camera_count) return 0;
    camera.first_point = static_cast<int32_t>(cloud.positions.size() / 3);
    const int32_t tile_x = (camera.view_index % columns) * view_width;
    const int32_t tile_y = (camera.view_index / columns) * view_height;
    const float scale_x = static_cast<float>(view_width) / state->view_width;
    const float scale_y = static_cast<float>(view_height) / state->view_height;
    const float fx = camera.fx * scale_x;
    const float fy = camera.fy * scale_y;
    const float cx = (camera.cx + 0.5f) * scale_x - 0.5f;
    const float cy = (camera.cy + 0.5f) * scale_y - 0.5f;
    for (int32_t y = 0; y < view_height; ++y) {
      const int32_t mosaic_y = tile_y + y;
      for (int32_t x = 0; x < view_width; ++x) {
        const int32_t mosaic_x = tile_x + x;
        const int32_t depth_index = mosaic_y * depth_width + mosaic_x;
        float z;
        if (metric_depth) {
          const uint16_t mm = depth_y[2 * depth_index] | (depth_y[2 * depth_index + 1] << 8);
          if (!mm) continue;
          z = mm * 0.001f;
        } else {
          const uint16_t code = LivoDigit(depth_y[depth_index]) * kLivoDepthRadix +
                                LivoDigit(depth_y[depth_index + color_width]);
          if (code <= kLivoDepthValidOffset) continue;
          const uint16_t payload = code - kLivoDepthValidOffset;
          z = payload *
              (state->max_depth_mm / static_cast<float>(kLivoDepthPayloadRange)) * 0.001f;
        }
        const float local_x = (x - cx) * z / fx;
        const float local_y = (y - cy) * z / fy;
        const float world_x = camera.camera_to_world[0] * local_x +
            camera.camera_to_world[1] * local_y + camera.camera_to_world[2] * z +
            camera.camera_to_world[3];
        const float world_y = camera.camera_to_world[4] * local_x +
            camera.camera_to_world[5] * local_y + camera.camera_to_world[6] * z +
            camera.camera_to_world[7];
        const float world_z = camera.camera_to_world[8] * local_x +
            camera.camera_to_world[9] * local_y + camera.camera_to_world[10] * z +
            camera.camera_to_world[11];
        // These vectors are already reserved for the maximum point count.
        // Individual push_back calls inline to three stores; range-inserting an
        // initializer_list here made Quest run generic vector insertion logic
        // once for every surviving RGB-D pixel.
        cloud.positions.push_back(world_x);
        cloud.positions.push_back(world_y);
        cloud.positions.push_back(world_z);
        const int32_t y_index = mosaic_y * color_width + mosaic_x;
        const int32_t uv_index = (mosaic_y / 2) * color_width + (mosaic_x & ~1);
        const float yy = std::max(0.0f, color_y[y_index] - 16.0f) * 1.164383f;
        const float u = color_uv[uv_index] - 128.0f;
        const float v = color_uv[uv_index + 1] - 128.0f;
        // BT.709 limited-range YUV, matching the server's x265 metadata.
        cloud.colors.push_back(ClampByte(yy + 1.792741f * v));
        cloud.colors.push_back(ClampByte(yy - 0.213249f * u - 0.532909f * v));
        cloud.colors.push_back(ClampByte(yy + 2.112402f * u));
      }
    }
    camera.point_count = static_cast<int32_t>(cloud.positions.size() / 3) - camera.first_point;
  }
  return 1;
}

// Paired offsets and lengths refer to the same point order as copy_object.
EXPORT int32_t vs4d_livo_view_ranges(Vs4dLivoState *state, int32_t object_id,
                                     int32_t *ranges, int32_t views) {
  if (!state || !ranges || views <= 0) return 0;
  std::lock_guard<std::mutex> lock(state->mutex);
  int32_t written = 0;
  for (const auto &[key, camera] : state->cameras) {
    if (static_cast<int32_t>(key >> 16) != object_id) continue;
    if (camera.view_index < 0 || camera.view_index >= views) return 0;
    ranges[2 * camera.view_index] = camera.first_point;
    ranges[2 * camera.view_index + 1] = camera.point_count;
    ++written;
  }
  return written == views;
}

EXPORT int32_t vs4d_livo_object_count(Vs4dLivoState *state, int32_t object_id) {
  if (!state) return 0;
  std::lock_guard<std::mutex> lock(state->mutex);
  auto found = state->objects.find(object_id);
  return found == state->objects.end() ? 0 :
      static_cast<int32_t>(found->second.positions.size() / 3);
}

EXPORT int32_t vs4d_livo_copy_object(Vs4dLivoState *state, int32_t object_id,
                                      float *positions, uint32_t *rgba, int32_t capacity) {
  if (!state || capacity < 0) return 0;
  std::lock_guard<std::mutex> lock(state->mutex);
  auto found = state->objects.find(object_id);
  if (found == state->objects.end()) return capacity == 0 ? 1 : 0;
  const auto &cloud = found->second;
  const int32_t count = static_cast<int32_t>(cloud.positions.size() / 3);
  if (count != capacity) return 0;
  if (count == 0) return 1;
  if (!positions || !rgba) return 0;
  if (!cloud.positions.empty())
    std::memcpy(positions, cloud.positions.data(), cloud.positions.size() * sizeof(float));
  for (int32_t index = 0; index < count; ++index) {
    const uint8_t *color = cloud.colors.data() + index * 3;
    rgba[index] = static_cast<uint32_t>(color[0]) |
                  (static_cast<uint32_t>(color[1]) << 8) |
                  (static_cast<uint32_t>(color[2]) << 16) | 0xff000000u;
  }
  return 1;
}
