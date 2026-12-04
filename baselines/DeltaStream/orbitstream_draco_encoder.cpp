#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include <draco/attributes/geometry_attribute.h>
#include <draco/compression/encode.h>
#include <draco/compression/expert_encode.h>
#include <draco/core/encoder_buffer.h>
#include <draco/io/point_cloud_io.h>
#include <draco/point_cloud/point_cloud.h>

int main(int argc, char **argv) {
  std::string input;
  std::string output;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "-i" && index + 1 < argc) input = argv[++index];
    else if (argument == "-o" && index + 1 < argc) output = argv[++index];
    else if ((argument == "-qp" || argument == "-qg" || argument == "-cl") &&
             index + 1 < argc)
      ++index;  // The values are fixed below; accept draco_encoder-compatible CLI.
    else if (argument != "-point_cloud") {
      std::cerr << "Unknown argument: " << argument << "\n";
      return 2;
    }
  }
  if (input.empty() || output.empty()) {
    std::cerr << "Usage: orbitstream_draco_encoder -i points.ply -o points.drc\n";
    return 2;
  }
  auto loaded = draco::ReadPointCloudFromFile(input);
  if (!loaded.ok()) {
    std::cerr << loaded.status().error_msg() << "\n";
    return 1;
  }
  std::unique_ptr<draco::PointCloud> cloud = std::move(loaded).value();
  draco::Encoder encoder;
  encoder.SetSpeedOptions(7, 10);
  encoder.SetAttributeQuantization(draco::GeometryAttribute::POSITION, 11);
  encoder.SetAttributeQuantization(draco::GeometryAttribute::COLOR, 8);
  draco::ExpertEncoder expert(*cloud);
  expert.Reset(encoder.CreateExpertEncoderOptions(*cloud));
  draco::EncoderBuffer buffer;
  const auto status = expert.EncodeToBuffer(&buffer);
  if (!status.ok()) {
    std::cerr << status.error_msg() << "\n";
    return 1;
  }
  std::ofstream stream(output, std::ios::binary);
  stream.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
  if (!stream) {
    std::cerr << "Could not write " << output << "\n";
    return 1;
  }
  return 0;
}
