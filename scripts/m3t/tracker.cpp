#include <m3t/basic_depth_renderer.h>
#include <m3t/region_modality.h>
#include <Eigen/Cholesky>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <stdexcept>

using m3t::Transform3fA;
using Vector6 = Eigen::Matrix<float, 6, 1>;
using Matrix6 = Eigen::Matrix<float, 6, 6>;

void require(bool success, const char* message) {
  if (!success) throw std::runtime_error(message);
}

class ReplayCamera final : public m3t::ColorCamera {
 public:
  ReplayCamera() : ColorCamera("replay") {}
  bool SetUp() override { return set_up_ = true; }
  bool UpdateImage(bool) override { return !image_.empty(); }
  void set_frame(const std::string& path, const m3t::Intrinsics& k,
                 const Transform3fA& pose) {
    image_ = cv::imread(path, cv::IMREAD_COLOR);
    require(!image_.empty(), "read input RGB");
    intrinsics_ = k;
    set_camera2world_pose(pose);
  }
};

Transform3fA read_pose(std::istream& in) {
  Transform3fA pose = Transform3fA::Identity();
  for (int row = 0; row < 3; ++row)
    for (int col = 0; col < 4; ++col)
      require(bool(in >> pose.matrix()(row, col)), "read transform");
  return pose;
}

int main(int argc, char** argv) try {
  require(argc == 7, "Usage: sort_m3t cube.obj fixed.obj moving.obj model.bin frames.txt results.txt");
  std::ifstream input(argv[5]);
  std::ofstream output(argv[6]);
  output << std::setprecision(9);
  require(input.good() && output.good(), "open input/output");
  auto make_body = [](const char* name, const char* mesh) {
    auto body = std::make_shared<m3t::Body>(name, mesh, 1.f, true, false,
                                            Transform3fA::Identity());
    require(body->SetUp(), "load body");
    return body;
  };
  auto cube = make_body("cube", argv[1]);
  auto fixed = make_body("fixed", argv[2]);
  auto moving = make_body("moving", argv[3]);
  auto model = std::make_shared<m3t::RegionModel>("cube", cube, argv[4],
                  .24f, 3, 400, .004f, .001f, false, 640);
  require(model->SetUp(), "generate region model");
  auto geometry = std::make_shared<m3t::RendererGeometry>("scene");
  require(geometry->AddBody(cube) && geometry->AddBody(fixed) &&
          geometry->AddBody(moving) && geometry->SetUp(), "setup scene");
  int id, count, occlusion;
  while (input >> id >> count >> occlusion) {
    auto pose = read_pose(input);
    const auto seed = pose;
    std::vector<std::shared_ptr<m3t::RegionModality>> modalities;
    std::vector<std::shared_ptr<m3t::FocusedBasicDepthRenderer>> renderers;
    std::vector<Transform3fA> fixed_poses, moving_poses;
    std::vector<Eigen::Vector3f> shifts;
    for (int view = 0; view < count; ++view) {
      std::string path;
      m3t::Intrinsics k;
      Eigen::Vector3f shift;
      require(bool(input >> std::quoted(path) >> k.fu >> k.fv >> k.ppu >> k.ppv
                         >> k.width >> k.height >> shift.x() >> shift.y() >> shift.z()),
              "read observation");
      auto camera = std::make_shared<ReplayCamera>();
      camera->set_frame(path, k, read_pose(input));
      require(camera->SetUp(), "setup camera");
      shifts.push_back(shift);
      fixed_poses.push_back(read_pose(input));
      moving_poses.push_back(read_pose(input));
      cube->set_body2world_pose(pose);
      fixed->set_body2world_pose(fixed_poses.back());
      moving->set_body2world_pose(moving_poses.back());
      auto renderer = std::make_shared<m3t::FocusedBasicDepthRenderer>(
          "occlusion", geometry, camera, 320, .012f, 2.f);
      require(renderer->AddReferencedBody(cube) && renderer->SetUp(),
              "setup depth renderer");
      auto modality = std::make_shared<m3t::RegionModality>("region", cube, camera, model);
      if (occlusion) modality->ModelOcclusions(renderer);
      modality->set_n_unoccluded_iterations(0);
      modality->set_min_n_unoccluded_lines(0);
      modality->set_modeled_depth_offset_radius(.002f);
      modality->set_modeled_occlusion_radius(.002f);
      modality->set_modeled_occlusion_threshold(.002f);
      modality->set_scales({4, 2, 1, 1, 1});
      modality->set_standard_deviations({7.f, 4.f, 2.f, 2.f, 2.f});
      require(modality->SetUp(), "setup region modality");
      modalities.push_back(modality);
      renderers.push_back(renderer);
    }
    float information = 0.f;
    for (int iteration = 0; iteration < 5; ++iteration) {
      Matrix6 hessian = Matrix6::Zero();
      Vector6 gradient = Vector6::Zero();
      for (int view = 0; view < count; ++view) {
        auto shifted = pose;
        shifted.translation() += shifts[view];
        cube->set_body2world_pose(shifted);
        fixed->set_body2world_pose(fixed_poses[view]);
        moving->set_body2world_pose(moving_poses[view]);
        if (occlusion) {
          auto& renderer = renderers[view];
          require(renderer->StartRendering(), "render occlusion");
          if (renderer->IsBodyVisible(cube->name())) {
            require(renderer->FetchDepthImage(), "read occlusion depth");
            double nearest;
            cv::minMaxLoc(renderer->focused_depth_image(), &nearest, nullptr);
            require(nearest < 65535, "empty modeled depth buffer");
          }
        }
        auto& m = modalities[view];
        if (!iteration) require(m->StartModality(0, 0), "initialize histograms");
        require(m->CalculateCorrespondences(0, iteration) &&
                m->CalculateGradientAndHessian(0, iteration, 0), "refine correspondence");
        hessian -= m->hessian();
        gradient += m->gradient();
      }
      information = hessian.trace();
      hessian.diagonal() += (Vector6() << 300.f, 300.f, 300.f, 80000.f, 80000.f, 80000.f).finished();
      auto step = Vector6(hessian.ldlt().solve(gradient));
      require(step.allFinite(), "nonfinite refinement step");
      float angle = step.head<3>().norm();
      if (angle > 1e-8f)
        pose.linear() *= Eigen::AngleAxisf(std::min(angle, .12f), step.head<3>() / angle).toRotationMatrix();
      auto offset = Eigen::Vector3f(pose.linear() * step.tail<3>());
      pose.translation() += offset * std::min(1.f, .006f / std::max(offset.norm(), 1e-8f));
      if ((pose.translation() - seed.translation()).norm() > .030f) break;
    }
    output << id << ' ' << information;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 4; ++j) output << ' ' << pose.matrix()(i, j);
    output << '\n' << std::flush;
  }
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
