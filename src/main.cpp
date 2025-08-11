// src/main.cpp
// Append 모드: 학습 재개, 버전 관리 누적 저장, 하이브리드 리플레이 기능이
// 통합된 최종 메인 루프

#include "ppo_agent.h"
#include "quad_env.h"
#include "replay_loader.h"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <torch/torch.h>
#include <vector>

#ifdef USE_OPENMP
#include <omp.h>
#endif

// 관측값 정규화를 위한 RunningMeanStd 클래스
class RunningMeanStd {
public:
  RunningMeanStd(int size, torch::Device device)
      : mean_(torch::zeros(size, torch::kFloat32).to(device)),
        var_(torch::ones(size, torch::kFloat32).to(device)), count_(1e-4f),
        device_(device) {}

  void update(const torch::Tensor &x) {
    torch::Tensor x_dev = x.to(device_);
    int64_t B = x_dev.size(0);
    torch::Tensor batch_mean = torch::mean(x_dev, 0);
    torch::Tensor batch_var = torch::var(x_dev, 0, /*unbiased=*/false);

    float old_count = count_;
    count_ += static_cast<float>(B);
    torch::Tensor delta = batch_mean - mean_;
    mean_ += delta * (static_cast<float>(B) / count_);
    float m_a = old_count / count_;
    float m_b = static_cast<float>(B) / count_;
    var_ = m_a * var_ + m_b * batch_var + m_a * m_b * delta * delta;
  }

  torch::Tensor normalize(const torch::Tensor &x) const {
    torch::Tensor x_dev = x.to(device_);
    torch::Tensor clamped_var = torch::clamp_min(var_, 1e-8);
    return torch::clamp((x_dev - mean_) / torch::sqrt(clamped_var), -10.0,
                        10.0);
  }

  const torch::Tensor &get_mean() const { return mean_; }
  const torch::Tensor &get_var() const { return var_; }

  void set_stats(const torch::Tensor &mean, const torch::Tensor &var,
                 float count) {
    mean_ = mean.to(device_);
    var_ = var.to(device_);
    count_ = count;
  }

private:
  torch::Tensor mean_, var_;
  float count_;
  torch::Device device_;
};

// --- 파일 인덱싱 및 디렉토리 관리 유틸리티 ---
static bool starts_with(const std::string &s, const std::string &p) {
  return s.rfind(p, 0) == 0;
}
static bool ends_with(const std::string &s, const std::string &suf) {
  return s.size() >= suf.size() &&
         s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}
static bool is_digits(const std::string &s) {
  return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) {
    return std::isdigit(c);
  });
}

static long next_index_in_dir(const std::string &dir, const std::string &stem,
                              const std::string &ext) {
  namespace fs = std::filesystem;
  long max_idx = 0;
  std::error_code ec;
  if (!fs::exists(dir, ec))
    return 1;

  for (const auto &entry : fs::directory_iterator(dir, ec)) {
    if (!entry.is_regular_file())
      continue;

    auto name = entry.path().filename().string();
    if (starts_with(name, stem) && ends_with(name, ext)) {
      auto mid =
          name.substr(stem.size(), name.size() - stem.size() - ext.size());
      if (is_digits(mid)) {
        long idx = std::stol(mid);
        if (idx > max_idx)
          max_idx = idx;
      }
    }
  }
  return max_idx + 1;
}

static std::string pad6(long idx) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%06ld", idx);
  return std::string(buf);
}

int main(int argc, char *argv[]) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0]
              << " <model.xml> [num_envs] [--resume] [--fresh]\n";
    return 1;
  }

  const std::string model_path = argv[1];
  int num_envs = 8;
  bool resume_training = false;
  bool fresh_start = false;
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--resume")
      resume_training = true;
    else if (arg == "--fresh")
      fresh_start = true;
    else
      num_envs = std::max(1, std::atoi(arg.c_str()));
  }

  torch::Device device =
      torch::cuda::is_available() ? torch::kCUDA : torch::kCPU;
  std::cout << (device.is_cuda() ? "🚀 Using CUDA" : "💻 Using CPU")
            << std::endl;

  std::vector<std::unique_ptr<QuadrupedEnv>> envs;
  envs.reserve(num_envs);
  for (int i = 0; i < num_envs; ++i) {
    envs.emplace_back(std::make_unique<QuadrupedEnv>(model_path));
  }
  int obs_dim = envs[0]->get_obs_dim();
  int action_dim = envs[0]->get_action_dim();
  std::cout << "📝 Env: num_envs=" << num_envs << " | obs_dim=" << obs_dim
            << " | action_dim=" << action_dim << std::endl;

  PPOHyperparameters params;
  params.num_steps = 1024;
  params.num_envs = num_envs;
  const long total_timesteps = 100'000'000;
  long updates = std::max(1L, total_timesteps / (params.num_steps * num_envs));
  std::cout << "Total updates: " << updates << std::endl;

  PPOAgent agent(obs_dim, action_dim, params, device);
  RunningMeanStd obs_rms(obs_dim, device);
  long start_update = 0;

  // --- 저장 디렉토리 설정 ---
  std::string run_dir = "./runs/latest";
  std::string rollouts_dir = run_dir + "/rollouts";
  std::string checkpoints_dir = run_dir + "/checkpoints";
  std::filesystem::create_directories(rollouts_dir);
  std::filesystem::create_directories(checkpoints_dir);

  // --- 여기를 수정했습니다 ---
  // 시작 시 1회만 스캔하여 다음 인덱스 카운터 초기화
  long rollout_idx = next_index_in_dir(rollouts_dir, "rollout_", ".pt");
  long ckpt_idx = next_index_in_dir(checkpoints_dir, "ckpt_", "_actor.pt");
  std::cout << "▶️ Starting run. Next rollout index: " << rollout_idx
            << " | Next checkpoint index: " << ckpt_idx << std::endl;

  // --- 학습 재개 로직 ---
  if (resume_training) {
    long last_ckpt_idx = ckpt_idx - 1;
    if (last_ckpt_idx > 0) {
      std::string base_path = checkpoints_dir + "/ckpt_" + pad6(last_ckpt_idx);
      std::cout << "Resuming training from checkpoint: " << base_path
                << std::endl;

      agent.load_models(base_path);
      agent.load_optimizers(base_path);

      torch::Tensor obs_mean, obs_var;
      torch::load(obs_mean, base_path + "_obs_mean.pt");
      torch::load(obs_var, base_path + "_obs_var.pt");
      // obs_rms.set_stats(obs_mean, obs_var, ...); // count도 저장/로드 필요

      start_update = last_ckpt_idx * 10;
    } else {
      std::cout << "No checkpoint found. Starting new training." << std::endl;
    }
  }

  std::vector<torch::Tensor> obs_list(num_envs);
  for (int i = 0; i < num_envs; ++i) {
    obs_list[i] = envs[i]->reset();
  }
  torch::Tensor obs_batch = torch::stack(obs_list, 0);

  std::vector<float> ep_ret(num_envs, 0.0f);
  std::vector<int> ep_len(num_envs, 0);

  // --- 학습 루프 ---
  for (long update = start_update; update < updates; ++update) {
    agent.storage.clear();
    for (int t = 0; t < params.num_steps; ++t) {
      obs_rms.update(obs_batch);
      torch::Tensor norm_obs = obs_rms.normalize(obs_batch);
      auto [action_b, logp_b, value_b] = agent.select_action(norm_obs);

      std::vector<torch::Tensor> next_obs_list(num_envs);
      std::vector<float> rewards_v(num_envs);
      std::vector<uint8_t> dones_v(num_envs);

#ifdef USE_OPENMP
#pragma omp parallel for schedule(static)
#endif
      for (int i = 0; i < num_envs; ++i) {
        auto [next_obs, r, done] =
            envs[i]->step(action_b[i].to(torch::kFloat32));

        next_obs_list[i] = done ? envs[i]->reset() : next_obs;
        rewards_v[i] = r;
        dones_v[i] = static_cast<uint8_t>(done);

        ep_ret[i] += r;
        ep_len[i] += 1;
        if (done) {
#pragma omp critical
          {
            std::cout << "[Env " << i << "] EpRet=" << ep_ret[i]
                      << " | EpLen=" << ep_len[i] << std::endl;
          }
          ep_ret[i] = 0.0f;
          ep_len[i] = 0;
        }
      }

      torch::Tensor rewards_t =
          torch::from_blob(rewards_v.data(), {num_envs}, torch::kFloat32)
              .clone();
      torch::Tensor dones_t =
          torch::from_blob(dones_v.data(), {num_envs}, torch::kUInt8)
              .to(torch::kBool)
              .clone();
      agent.storage.add(norm_obs, action_b, logp_b, value_b, rewards_t,
                        dones_t);

      obs_batch = torch::stack(next_obs_list, 0);
    }

    // --- 업데이트 및 저장 로직 (카운터 사용) ---
    torch::Tensor last_norm_obs = obs_rms.normalize(obs_batch);
    torch::Tensor last_value = agent.get_value(last_norm_obs);

    // 1. On-Policy 업데이트 및 롤아웃 저장 (인덱스 증가)
    agent.update(last_value, rollouts_dir, rollout_idx++);

    // 2. 하이브리드: 얕은 리플레이 업데이트
    auto replay_data = load_replay_batches(rollouts_dir, /*max_files=*/10,
                                           params.mini_batch_size);
    if (!replay_data.batches.empty()) {
      agent.update_with_replay(replay_data.batches, /*epochs=*/1,
                               params.clip_epsilon, /*loss_coef=*/0.5f);
    }

    // 3. 체크포인트 저장 (인덱스 증가)
    if ((update + 1) % 10 == 0) {
      std::string base_path = checkpoints_dir + "/ckpt_" + pad6(ckpt_idx++);

      agent.save_models(base_path);
      agent.save_optimizers(base_path);
      torch::save(obs_rms.get_mean().cpu(), base_path + "_obs_mean.pt");
      torch::save(obs_rms.get_var().cpu(), base_path + "_obs_var.pt");

      std::cout << "✅ Checkpoint saved: " << base_path << std::endl;
    }

    std::cout << "Update " << (update + 1) << "/" << updates << " done."
              << std::endl;
  }

  std::cout << "🎉 Training finished." << std::endl;
  return 0;
}
