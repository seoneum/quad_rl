// storage.cpp - 에이전트의 경험 데이터를 저장하는 저장소의 실제 동작을 구현하는
// 파일입니다.

#include "storage.h" // 저장소의 설계도(storage.h)를 가져옵니다.
#include <filesystem>
#include <iostream> // 콘솔 출력을 위해 사용합니다.
#include <map>
#include <numeric>   // 숫자 관련 연산을 위해 사용합니다.
#include <stdexcept> // 표준 예외 처리를 위해 사용합니다.
#include <system_error>
#include <torch/serialize.h> // OutputArchive 사용을 위해 추가

// Storage 클래스의 생성자 구현입니다.
Storage::Storage(int64_t num_steps, int64_t num_envs,
                 torch::IntArrayRef obs_shape, torch::IntArrayRef action_shape,
                 torch::Device device)
    : device(device), num_steps(num_steps),
      num_envs(num_envs) { // 멤버 변수들을 초기화합니다.

  // 관측값을 저장할 텐서의 전체 크기를 계산합니다.
  // (스텝 수 + 1, 환경 수, 관측값 차원) 형태가 됩니다.
  // +1을 하는 이유는 마지막 스텝의 다음 관측값까지 저장해야 GAE 계산이 편리하기
  // 때문입니다.
  std::vector<int64_t> combined_obs_shape;
  combined_obs_shape.push_back(num_steps + 1);
  combined_obs_shape.push_back(num_envs);
  for (auto dim : obs_shape) {
    combined_obs_shape.push_back(dim);
  }

  // 행동을 저장할 텐서의 전체 크기를 계산합니다.
  // (스텝 수, 환경 수, 행동 차원) 형태가 됩니다.
  std::vector<int64_t> combined_action_shape;
  combined_action_shape.push_back(num_steps);
  combined_action_shape.push_back(num_envs);
  for (auto dim : action_shape) {
    combined_action_shape.push_back(dim);
  }

  // 계산된 크기에 맞춰 모든 텐서들을 0으로 채워서 생성하고, 지정된
  // 장치(CPU/GPU)로 보냅니다.
  observations =
      torch::zeros(c10::IntArrayRef(combined_obs_shape), torch::kFloat32)
          .to(device);
  actions =
      torch::zeros(c10::IntArrayRef(combined_action_shape), torch::kFloat32)
          .to(device);
  log_probs = torch::zeros({num_steps, num_envs}, torch::kFloat32).to(device);
  values = torch::zeros({num_steps + 1, num_envs}, torch::kFloat32)
               .to(device); // 가치도 마지막 스텝 다음 것까지 저장
  rewards = torch::zeros({num_steps, num_envs}, torch::kFloat32).to(device);
  dones = torch::zeros({num_steps + 1, num_envs}, torch::kBool)
              .to(device); // 종료 여부도 마지막 스텝 다음 것까지 저장
  returns = torch::zeros({num_steps, num_envs}, torch::kFloat32).to(device);
  advantages = torch::zeros({num_steps, num_envs}, torch::kFloat32).to(device);
}

// 한 스텝의 경험 데이터를 저장소에 추가하는 함수의 구현입니다.
// 다음 데이터를 저장할 위치를 가리키도록 스텝 인덱스를 1 증가시킵니다.

void Storage::add(const torch::Tensor &obs, const torch::Tensor &action,
                  const torch::Tensor &log_prob, const torch::Tensor &value,
                  const torch::Tensor &reward, const torch::Tensor &done) {
  if (step >= num_steps) {
    throw std::runtime_error("Rollout buffer is full.");
  }

  // Ensure shapes
  auto obs_b = obs.to(device);
  if (obs_b.dim() == 1)
    obs_b = obs_b.unsqueeze(0); // [E, obs_dim]

  auto act_b = action.to(device);
  if (act_b.dim() == 1)
    act_b = act_b.unsqueeze(0); // [E, A]

  auto lp_b = log_prob.to(device).view({num_envs});              // [E]
  auto val_b = value.to(device).view({num_envs});                // [E]
  auto rew_b = reward.to(device).view({num_envs});               // [E]
  auto dn_b = done.to(device).to(torch::kBool).view({num_envs}); // [E]

  observations[step] = obs_b;
  actions[step] = act_b;
  log_probs[step] = lp_b;
  values[step] = val_b;
  rewards[step] = rew_b;
  dones[step] = dn_b;

  step++;
}
// GAE(Generalized Advantage Estimation) 와 수익(Return)을 계산하는 함수의
// 구현입니다.
void Storage::compute_returns_and_advantages(const torch::Tensor &last_value,
                                             float gamma, float lambda) {
  // 이 계산은 학습 과정이 아니므로 그래디언트 계산을 비활성화합니다.
  torch::NoGradGuard no_grad;
  // GAE 계산을 위한 임시 변수를 0으로 초기화합니다.
  torch::Tensor gae = torch::zeros({num_envs}, torch::kFloat32).to(device);
  // 데이터 수집 마지막 스텝의 다음 상태 가치를 저장소의 맨 끝에 저장합니다.
  values[num_steps] = last_value.to(device);

  // 마지막 스텝부터 첫 스텝까지 거꾸로 반복하면서 GAE를 계산합니다.
  for (int64_t t = num_steps - 1; t >= 0; --t) {
    // 1-step TD error (델타)를 계산합니다.
    // 델타 = (이번 스텝 보상 + 할인된 다음 스텝 가치) - 이번 스텝 가치
    // (1.0 - dones[t + 1])는 다음 스텝이 종료 상태라면 가치를 0으로 만들어주는
    // 역할을 합니다.
    torch::Tensor delta =
        rewards[t] +
        gamma * values[t + 1] * (1.0 - dones[t + 1].to(torch::kFloat32)) -
        values[t];
    // GAE 계산: gae = 델타 + (감마 * 람다 * 이전 gae)
    // 이 과정을 통해 현재 스텝의 어드밴티지가 이후 스텝들의 델타 값을 반영하게
    // 됩니다.
    gae =
        delta + gamma * lambda * (1.0 - dones[t + 1].to(torch::kFloat32)) * gae;
    // 계산된 GAE 값을 현재 스텝의 어드밴티지로 저장합니다.
    advantages[t] = gae;
  }
  // 최종 수익(Return)은 어드밴티지와 가치를 더한 값입니다.
  returns = advantages + values.slice(0, 0, num_steps);
}

void Storage::dump_to_disk(const std::string &dir, long index) {
  torch::NoGradGuard no_grad;
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);

  // --- [S,E,*] 형태의 시퀀스 텐서 준비 ---
  // 나중에 GAE 재계산 등을 위해 원본 시퀀스 형태도 함께 저장합니다.
  auto obs_seq =
      observations.slice(0, 0, num_steps + 1).contiguous().cpu(); // [S+1,E,Obs]
  auto act_seq = actions.contiguous().cpu();                      // [S,E,A]
  auto rew_seq = rewards.contiguous().cpu();                      // [S,E]
  auto done_seq = dones.slice(0, 0, num_steps)
                      .to(torch::kUInt8)
                      .contiguous()
                      .cpu(); // [S,E]
  auto val_seq =
      values.slice(0, 0, num_steps + 1).contiguous().cpu(); // [S+1,E]
  auto ret_seq = returns.contiguous().cpu();                // [S,E]
  auto adv_seq = advantages.contiguous().cpu();             // [S,E]
  auto logp_seq = log_probs.contiguous().cpu();             // [S,E]

  // --- [S*E,*] 형태의 평탄화 텐서 준비 ---
  // 일반적인 학습에 사용될 평탄화된 데이터입니다.
  auto obs_flat = obs_seq
                      .slice(0, 0, num_steps) // [S,E,Obs]
                      .view({-1, obs_seq.size(-1)});
  auto next_flat = obs_seq
                       .slice(0, 1, num_steps + 1) // [S,E,Obs]
                       .view({-1, obs_seq.size(-1)});
  auto act_flat = act_seq.view({-1, act_seq.size(-1)});
  auto rew_flat = rew_seq.view({-1, 1});
  auto done_flat = done_seq.view({-1, 1});
  auto logp_flat = logp_seq.view({-1, 1});
  auto val_flat = val_seq.slice(0, 0, num_steps).view({-1, 1});
  auto ret_flat = ret_seq.view({-1, 1});
  auto adv_flat = adv_seq.view({-1, 1});

  // 파일명 생성 (예: rollout_000001.pt)
  char fname[64];
  std::snprintf(fname, sizeof(fname), "rollout_%06ld.pt", index);
  std::string path = dir + "/" + fname;

  try {
    torch::serialize::OutputArchive archive;

    // 평탄화된 데이터 저장
    archive.write("observations", obs_flat);
    archive.write("next_observations", next_flat);
    archive.write("actions", act_flat);
    archive.write("rewards", rew_flat);
    archive.write("dones", done_flat);
    archive.write("log_probs", logp_flat);
    archive.write("values", val_flat);
    archive.write("returns", ret_flat);
    archive.write("advantages", adv_flat);

    // 시퀀스 데이터 저장 (키 이름에 _seq 추가)
    archive.write("observations_seq", obs_seq);
    archive.write("actions_seq", act_seq);
    archive.write("rewards_seq", rew_seq);
    archive.write("dones_seq", done_seq);
    archive.write("values_seq", val_seq);
    archive.write("returns_seq", ret_seq);
    archive.write("advantages_seq", adv_seq);
    archive.write("log_probs_seq", logp_seq);

    archive.save_to(path);
    std::cout << "[Storage] Saved rollout to " << path << std::endl;
  } catch (const c10::Error &e) {
    std::cerr << "[Storage] Error saving rollout: " << e.msg() << std::endl;
  }
}

// 저장된 데이터를 미니배치로 만들어 반환하는 함수의 구현입니다.
std::vector<std::map<std::string, torch::Tensor>>
Storage::get_batches(int mini_batch_size) {
  int64_t total_samples = num_envs * num_steps;
  torch::Tensor indices =
      torch::randperm(total_samples, torch::kLong).to(device);

  std::vector<std::map<std::string, torch::Tensor>> batches;
  for (int64_t i = 0; i < total_samples; i += mini_batch_size) {
    torch::Tensor batch_indices =
        indices.slice(0, i, std::min(i + mini_batch_size, total_samples));

    std::map<std::string, torch::Tensor> batch;
    batch["observations"] = observations.slice(0, 0, num_steps)
                                .view({-1, observations.size(-1)})
                                .index({batch_indices});
    batch["actions"] =
        actions.view({-1, actions.size(-1)}).index({batch_indices});
    batch["log_probs"] = log_probs.view({-1, 1}).index({batch_indices});
    batch["advantages"] = advantages.view({-1, 1}).index({batch_indices});
    batch["returns"] = returns.view({-1, 1}).index({batch_indices});
    batch["values"] =
        values.slice(0, 0, num_steps).view({-1, 1}).index({batch_indices});

    batches.push_back(batch);
  }
  return batches;
}

// 저장소를 비우고 다음 에피소드를 준비하는 함수의 구현입니다.
void Storage::clear() {
  // 현재 스텝 카운터를 0으로 리셋합니다.
  step = 0;
}
