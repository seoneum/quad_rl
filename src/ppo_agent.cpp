// ppo_agent.cpp - PPO 에이전트의 실제 동작을 구현하는 파일입니다.

#include "ppo_agent.h" // PPO 에이전트의 설계도(ppo_agent.h)를 가져옵니다.
#include <iostream>    // 콘솔 출력을 위해 사용합니다.
#include <torch/serialize/archive.h>
#include <torch/torch.h>
#include <tuple> // C++ 튜플을 사용합니다.

// PPOAgent 클래스의 생성자 구현입니다.
// obs_dim: 관측값의 차원(개수)
// action_dim: 행동의 차원(개수)
// params: PPO 하이퍼파라미터 설정값
// device: 계산을 수행할 장치(CPU 또는 GPU)
PPOAgent::PPOAgent(int64_t obs_dim, int64_t action_dim,
                   const PPOHyperparameters &params, torch::Device device)
    : params_(params), // 전달받은 하이퍼파라미터로 멤버 변수 params_를
                       // 초기화합니다.
      //
      storage(params.num_steps, params.num_envs, {obs_dim}, {action_dim},
              device),
      device_(device), // 전달받은 장치 정보로 멤버 변수 device_를 초기화합니다.
      // 저장소(storage)를 생성합니다. 학습 데이터를 모을 공간입니다.
      // 액터(Actor)와 크리틱(Critic) 신경망을 생성합니다.
      actor_(Actor(obs_dim, action_dim)), critic_(Critic(obs_dim)),
      // Adam 옵티마이저를 생성합니다. 이 옵티마이저가 신경망의 가중치를
      // 업데이트합니다. 액터와 크리틱 각각에 대해 별도의 옵티마이저를
      // 생성합니다. eps(1e-5)는 수치적 안정성을 위해 분모에 더해주는 작은
      // 값입니다.
      actor_optimizer_(
          actor_->parameters(),
          torch::optim::AdamOptions(params.learning_rate).eps(1e-5)),
      critic_optimizer_(
          critic_->parameters(),
          torch::optim::AdamOptions(params.learning_rate).eps(1e-5)) {
  // 생성된 액터와 크리틱 신경망을 지정된 장치(CPU 또는 GPU)로 보냅니다.
  actor_->to(device_);
  critic_->to(device_);
  // 에이전트가 어떤 장치에서 초기화되었는지 콘솔에 출력합니다.
  std::cout << "PPOAgent initialized on device: " << device_ << std::endl;
}

// 주어진 관측값(obs)을 바탕으로 행동을 선택하는 함수의 구현입니다.

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
PPOAgent::select_action(const torch::Tensor &obs) {
  torch::NoGradGuard no_grad;

  // ensure [E, obs_dim]
  torch::Tensor x = obs.to(device_);
  if (x.dim() == 1)
    x = x.unsqueeze(0);

  auto actor_result = actor_->forward(x);
  torch::Tensor mean = std::get<0>(actor_result); // [E, A]
  torch::Tensor std = std::get<1>(actor_result);  // [A] -> broadcast

  torch::Tensor value = critic_->forward(x).squeeze(-1); // [E]

  auto action = mean + std * torch::randn_like(mean);
  auto log_prob =
      -0.5 * torch::sum(torch::pow((action - mean) / std, 2) +
                            2 * torch::log(std) + std::log(2 * M_PI),
                        -1); // [E]

  action = torch::clamp(action, -1.0, 1.0); // [E, A]

  return {action.cpu(), log_prob.cpu(), value.cpu()};
}

std::tuple<torch::Tensor, torch::Tensor>
PPOAgent::actor_forward(const torch::Tensor &obs) {
  torch::NoGradGuard ngg;
  torch::Tensor x = obs.to(device_);

  // 입력 텐서의 차원이 1이면 배치 차원(1)을 추가합니다.
  if (x.dim() == 1) {
    x = x.unsqueeze(0);
  }

  // Actor 네트워크를 통과시켜 평균(mean)과 표준편차(std)를 얻습니다.
  auto out = actor_->forward(x); // {mean, std} 튜플 반환

  // 결과를 CPU로 옮겨 반환합니다.
  return {std::get<0>(out).cpu(), std::get<1>(out).cpu()};
}

torch::Tensor PPOAgent::get_value(const torch::Tensor &obs) {
  torch::NoGradGuard no_grad;
  torch::Tensor x = obs.to(device_);
  if (x.dim() == 1)
    x = x.unsqueeze(0);
  return critic_->forward(x).squeeze(-1).cpu(); // [E]
}
// 모아둔 경험 데이터를 사용하여 신경망을 업데이트(학습)하는 함수의 구현입니다.
// 모아둔 경험 데이터를 사용하여 신경망을 업데이트(학습)하는 함수의 구현입니다.
void PPOAgent::update(const torch::Tensor &last_value,
                      const std::string &rollout_dump_dir, long dump_index) {
  // 1. 수익(Return)과 어드밴티지(Advantage) 계산
  storage.compute_returns_and_advantages(last_value, params_.gamma,
                                         params_.lambda);

  // 2. 롤아웃 데이터 디스크에 저장
  if (!rollout_dump_dir.empty() && dump_index > 0) {
    storage.dump_to_disk(rollout_dump_dir, dump_index);
  }

  // 신경망을 학습 모드로 설정합니다.
  actor_->train();
  critic_->train();

  // 2. 미니배치를 이용한 반복 학습
  for (int i = 0; i < params_.epochs; ++i) {
    auto batches = storage.get_batches(params_.mini_batch_size);
    for (const auto &batch : batches) {
      torch::Tensor obs_batch = batch.at("observations");
      torch::Tensor actions_batch = batch.at("actions");
      torch::Tensor old_log_probs_batch = batch.at("log_probs");
      torch::Tensor returns_batch = batch.at("returns");
      torch::Tensor old_values_batch = batch.at("values");
      torch::Tensor advantages_batch = batch.at("advantages");

      // (1) 어드밴티지 정규화 (미니배치 단위)
      advantages_batch = (advantages_batch - advantages_batch.mean()) /
                         (advantages_batch.std() + 1e-8);

      // (2) 정책(액터) 손실 계산
      auto actor_result = actor_->forward(obs_batch);
      torch::Tensor mean = std::get<0>(actor_result);
      torch::Tensor std = std::get<1>(actor_result);
      auto new_values = critic_->forward(obs_batch);
      auto new_log_probs =
          -0.5 * torch::sum(torch::pow((actions_batch - mean) / std, 2) +
                                2 * torch::log(std) + std::log(2 * M_PI),
                            -1, true);
      auto entropy =
          torch::sum(0.5 + 0.5 * std::log(2 * M_PI) + torch::log(std), -1)
              .mean();

      torch::Tensor ratio = torch::exp(new_log_probs - old_log_probs_batch);
      torch::Tensor surrogate1 = ratio * advantages_batch;
      torch::Tensor surrogate2 = torch::clamp(ratio, 1.0 - params_.clip_epsilon,
                                              1.0 + params_.clip_epsilon) *
                                 advantages_batch;
      torch::Tensor policy_loss = -torch::min(surrogate1, surrogate2).mean();

      // (3) 가치(크리틱) 손실 계산
      torch::Tensor value_pred_clipped =
          old_values_batch + torch::clamp(new_values - old_values_batch,
                                          -params_.clip_epsilon,
                                          params_.clip_epsilon);
      torch::Tensor value_loss1 = torch::mse_loss(new_values, returns_batch);
      torch::Tensor value_loss2 =
          torch::mse_loss(value_pred_clipped, returns_batch);
      torch::Tensor value_loss = 0.5 * torch::max(value_loss1, value_loss2);

      // (4) 총 손실 계산
      torch::Tensor loss = policy_loss - params_.ent_coef * entropy +
                           params_.vf_coef * value_loss;

      // --- 역전파 및 가중치 업데이트 ---
      actor_optimizer_.zero_grad();
      critic_optimizer_.zero_grad();
      loss.backward();
      torch::nn::utils::clip_grad_norm_(actor_->parameters(),
                                        params_.max_grad_norm);
      torch::nn::utils::clip_grad_norm_(critic_->parameters(),
                                        params_.max_grad_norm);
      actor_optimizer_.step();
      critic_optimizer_.step();
    }
  }
  // 한 번의 학습이 끝나면 저장소의 데이터를 비워 다음 데이터 수집을 준비합니다.
  storage.clear();
}

// 학습된 모델들을 파일로 저장하는 함수의 구현입니다.
void PPOAgent::save_models(const std::string &path) {
  // 액터와 크리틱 신경망을 각각 지정된 경로에 파일로 저장합니다.
  torch::save(actor_, path + "_actor.pt");
  torch::save(critic_, path + "_critic.pt");
  // 저장이 완료되었음을 콘솔에 출력합니다.
  std::cout << "Models saved to " << path << "_actor/critic.pt" << std::endl;
}

// 파일로부터 모델들을 불러오는 함수의 구현입니다.
void PPOAgent::load_models(const std::string &path) {
  try { // 파일이 없거나 손상되었을 경우의 오류를 처리하기 위해 try-catch 블록을
        // 사용합니다.
    // 지정된 경로에서 액터와 크리틱 신경망의 가중치를 불러옵니다.
    torch::load(actor_, path + "_actor.pt");
    torch::load(critic_, path + "_critic.pt");
    // 불러온 모델들을 계산을 수행할 장치(CPU 또는 GPU)로 보냅니다.
    actor_->to(device_);
    critic_->to(device_);
    // 로드가 완료되었음을 콘솔에 출력합니다.
    std::cout << "Models loaded from " << path << "_actor/critic.pt"
              << std::endl;
  } catch (
      const c10::Error &e) { // LibTorch 관련 오류가 발생했을 때 실행됩니다.
    // 오류 메시지를 콘솔에 출력합니다.
    std::cerr << "Error loading models: " << e.msg() << std::endl;
  }
}

// 학습률을 업데이트하는 함수의 구현입니다.
void PPOAgent::update_learning_rate(float new_lr) {
  // 액터 옵티마이저가 사용하는 학습률을 새로운 값(new_lr)으로 변경합니다.
  for (auto &group : actor_optimizer_.param_groups()) {
    group.options().set_lr(new_lr);
  }
  // 크리틱 옵티마이저가 사용하는 학습률도 새로운 값으로 변경합니다.
  for (auto &group : critic_optimizer_.param_groups()) {
    group.options().set_lr(new_lr);
  }
}

// 옵티마이저 상태 저장
void PPOAgent::save_optimizers(const std::string &path) {
  torch::serialize::OutputArchive actor_optim_archive, critic_optim_archive;
  actor_optimizer_.save(actor_optim_archive);
  critic_optimizer_.save(critic_optim_archive);
  actor_optim_archive.save_to(path + "_actor_optim.pt");
  critic_optim_archive.save_to(path + "_critic_optim.pt");
}

// 옵티마이저 상태 로드
void PPOAgent::load_optimizers(const std::string &path) {
  torch::serialize::InputArchive actor_optim_archive, critic_optim_archive;
  actor_optim_archive.load_from(path + "_actor_optim.pt");
  critic_optim_archive.load_from(path + "_critic_optim.pt");
  actor_optimizer_.load(actor_optim_archive);
  critic_optimizer_.load(critic_optim_archive);
}

// 얕은 리플레이 업데이트 함수
void PPOAgent::update_with_replay(
    const std::vector<std::map<std::string, torch::Tensor>> &batches,
    int epochs, float clip_eps, float loss_coef) {
  if (batches.empty() || loss_coef <= 0.0f)
    return;

  actor_->train();
  critic_->train();

  for (int e = 0; e < epochs; ++e) {
    for (const auto &batch : batches) {
      // 배치 데이터를 GPU로 이동
      torch::Tensor obs_batch = batch.at("observations").to(device_);
      torch::Tensor actions_batch = batch.at("actions").to(device_);
      torch::Tensor old_logp_batch =
          batch.at("log_probs").to(device_).view({-1});
      torch::Tensor returns_batch = batch.at("returns").to(device_).view({-1});
      torch::Tensor old_values_batch =
          batch.at("values").to(device_).view({-1});
      torch::Tensor adv_batch = batch.at("advantages").to(device_).view({-1});

      // 어드밴티지 정규화
      adv_batch = (adv_batch - adv_batch.mean()) / (adv_batch.std() + 1e-8);

      // 손실 계산 (기존 update 함수와 거의 동일)
      auto actor_out = actor_->forward(obs_batch);
      torch::Tensor mean = std::get<0>(actor_out);
      torch::Tensor std = std::get<1>(actor_out);
      torch::Tensor new_values = critic_->forward(obs_batch).squeeze(-1);

      torch::Tensor new_logp =
          -0.5 * torch::sum(torch::pow((actions_batch - mean) / std, 2) +
                                2 * torch::log(std) + std::log(2 * M_PI),
                            -1);
      torch::Tensor ratio = torch::exp(new_logp - old_logp_batch);
      torch::Tensor surr1 = ratio * adv_batch;
      torch::Tensor surr2 =
          torch::clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_batch;
      torch::Tensor policy_loss = -torch::min(surr1, surr2).mean();

      torch::Tensor vpred_clip =
          old_values_batch +
          torch::clamp(new_values - old_values_batch, -clip_eps, clip_eps);
      torch::Tensor vloss =
          0.5 * torch::max(torch::mse_loss(new_values, returns_batch),
                           torch::mse_loss(vpred_clip, returns_batch));

      torch::Tensor entropy =
          (0.5 + 0.5 * std::log(2 * M_PI) + torch::log(std)).sum(-1).mean();

      // 리플레이 손실 계수(loss_coef) 적용
      torch::Tensor loss =
          loss_coef *
          (policy_loss - params_.ent_coef * entropy + params_.vf_coef * vloss);

      // 옵티마이저 업데이트
      actor_optimizer_.zero_grad();
      critic_optimizer_.zero_grad();
      loss.backward();
      torch::nn::utils::clip_grad_norm_(actor_->parameters(),
                                        params_.max_grad_norm);
      torch::nn::utils::clip_grad_norm_(critic_->parameters(),
                                        params_.max_grad_norm);
      actor_optimizer_.step();
      critic_optimizer_.step();
    }
  }
}
