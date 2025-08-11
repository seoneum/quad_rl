// ppo_agent.h - PPO(Proximal Policy Optimization) 알고리즘을 사용하여 로봇을
// 학습시키는 '에이전트'를 정의하는 파일입니다. 에이전트는 로봇의 두뇌(신경망)를
// 가지고 학습 과정을 총괄하는 주체입니다.

#pragma once // 이 헤더 파일이 한 번만 포함되도록 합니다.

#include "network.h" // 액터와 크리틱 신경망의 설계도(network.h)를 가져옵니다.
#include "storage.h" // 학습에 필요한 경험 데이터를 저장하는 공간(storage.h)의 설계도를 가져옵니다.
#include <map>
#include <memory> // C++의 스마트 포인터(메모리 관리를 도와주는 도구)를 사용하기 위해 포함합니다.
#include <string>
#include <torch/torch.h> // LibTorch 라이브러리를 사용합니다.
#include <vector>        // C++의 동적 배열(vector)을 사용하기 위해 포함합니다.

// PPO 알고리즘의 여러 가지 설정 값(하이퍼파라미터)들을 하나로 묶어 관리하는
// 구조체입니다. 이 값들을 조절하여 학습의 성능과 속도를 바꿀 수 있습니다.
struct PPOHyperparameters {
  float learning_rate =
      3e-5f; // 학습률: 신경망이 한 번에 얼마나 많이 배울지를 정하는 값입니다.
             // 너무 크면 불안정하고, 너무 작으면 느립니다.
  float gamma = 0.99f;  // 할인율(Discount Factor): 미래에 받을 보상을 현재
                        // 가치로 환산할 때 얼마나 할인할지를 정합니다. 1에
                        // 가까울수록 먼 미래의 보상도 중요하게 생각합니다.
  float lambda = 0.95f; // GAE(Generalized Advantage Estimation) 람다: 보상을
                        // 계산할 때 사용하는 파라미터로, 예측의 정확성과 편향
                        // 사이의 균형을 조절합니다.
  float clip_epsilon =
      0.2f; // 클리핑 엡실론: PPO의 핵심 파라미터로, 정책(행동 방식)이 한 번에
            // 너무 많이 변하지 않도록 제한하는 값입니다.
  float vf_coef = 0.5f; // 가치 함수 계수: 총 손실(Loss)에서 크리틱(가치 평가)의
                        // 손실이 차지하는 비중을 조절합니다.
  float ent_coef =
      0.0f; // 엔트로피 계수: 로봇이 좀 더 다양하고 무작위적인 행동을 하도록
            // 장려하는 값입니다. 탐험(Exploration)을 돕습니다.
  int epochs = 10; // 에폭 수: 한 번 모은 데이터를 가지고 몇 번 반복해서
                   // 학습할지를 정합니다.
  int mini_batch_size =
      64; // 미니배치 크기: 전체 데이터를 작은 묶음(미니배치)으로 나누어
          // 학습하는데, 그 묶음의 크기입니다.
  float max_grad_norm =
      0.5f; // 그래디언트 클리핑 최대값: 학습 중 그래디언트(가중치를 업데이트할
            // 방향과 크기)가 너무 커져서 학습이 불안정해지는 것을 막기 위한
            // 한계값입니다.
  int num_steps = 2048; // 스텝 수: 한 번의 학습 업데이트를 위해 몇 번의
                        // 행동-보상 경험을 모을지를 정합니다.
  int num_envs = 1;     // 환경 수: 동시에 몇 개의 시뮬레이션 환경을 돌릴지를
                        // 정합니다. (지금은 1개)
};

// PPO 에이전트 클래스(설계도)입니다.
class PPOAgent {
public: // 이 클래스 외부에서도 접근할 수 있는 멤버들입니다.
  // PPOAgent의 생성자입니다.
  // obs_dim: 관측값의 개수
  // action_dim: 행동의 개수
  // params: 위에서 정의한 하이퍼파라미터 설정값
  // device: 계산을 CPU에서 할지, GPU(CUDA)에서 할지 정하는 장치 정보
  PPOAgent(int64_t obs_dim, int64_t action_dim,
           const PPOHyperparameters &params, torch::Device device);

  // Actor의 순전파 결과를 직접 얻기 위한 유틸리티 함수
  std::tuple<torch::Tensor, torch::Tensor>
  actor_forward(const torch::Tensor &obs);
  // 주어진 관측값(obs)을 바탕으로 다음에 할 행동을 선택하는 함수입니다.
  // 반환값: 선택된 행동, 그 행동의 로그 확률, 그리고 현재 상태의 가치 평가
  // 점수입니다.
  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
  select_action(const torch::Tensor &obs);

  // 주어진 관측값(obs)에 대한 상태 가치를 크리틱 신경망을 통해 계산하여
  // 반환합니다.
  torch::Tensor get_value(const torch::Tensor &obs);

  // 모아둔 경험 데이터를 사용해서 신경망(액터와 크리틱)을 업데이트(학습)하는
  // 함수입니다. last_value: 데이터 수집 마지막 단계에서의 상태 가치입니다.
  void update(const torch::Tensor &last_value);
  void update(const torch::Tensor &last_value,
              const std::string &rollout_dump_dir, long dump_index);

  // 학습된 신경망 모델(액터와 크리틱)을 파일로 저장하는 함수입니다.
  // path: 저장할 파일 경로의 기본 이름입니다.
  void save_models(const std::string &path);

  // 파일에 저장된 신경망 모델을 불러오는 함수입니다.
  // path: 불러올 파일 경로의 기본 이름입니다.
  void load_models(const std::string &path);

  // 학습률을 동적으로 변경하는 함수입니다. (학습률 스케줄링)
  // new_lr: 새로 적용할 학습률입니다.
  void update_learning_rate(float new_lr);

  void save_optimizers(const std::string &path);
  void load_optimizers(const std::string &path);

  void update_with_replay(
      const std::vector<std::map<std::string, torch::Tensor>> &batches,
      int epochs, float clip_epsilon, float loss_coef);

  // 경험 데이터를 저장하는 공간입니다. main 함수에서도 접근해야 해서 public으로
  // 두었습니다.
  Storage storage;

private: // 이 클래스 내부에서만 접근할 수 있는 멤버들입니다.
  PPOHyperparameters params_; // 하이퍼파라미터 설정값을 저장하는 변수입니다.
  torch::Device device_; // 계산 장치(CPU 또는 GPU) 정보를 저장하는 변수입니다.

  Actor actor_;   // 행동을 결정하는 액터 신경망입니다.
  Critic critic_; // 상태를 평가하는 크리틱 신경망입니다.

  // 옵티마이저(Optimizer): 계산된 손실(Loss)을 바탕으로 신경망의 가중치를
  // 실제로 업데이트하는 역할을 합니다.
  torch::optim::Adam
      actor_optimizer_; // 액터 신경망을 위한 Adam 옵티마이저입니다.
  torch::optim::Adam
      critic_optimizer_; // 크리틱 신경망을 위한 Adam 옵티마이저입니다.
};
