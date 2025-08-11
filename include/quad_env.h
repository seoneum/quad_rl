// quad_env.h - 개선된 4족 보행 로봇 시뮬레이션 환경 헤더

#pragma once
#include <mujoco/mujoco.h>
#include <string>
#include <torch/torch.h>
#include <tuple>
#include <vector>

class QuadrupedEnv {
public:
  // 생성자
  QuadrupedEnv(const std::string &model_path);

  // 환경 인터페이스
  torch::Tensor reset();
  std::tuple<torch::Tensor, float, bool> step(const torch::Tensor &action);

  // 차원 정보
  int get_obs_dim() const;
  int get_action_dim() const;

  // 공개 유틸리티 함수
  float get_current_height() const;
  void set_target_height(float height);

  mjModel *model() const { return m_; }
  mjData *data() const { return d_; }

private:
  // 내부 계산 함수들
  torch::Tensor get_observation();
  float calculate_reward(const torch::Tensor &action);
  bool is_done();

  // 새로 추가된 헬퍼 함수들
  torch::Tensor get_foot_contacts();
  torch::Tensor get_center_of_mass();
  float calculate_foot_contact_reward();
  float calculate_com_balance_reward();
  float calculate_joint_limit_penalty();

  // MuJoCo 관련 멤버
  mjModel *m_ = nullptr;
  mjData *d_ = nullptr;

  // 로봇 파트 ID들
  int base_body_id_;
  int base_collision_geom_id_;
  int ground_geom_id_;
  torch::Tensor filtered_action_;
  int frame_skip_ = 5;
  double action_smooth_tau_ = 0.2;
  std::vector<int> thigh_geom_ids_;
  std::vector<int> foot_geom_ids_; // 발 ID 추가

  // 상태 변수들
  torch::Tensor previous_action_;
  float initial_height_;
  float target_height_;
  int current_stage_;

  // 상수들 (필요시 조정 가능)
  static constexpr float DEFAULT_TARGET_HEIGHT = 0.35f;
  static constexpr float MIN_HEIGHT_THRESHOLD = 0.1f;
  static constexpr float ORIENTATION_THRESHOLD = 0.5f;
};
