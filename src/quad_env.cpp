// src/quad_env.cpp - 개선된 네 발 로봇 시뮬레이션 환경 (모델-코드 불일치 수정)

#include "quad_env.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <mujoco/mujoco.h>
#include <stdexcept>

// 생성자
QuadrupedEnv::QuadrupedEnv(const std::string &model_path)
    : initial_height_(0.15f), target_height_(0.6f),
      current_stage_(0) { // 목표 높이를 0.6f로 수정

  char error[1000];
  m_ = mj_loadXML(model_path.c_str(), nullptr, error, 1000);
  if (!m_) {
    throw std::runtime_error(std::string("Error loading model: ") + error);
  }
  d_ = mj_makeData(m_);
  if (!d_) {
    throw std::runtime_error("Failed to allocate mjData");
  }

  // 바닥(ground) 지오메트리 ID를 XML에 맞게 "floor"로 찾기
  ground_geom_id_ = mj_name2id(m_, mjOBJ_GEOM, "floor");
  if (ground_geom_id_ < 0) {
    std::cerr << "[Warning] Geom 'floor' not found. Assuming geom ID 0 is the "
                 "ground plane."
              << std::endl;
    ground_geom_id_ = 0;
  }

  // 이름으로 주요 바디/지오메트리 찾기
  base_body_id_ = mj_name2id(m_, mjOBJ_BODY, "torso");
  if (base_body_id_ < 0) {
    throw std::runtime_error("Required body 'torso' not found in model.");
  }
  base_collision_geom_id_ = mj_name2id(m_, mjOBJ_GEOM, "torso");
  if (base_collision_geom_id_ < 0) {
    throw std::runtime_error("Required geom 'torso' not found in model.");
  }

  const char *thigh_names[] = {"front_left_leg", "front_right_leg",
                               "back_left_leg", "back_right_leg"};
  for (const char *name : thigh_names) {
    int id = mj_name2id(m_, mjOBJ_GEOM, name);
    if (id != -1)
      thigh_geom_ids_.push_back(id);
  }

  // 발(foot) 지오메트리를 XML에 맞게 "shin"으로 간주하여 찾기
  const char *foot_names[] = {"front_left_shin", "front_right_shin",
                              "back_left_shin", "back_right_shin"};
  foot_geom_ids_.clear(); // 기존 목록을 비우고 새로 채움
  for (const char *name : foot_names) {
    int id = mj_name2id(m_, mjOBJ_GEOM, name);
    if (id != -1) {
      foot_geom_ids_.push_back(id);
    } else {
      std::cerr << "[Warning] Shin geom '" << name
                << "' not found. Contact detection might be incorrect."
                << std::endl;
    }
  }

  // 액션 관련 멤버 변수 초기화
  previous_action_ = torch::zeros({get_action_dim()}, torch::kFloat32);
  filtered_action_ = previous_action_.clone();
}

// 환경 리셋
torch::Tensor QuadrupedEnv::reset() {
  mj_resetData(m_, d_);
  previous_action_.zero_();
  filtered_action_.zero_();

  initial_height_ = static_cast<float>(d_->xpos[base_body_id_ * 3 + 2]);

  return get_observation();
}

// 환경 스텝 (보상/이전 액션 기준을 filtered_action_으로 수정)
std::tuple<torch::Tensor, float, bool>
QuadrupedEnv::step(const torch::Tensor &action_raw) {
  // 1. 액션에 EMA 필터 적용하여 부드럽게 만듦
  filtered_action_ =
      action_smooth_tau_ * filtered_action_ +
      (1.0 - action_smooth_tau_) * action_raw.to(torch::kFloat32);
  torch::Tensor scaled_action = filtered_action_.clamp(-1.0, 1.0).contiguous();

  // 2. 프레임스킵: 같은 액션을 여러 번 적용
  for (int s = 0; s < frame_skip_; ++s) {
    for (int i = 0; i < m_->nu; ++i) {
      double u = static_cast<double>(scaled_action[i].item<float>());

      // 3. 액션 스케일링: [-1,1] 출력을 실제 액추에이터 범위로 변환
      if (m_->actuator_ctrllimited[i]) {
        double lo = m_->actuator_ctrlrange[2 * i + 0];
        double hi = m_->actuator_ctrlrange[2 * i + 1];
        u = 0.5 * ((hi - lo) * u + (hi + lo));
      }
      d_->ctrl[i] = u;
    }
    mj_step(m_, d_);
  }

  torch::Tensor obs = get_observation();
  // 보상과 이전 액션 기록의 기준을 필터링된 액션으로 변경
  float reward = calculate_reward(filtered_action_);
  bool done = is_done();

  previous_action_ = filtered_action_.clone();

  return {obs, reward, done};
}

// 관측값 생성 (double -> float 안전 변환 적용)
torch::Tensor QuadrupedEnv::get_observation() {
  auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
  auto f64 = torch::TensorOptions().dtype(torch::kFloat64);
  torch::Tensor obs = torch::zeros({get_obs_dim()}, f32);
  int idx = 0;

  // 1. base body velocity
  {
    auto src = torch::from_blob(d_->cvel + base_body_id_ * 6, {6}, f64);
    obs.slice(0, idx, idx + 6).copy_(src.to(torch::kFloat32));
    idx += 6;
  }

  // 2. gravity vector in base frame
  {
    double gravity_world[3] = {0, 0, -1};
    double gravity_base[3];
    double base_rot_mat[9];
    mju_copy(base_rot_mat, d_->xmat + base_body_id_ * 9, 9);
    mjtNum world_to_body_rot[9];
    mju_transpose(world_to_body_rot, base_rot_mat, 3, 3);
    mju_mulMatVec(gravity_base, world_to_body_rot, gravity_world, 3, 3);
    auto src = torch::from_blob(gravity_base, {3}, f64);
    obs.slice(0, idx, idx + 3).copy_(src.to(torch::kFloat32));
    idx += 3;
  }

  // 3. joint position
  int nq_ex = std::max(0, m_->nq - 7);
  if (nq_ex > 0) {
    auto src = torch::from_blob(d_->qpos + 7, {nq_ex}, f64);
    obs.slice(0, idx, idx + nq_ex).copy_(src.to(torch::kFloat32));
    idx += nq_ex;
  }

  // 4. joint velocity
  int nv_ex = std::max(0, m_->nv - 6);
  if (nv_ex > 0) {
    auto src = torch::from_blob(d_->qvel + 6, {nv_ex}, f64);
    obs.slice(0, idx, idx + nv_ex).copy_(src.to(torch::kFloat32));
    idx += nv_ex;
  }

  // 5. previous action
  obs.slice(0, idx, idx + m_->nu).copy_(previous_action_);
  idx += m_->nu;

  // 6. foot contacts
  torch::Tensor foot_contacts = get_foot_contacts();
  obs.slice(0, idx, idx + 4).copy_(foot_contacts);
  idx += 4;

  // 7. center of mass
  torch::Tensor com = get_center_of_mass();
  obs.slice(0, idx, idx + 3).copy_(com);
  idx += 3;

  // 8. height error
  double current_height = d_->xpos[base_body_id_ * 3 + 2];
  obs.index_put_({idx}, static_cast<float>(target_height_ - current_height));
  idx += 1;

  return obs;
}

// 보상 함수 (filtered_action 기준)
float QuadrupedEnv::calculate_reward(const torch::Tensor &action_filtered) {
  float R = 0.0f;

  // 현재 높이와 자세(upright) 정보
  double current_height = d_->xpos[base_body_id_ * 3 + 2];
  double up_vec_z = d_->xmat[base_body_id_ * 9 + 8];

  // 1. 높이 보상
  float height_error = static_cast<float>(current_height - target_height_);
  R += 1.5f * std::exp(-50.0f * height_error * height_error);

  // 2. 자세 보상
  R += 1.0f * static_cast<float>(std::max(0.0, up_vec_z));

  // 3. 움직임 부드러움 보상 (filtered_action 기준)
  R +=
      0.2f * (1.0f - torch::mean(torch::abs(action_filtered - previous_action_))
                         .item<float>());

  // 4. 에너지 페널티 (토크)
  double torque_sum = 0.0;
  for (int i = 0; i < m_->nu; ++i) {
    torque_sum += std::abs(d_->qfrc_actuator[i]);
  }
  R -= 0.0002f * static_cast<float>(torque_sum);

  // 5. 행동 크기 페널티 (filtered_action 기준)
  float act_mag = torch::norm(action_filtered).item<float>();
  R -= 0.01f * act_mag;

  // 6. 생존 보너스
  R += 0.05f;

  return R;
}

// 발 접지 상태 확인 (안전한 ground_geom_id_ 사용)
torch::Tensor QuadrupedEnv::get_foot_contacts() {
  auto options = torch::TensorOptions().dtype(torch::kFloat32);
  torch::Tensor contacts = torch::zeros({4}, options);

  for (int i = 0; i < d_->ncon; ++i) {
    mjContact *con = d_->contact + i;

    bool geom1_is_ground = (con->geom1 == ground_geom_id_);
    bool geom2_is_ground = (con->geom2 == ground_geom_id_);

    if (geom1_is_ground || geom2_is_ground) {
      int other_geom_id = geom1_is_ground ? con->geom2 : con->geom1;
      for (size_t j = 0; j < foot_geom_ids_.size() && j < 4; ++j) {
        if (other_geom_id == foot_geom_ids_[j]) {
          contacts[j] = 1.0f;
        }
      }
    }
  }
  return contacts;
}

// 무게중심 계산
torch::Tensor QuadrupedEnv::get_center_of_mass() {
  auto options = torch::TensorOptions().dtype(torch::kFloat32);
  torch::Tensor com = torch::zeros({3}, options);

  double total_mass = 0.0;
  double com_pos[3] = {0, 0, 0};

  for (int i = 1; i < m_->nbody; ++i) { // body 0은 world
    double mass = m_->body_mass[i];
    if (mass > 0) {
      total_mass += mass;
      for (int j = 0; j < 3; ++j) {
        com_pos[j] += mass * d_->xpos[i * 3 + j];
      }
    }
  }

  if (total_mass > 0) {
    for (int j = 0; j < 3; ++j) {
      com_pos[j] /= total_mass;
      com[j] = com_pos[j];
    }
  }
  return com;
}

// 에피소드 종료 조건
bool QuadrupedEnv::is_done() {
  // 1. 높이 기반 종료
  double current_height = d_->xpos[base_body_id_ * 3 + 2];
  if (current_height < 0.1) {
    return true;
  }

  // 2. 기울기 기반 종료
  double up_vec_z = d_->xmat[base_body_id_ * 9 + 8];
  if (up_vec_z < 0.5) {
    return true;
  }

  // 3. 몸통 충돌 종료
  for (int i = 0; i < d_->ncon; ++i) {
    mjContact *con = d_->contact + i;
    bool geom1_is_ground = (con->geom1 == ground_geom_id_);
    bool geom2_is_ground = (con->geom2 == ground_geom_id_);

    if (geom1_is_ground || geom2_is_ground) {
      int other_geom_id = geom1_is_ground ? con->geom2 : con->geom1;
      if (other_geom_id == base_collision_geom_id_) {
        return true;
      }
      for (int thigh_id : thigh_geom_ids_) {
        if (other_geom_id == thigh_id) {
          return true;
        }
      }
    }
  }
  return false;
}

// --- 차원 정보 및 유틸리티 함수들 ---

int QuadrupedEnv::get_obs_dim() const {
  int nq_ex = std::max(0, m_->nq - 7);
  int nv_ex = std::max(0, m_->nv - 6);
  return 6 + 3 + nq_ex + nv_ex + m_->nu + 4 + 3 + 1;
}

int QuadrupedEnv::get_action_dim() const { return m_->nu; }

float QuadrupedEnv::get_current_height() const {
  return d_->xpos[base_body_id_ * 3 + 2];
}

void QuadrupedEnv::set_target_height(float height) { target_height_ = height; }
