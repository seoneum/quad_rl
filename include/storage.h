// storage.h - 강화학습 에이전트가 경험한 데이터들을 임시로 저장하는 '저장소'를
// 정의하는 파일입니다. 로봇이 시뮬레이션 환경과 상호작용하며 얻는 모든
// 정보(관측, 행동, 보상 등)가 여기에 기록됩니다.

#pragma once // 헤더 파일 중복 포함 방지

#include <map>    // C++ 맵(키-값 쌍으로 데이터를 저장하는 구조)을 사용합니다.
#include <string> // C++ 문자열을 사용합니다.
#include <torch/torch.h> // LibTorch 라이브러리를 사용합니다.
#include <vector>        // C++ 동적 배열(vector)을 사용합니다.

// Storage 클래스(설계도): 롤아웃 버퍼(Rollout Buffer)라고도 불리며, 학습에
// 사용할 데이터를 모아두는 역할을 합니다.
class Storage {
public: // 클래스 외부에서 접근 가능한 멤버들입니다.
  // 생성자: 저장소를 처음 만들 때 호출됩니다.
  // num_steps: 한 번의 학습 업데이트 전에 몇 스텝의 데이터를 모을지 결정합니다.
  // num_envs: 동시에 실행되는 환경의 수입니다. (지금은 1)
  // obs_shape: 하나의 관측값 데이터의 모양(차원)입니다.
  // action_shape: 하나의 행동 데이터의 모양(차원)입니다.
  // device: 이 데이터들을 CPU에 저장할지 GPU에 저장할지 결정합니다.
  Storage(int64_t num_steps, int64_t num_envs, torch::IntArrayRef obs_shape,
          torch::IntArrayRef action_shape, torch::Device device);

  // 한 스텝의 경험 데이터를 저장소에 추가하는 함수입니다.
  // obs: 현재 관측값
  // action: 취한 행동
  // log_prob: 그 행동을 할 로그 확률
  // value: 현재 상태의 가치 평가
  // reward: 받은 보상
  // done: 에피소드 종료 여부
  void add(const torch::Tensor &obs, const torch::Tensor &action,
           const torch::Tensor &log_prob, const torch::Tensor &value,
           const torch::Tensor &reward, const torch::Tensor &done);

  void dump_to_disk(const std::string &dir,
                    long index); // 인덱스를 사용해 롤아웃 저장

  // 저장된 데이터(보상, 가치)를 바탕으로 '수익(Return)'과
  // '어드밴티지(Advantage)'를 계산하는 함수입니다. 수익: 현재부터 에피소드가
  // 끝날 때까지 받을 총 보상의 합계입니다. 어드밴티지: 특정 행동이 평균적인
  // 행동보다 얼마나 더 좋았는지를 나타내는 지표입니다. last_value: 데이터 수집
  // 마지막 스텝에서의 상태 가치 평가입니다. gamma: 미래 보상에 대한
  // 할인율입니다. lambda: GAE(Generalized Advantage Estimation) 계산에 사용되는
  // 파라미터입니다.
  void compute_returns_and_advantages(const torch::Tensor &last_value,
                                      float gamma, float lambda);

  // 저장된 전체 데이터를 학습에 사용하기 좋게 작은 묶음(미니배치)으로 만들어
  // 반환하는 함수입니다. batch_size: 하나의 미니배치에 들어갈 데이터의
  // 개수입니다. advantages: 위에서 계산된 어드밴티지 텐서입니다. 반환값: 여러
  // 개의 미니배치 묶음입니다. 각 미니배치는 맵(map) 형태로, "observations",
  // "actions" 등의 키로 데이터에 접근할 수 있습니다.
  std::vector<std::map<std::string, torch::Tensor>>
  get_batches(int mini_batch_size);

  // 저장소의 데이터를 초기화하여 다음 데이터 수집을 준비하는 함수입니다.
  void clear();

  // 저장소에서 사용하는 텐서(다차원 배열)들입니다.
  torch::Tensor observations; // 관측값들을 저장합니다.
  torch::Tensor actions;      // 행동들을 저장합니다.
  torch::Tensor log_probs;    // 행동의 로그 확률들을 저장합니다.
  torch::Tensor values;       // 각 상태의 가치 평가들을 저장합니다.
  torch::Tensor rewards;      // 받은 보상들을 저장합니다.
  torch::Tensor dones;        // 에피소드 종료 여부들을 저장합니다.
  torch::Tensor returns;      // 계산된 수익들을 저장합니다.
  torch::Tensor advantages;   // 계산된 어드밴티지들을 저장합니다.

  // 저장소의 크기 및 설정 관련 변수들입니다.
  torch::Device device; // 데이터가 저장될 장치(CPU/GPU)입니다.
  int64_t num_steps;    // 총 스텝 수
  int64_t num_envs;     // 환경 수
  int64_t step =
      0; // 현재 몇 번째 스텝의 데이터를 저장하고 있는지 가리키는 인덱스입니다.
};
