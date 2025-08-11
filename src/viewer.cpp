// src/viewer.cpp
// 학습된 정책을 시각화하는 뷰어 프로그램

#include "ppo_agent.h"
#include "quad_env.h"
#include <GLFW/glfw3.h>
#include <iostream>
#include <mujoco/mujoco.h>
#include <string>
#include <torch/torch.h>

// 전역 MuJoCo 포인터(콜백에서 접근 용)
static mjModel *m = nullptr;
static mjData *d = nullptr;

// MuJoCo 시각화 관련 전역 변수
mjvCamera cam;
mjvOption opt;
mjvScene scn;
mjrContext con;

// 마우스 제어 관련 전역 변수
bool button_left = false;
bool button_middle = false;
bool button_right = false;
double lastx = 0;
double lasty = 0;

// 마우스 클릭 콜백
void mouse_button(GLFWwindow *window, int button, int act, int mods) {
  button_left =
      (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS);
  button_middle =
      (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS);
  button_right =
      (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS);
  glfwGetCursorPos(window, &lastx, &lasty);
}

// 마우스 이동 콜백
void mouse_move(GLFWwindow *window, double xpos, double ypos) {
  if (!button_left && !button_middle && !button_right)
    return;

  double dx = xpos - lastx;
  double dy = ypos - lasty;
  lastx = xpos;
  lasty = ypos;

  bool mod_shift = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) ||
                   (glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);

  if (button_right) {
    mod_shift ? mjv_moveCamera(m, mjMOUSE_ZOOM, dx, dy, &scn, &cam)
              : mjv_moveCamera(m, mjMOUSE_ROTATE_V, dx, dy, &scn, &cam);
  } else if (button_left) {
    mjv_moveCamera(m, mjMOUSE_ROTATE_H, dx, dy, &scn, &cam);
  } else if (button_middle) {
    mjv_moveCamera(m, mjMOUSE_MOVE_H, dx, dy, &scn, &cam);
  }
}

// 마우스 스크롤 콜백
void scroll(GLFWwindow *window, double xoffset, double yoffset) {
  mjv_moveCamera(m, mjMOUSE_ZOOM, 0, -5 * yoffset, &scn, &cam);
}

int main(int argc, const char **argv) {
  // 사용: quad_viewer <model.xml> <policy_prefix>
  if (argc != 3) {
    std::cerr << "Usage: " << argv[0]
              << " <path_to_model.xml> <path_to_policy_prefix>\n"
              << "  Ex) ./quad_viewer model.xml ./quadruped_model\n"
              << "  Loads ./quadruped_model_actor.pt and _critic.pt\n";
    return 1;
  }

  std::string model_path = argv[1];
  std::string policy_base = argv[2];

  // 환경 초기화
  QuadrupedEnv env(model_path);
  m = env.model();
  d = env.data();

  int64_t obs_dim = env.get_obs_dim();
  int64_t action_dim = env.get_action_dim();
  std::cout << "obs_dim=" << obs_dim << ", action_dim=" << action_dim << "\n";

  // 장치 설정
  torch::Device device =
      torch::cuda::is_available() ? torch::kCUDA : torch::kCPU;
  std::cout << (device.is_cuda() ? "Using CUDA" : "Using CPU") << std::endl;

  // 에이전트 초기화 및 정책 로드
  PPOHyperparameters params;
  PPOAgent agent(obs_dim, action_dim, params, device);
  agent.load_models(policy_base); // prefix_actor.pt / prefix_critic.pt

  // GLFW 초기화
  if (!glfwInit())
    mju_error("Could not initialize GLFW");
  GLFWwindow *window =
      glfwCreateWindow(1280, 800, "Quadruped RL Viewer", NULL, NULL);
  if (!window) {
    glfwTerminate();
    mju_error("Could not create GLFW window");
  }
  glfwMakeContextCurrent(window);
  glfwSwapInterval(1);

  // MuJoCo 시각화 초기화
  mjv_defaultCamera(&cam);
  mjv_defaultOption(&opt);
  mjv_makeScene(m, &scn, 2000);
  mjr_defaultContext(&con);
  mjr_makeContext(m, &con, mjFONTSCALE_150);

  // 콜백 등록
  glfwSetKeyCallback(
      window, [](GLFWwindow *window, int key, int scancode, int act, int mods) {
        if (act == GLFW_PRESS && key == GLFW_KEY_ESCAPE) {
          glfwSetWindowShouldClose(window, GLFW_TRUE);
        }
      });
  glfwSetMouseButtonCallback(window, mouse_button);
  glfwSetCursorPosCallback(window, mouse_move);
  glfwSetScrollCallback(window, scroll);

  // 시뮬레이션 루프
  torch::Tensor obs = env.reset(); // [obs_dim], CPU
  while (!glfwWindowShouldClose(window)) {
    mjtNum simstart = d->time;
    while (d->time - simstart < 1.0 / 60.0) {
      torch::NoGradGuard no_grad;
      auto [action_b, logp_b, value_b] =
          agent.select_action(obs); // CPU 텐서 반환
      torch::Tensor action = action_b;
      if (action.dim() == 2 && action.size(0) == 1)
        action = action.squeeze(0); // [A]

      auto [next_obs, reward, done] = env.step(action.to(torch::kFloat32));
      obs = next_obs;
      if (done)
        obs = env.reset();
    }

    // 렌더링
    mjrRect viewport = {0, 0, 0, 0};
    glfwGetFramebufferSize(window, &viewport.width, &viewport.height);
    mjv_updateScene(m, d, &opt, NULL, &cam, mjCAT_ALL, &scn);
    mjr_render(viewport, &scn, &con);

    glfwSwapBuffers(window);
    glfwPollEvents();
  }

  // 정리
  mjv_freeScene(&scn);
  mjr_freeContext(&con);
  glfwTerminate();
  return 0;
}
