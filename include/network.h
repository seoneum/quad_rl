// include/network.h
#pragma once
#include <torch/torch.h>
#include <vector>
#include <cmath>

// 가중치 초기화 헬퍼 함수
inline void init_weights(torch::nn::Module& module, float gain = std::sqrt(2.0f)) {
    if (auto* linear = module.as<torch::nn::Linear>()) {
        torch::nn::init::orthogonal_(linear->weight, gain);
        torch::nn::init::constant_(linear->bias, 0);
    }
}

// Actor 네트워크 구현
struct ActorImpl : torch::nn::Module {
    torch::nn::Linear fc1{nullptr}, fc2{nullptr}, fc3{nullptr}, mean_layer{nullptr};
    torch::nn::LayerNorm ln1{nullptr}, ln2{nullptr};
    torch::Tensor log_std;
    
    // 생성자 선언만 (구현은 cpp 파일에)
    ActorImpl(int64_t obs_dim, int64_t action_dim);
    
    // forward 함수 선언
    std::tuple<torch::Tensor, torch::Tensor> forward(torch::Tensor x);
};
TORCH_MODULE(Actor);

// Critic 네트워크 구현
struct CriticImpl : torch::nn::Module {
    torch::nn::Linear fc1{nullptr}, fc2{nullptr}, value_layer{nullptr};
    
    // 생성자 선언만 (구현은 cpp 파일에)
    CriticImpl(int64_t obs_dim);
    
    // forward 함수 선언
    torch::Tensor forward(torch::Tensor x);
};
TORCH_MODULE(Critic);
