// src/network.cpp
#include "network.h"
#include <iostream>

// ActorImpl 구현
ActorImpl::ActorImpl(int64_t obs_dim, int64_t action_dim)
    : fc1(obs_dim, 512),
      fc2(512, 256),
      fc3(256, 128),
      mean_layer(128, action_dim),
      ln1(torch::nn::LayerNormOptions({512})),  // 수정: 올바른 초기화
      ln2(torch::nn::LayerNormOptions({256})) {  // 수정: 올바른 초기화
    
    // 모든 모듈 등록
    register_module("fc1", fc1);
    register_module("fc2", fc2);
    register_module("fc3", fc3);
    register_module("mean_layer", mean_layer);
    register_module("ln1", ln1);
    register_module("ln2", ln2);
    
    // log_std를 학습 가능한 파라미터로 초기화
    log_std = register_parameter("log_std", 
        torch::zeros({action_dim}, torch::kFloat32));
    
    // 가중치 초기화
    this->apply([&](torch::nn::Module& module){ 
        init_weights(module, std::sqrt(2.0f)); 
    });
    
    // mean_layer는 작은 값으로 초기화 (안정적인 시작을 위해)
    init_weights(*mean_layer.get(), 0.01f);
    
    std::cout << "Actor network initialized with obs_dim=" << obs_dim 
              << ", action_dim=" << action_dim << std::endl;
}

std::tuple<torch::Tensor, torch::Tensor> ActorImpl::forward(torch::Tensor x) {
    // 순전파
    x = torch::relu(ln1(fc1(x)));
    x = torch::relu(ln2(fc2(x)));
    x = torch::relu(fc3(x));
    
    // 평균값 계산
    torch::Tensor mean = mean_layer(x);
    
    // 표준편차 계산 (log_std를 exp 변환, 값 범위 제한)
    torch::Tensor std = torch::exp(log_std.clamp(-20, 2));
    
    return {mean, std};
}

// CriticImpl 구현
CriticImpl::CriticImpl(int64_t obs_dim)
    : fc1(obs_dim, 256),
      fc2(256, 256),
      value_layer(256, 1) {
    
    // 모듈 등록
    register_module("fc1", fc1);
    register_module("fc2", fc2);
    register_module("value_layer", value_layer);
    
    // 가중치 초기화
    this->apply([&](torch::nn::Module& module){ 
        init_weights(module, std::sqrt(2.0f)); 
    });
    
    // value_layer는 작은 값으로 초기화
    init_weights(*value_layer.get(), 1.0f);
    
    std::cout << "Critic network initialized with obs_dim=" << obs_dim << std::endl;
}

torch::Tensor CriticImpl::forward(torch::Tensor x) {
    // 순전파
    x = torch::tanh(fc1(x));
    x = torch::tanh(fc2(x));
    return value_layer(x);
}
