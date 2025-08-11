#pragma once
#include <map>
#include <string>
#include <torch/torch.h>
#include <vector>

// 로드된 리플레이 배치들을 담을 구조체
struct ReplayBatches {
  std::vector<std::map<std::string, torch::Tensor>> batches;
};

// 디렉토리에서 롤아웃 파일들을 읽어 리플레이 배치를 생성하는 함수
ReplayBatches load_replay_batches(const std::string &dir, int max_files,
                                  int mini_batch_size);

// --- 2. src/replay_loader.cpp (새 파일 생성) ---
#include "replay_loader.h"
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

// 문자열 접두사/접미사 확인 유틸리티
static bool has_prefix(const std::string &s, const std::string &p) {
  return s.rfind(p, 0) == 0;
}
static bool has_suffix(const std::string &s, const std::string &suf) {
  return s.size() >= suf.size() &&
         s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

ReplayBatches load_replay_batches(const std::string &dir, int max_files,
                                  int mini_batch_size) {
  ReplayBatches out;
  std::vector<fs::path> files;
  std::error_code ec;
  if (!fs::exists(dir, ec))
    return out;

  // 디렉토리에서 rollout_*.pt 파일 목록 수집
  for (auto &e : fs::directory_iterator(dir, ec)) {
    if (e.is_regular_file()) {
      auto name = e.path().filename().string();
      if (has_prefix(name, "rollout_") && has_suffix(name, ".pt")) {
        files.push_back(e.path());
      }
    }
  }
  if (files.empty())
    return out;

  // 최신 파일 순으로 정렬하고, max_files 개수만큼만 사용
  std::sort(files.begin(), files.end());
  if ((int)files.size() > max_files) {
    files.erase(files.begin(), files.end() - max_files);
  }

  // 모든 롤아웃 파일의 데이터를 하나의 큰 텐서로 병합
  std::map<std::string, std::vector<torch::Tensor>> aggregated_tensors;
  for (const auto &p : files) {
    try {
      torch::serialize::InputArchive archive;
      archive.load_from(p.string());

      // 평탄화된 키 목록 (시퀀스 데이터는 제외)
      const std::vector<std::string> flat_keys = {
          "observations", "next_observations", "actions", "rewards",
          "dones",        "log_probs",         "values",  "returns",
          "advantages"};

      for (const auto &key : flat_keys) {
        torch::Tensor tensor;
        archive.read(key, tensor);
        aggregated_tensors[key].push_back(tensor);
      }
    } catch (const c10::Error &e) {
      std::cerr << "[ReplayLoader] Failed to load " << p << " : " << e.msg()
                << std::endl;
    }
  }

  if (aggregated_tensors.empty())
    return out;

  // 병합된 텐서 맵 생성
  std::map<std::string, torch::Tensor> final_tensors;
  for (auto const &[key, tensor_list] : aggregated_tensors) {
    final_tensors[key] = torch::cat(tensor_list, 0);
  }

  // 데이터를 섞어서 미니배치로 분할
  int64_t N = final_tensors.at("observations").size(0);
  torch::Tensor indices = torch::randperm(N, torch::kLong);

  for (int64_t s = 0; s < N; s += mini_batch_size) {
    int64_t e = std::min(s + (int64_t)mini_batch_size, N);
    auto batch_indices = indices.slice(0, s, e);

    std::map<std::string, torch::Tensor> batch;
    for (auto const &[key, tensor] : final_tensors) {
      batch[key] = tensor.index_select(0, batch_indices);
    }
    out.batches.push_back(std::move(batch));
  }

  return out;
}
