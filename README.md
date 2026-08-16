# quad_rl

Experimental quadruped reinforcement-learning implementation in C++17 using MuJoCo and LibTorch.

## Status

This repository contains research code for training and visualizing a quadruped policy. It is an experimental project, not a production-ready robotics stack.

## Source layout

- `include/`: environment, agent, network, and storage interfaces
- `src/`: training and viewer implementations
- `models/`: MuJoCo model assets
- `CMakeLists.txt`: CMake build definition

## Build

Install MuJoCo, LibTorch, CMake, a C++17 compiler, and GLFW. Then configure paths for the local environment:

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build build --config Release
```

The current CMake configuration contains local fallback paths. Override them explicitly rather than relying on those defaults.

## Repository policy

Generated build files, logs, rollouts, and model checkpoints are intentionally excluded from Git. Store large training outputs in an external artifact store or a versioned release.

> Removing files in this cleanup does not remove them from earlier Git history. A separate history rewrite is required to reduce the remote repository size.
