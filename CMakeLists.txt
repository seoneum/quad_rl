# ==============================================================================
# 프로젝트 기본 설정
# ==============================================================================
cmake_minimum_required(VERSION 3.16)
project(QuadrupedRL_Spot CXX)

# C++17 표준 설정 (LibTorch 요구 사항)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 위치 독립 코드(PIC) 설정 (-fPIC 플래그 활성화)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# 기본 빌드 타입을 Release로 설정
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug, Release, RelWithDebInfo, MinSizeRel)" FORCE)
endif()


# ==============================================================================
# 의존성 찾기 (Dependencies)
# ==============================================================================

# --- LibTorch ---
if(NOT CMAKE_PREFIX_PATH)
    set(CMAKE_PREFIX_PATH "/home/seoneum/libtorch") # 사용자 환경에 맞게 수정하세요.
    message(STATUS "Using default LibTorch path: ${CMAKE_PREFIX_PATH}")
endif()
find_package(Torch REQUIRED)
message(STATUS "Found LibTorch: ${TORCH_LIBRARIES}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# --- MuJoCo ---
if(NOT mujoco_DIR)
    set(mujoco_DIR "$ENV{HOME}/mujoco/mujoco/installed/lib/cmake/mujoco") # 사용자 환경에 맞게 수정하세요.
endif()
find_package(mujoco REQUIRED)
message(STATUS "Found MuJoCo: mujoco::mujoco")

# --- GLFW (시각화를 위해 추가) ---
find_package(glfw3 REQUIRED)
message(STATUS "Found GLFW3: ${glfw3_LIBRARIES}")

# --- OpenMP (병렬 처리를 위해 추가) ---
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    message(STATUS "Found OpenMP for C++")
endif()

# --- CUDA 및 cuDNN (선택 사항) ---
find_package(CUDA 11.8 QUIET)
if(CUDA_FOUND)
    message(STATUS "Found CUDA: ${CUDA_VERSION_STRING}")
    find_path(CUDNN_INCLUDE_DIR cudnn.h HINTS ${CUDA_TOOLKIT_ROOT_DIR} PATH_SUFFIXES include)
    find_library(CUDNN_LIBRARY cudnn HINTS ${CUDA_TOOLKIT_ROOT_DIR} PATH_SUFFIXES lib64 lib/x64 lib)

    if(CUDNN_INCLUDE_DIR AND CUDNN_LIBRARY)
        set(CUDNN_FOUND TRUE)
        message(STATUS "Found cuDNN: ${CUDNN_LIBRARY}")
    else()
        message(WARNING "Could not find cuDNN. Running on CPU.")
    endif()
else()
    message(STATUS "CUDA not found. Running on CPU.")
endif()


# ==============================================================================
# 공통 라이브러리 및 실행 파일 정의
# ==============================================================================

# --- 공통 정적 라이브러리 생성 ---
add_library(rl_core STATIC
    src/quad_env.cpp
    src/ppo_agent.cpp
    src/network.cpp
    src/storage.cpp
)
target_include_directories(rl_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${TORCH_INCLUDE_DIRS}
)
target_link_libraries(rl_core PUBLIC
    ${TORCH_LIBRARIES}
    mujoco::mujoco
    Threads::Threads
)
if(CUDNN_FOUND)
    target_include_directories(rl_core PUBLIC ${CUDNN_INCLUDE_DIR})
    target_link_libraries(rl_core PUBLIC ${CUDNN_LIBRARY})
    target_compile_definitions(rl_core PUBLIC USE_CUDA USE_CUDNN)
endif()

# --- 학습용 실행 파일 ---
add_executable(quad_rl src/main.cpp)
target_link_libraries(quad_rl PRIVATE rl_core)
# OpenMP 링크 및 컴파일 정의 추가
if(OpenMP_CXX_FOUND)
    target_link_libraries(quad_rl PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(quad_rl PRIVATE USE_OPENMP)
endif()

# --- 뷰어용 실행 파일 ---
add_executable(quad_viewer src/viewer.cpp)
target_link_libraries(quad_viewer PRIVATE rl_core glfw)


# ==============================================================================
# 타깃별 추가 설정 (컴파일 옵션, RPATH)
# ==============================================================================
function(configure_target_options TARGET_NAME)
    # --- 컴파일 옵션 ---
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${TARGET_NAME} PRIVATE
            -Wall -Wextra -Wno-unused-parameter -Wno-unused-variable -O3
        )
    endif()

    # --- RPATH 설정 ---
    if(UNIX)
        get_filename_component(_torch_prefix "${Torch_DIR}/../../.." ABSOLUTE)
        set(_torch_lib_dir "${_torch_prefix}/lib")
        
        get_target_property(_mujoco_lib mujoco::mujoco IMPORTED_LOCATION_RELEASE)
        if(NOT _mujoco_lib)
            get_target_property(_mujoco_lib mujoco::mujoco IMPORTED_LOCATION)
        endif()
        get_filename_component(_mujoco_lib_dir "${_mujoco_lib}" DIRECTORY)
        
        set_target_properties(${TARGET_NAME} PROPERTIES
            BUILD_RPATH "${_torch_lib_dir}:${_mujoco_lib_dir}"
            INSTALL_RPATH "${_torch_lib_dir}:${_mujoco_lib_dir}"
            INSTALL_RPATH_USE_LINK_PATH TRUE
        )
    endif()
endfunction()

configure_target_options(quad_rl)
configure_target_options(quad_viewer)


# ==============================================================================
# 빌드 정보 출력
# ==============================================================================
message(STATUS "==================================================")
message(STATUS "Build Configuration Summary")
message(STATUS "--------------------------------------------------")
message(STATUS "Build type:      ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ Compiler:    ${CMAKE_CXX_COMPILER}")
message(STATUS "C++ Flags:       ${CMAKE_CXX_FLAGS}")
message(STATUS "CUDA found:      ${CUDA_FOUND}")
if(CUDA_FOUND)
    message(STATUS "cuDNN found:     ${CUDNN_FOUND}")
endif()
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP enabled:  Yes")
else()
    message(STATUS "OpenMP enabled:  No")
endif()
message(STATUS "==================================================")

