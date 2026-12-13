cmake_minimum_required(VERSION 3.16)
project(vkLayer_tuning LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)

add_compile_options($<$<CXX_COMPILER_ID:GNU,Clang>:-fno-exceptions>)
add_compile_options($<$<CXX_COMPILER_ID:Clang>:-fno-exceptions>)
add_compile_options($<$<CXX_COMPILER_ID:MSVC>:/EHs-c->)

find_package(Vulkan REQUIRED)
find_path(XXHASH_INCLUDE_DIR xxhash.h REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PANGOCAIRO REQUIRED pangocairo)
pkg_check_modules(SHADERC REQUIRED shaderc)
pkg_check_modules(WAYLAND_CLIENT REQUIRED wayland-client)

set(VKT_CORE_SOURCES
  layer/src/vkt_tracker.cpp
  layer/src/vkt_clock.cpp
  layer/src/vkt_wait.cpp
  layer/src/vkt_config.cpp
  layer/src/vkt_stats.cpp
  layer/src/vkt_memory.cpp
  layer/src/vkt_resource.cpp
  layer/src/vkt_bind.cpp
  layer/src/vkt_drm_vrr.cpp
  layer/src/vkt_gpu_busy.cpp
  layer/src/vkt_rate_ctrl.cpp
  layer/src/vkt_jit_ctrl.cpp
  layer/src/vkt_pacer.cpp
  layer/src/vkt_shaders_macro.cpp
  layer/src/vkt_shaders.cpp
  layer/src/vkt_hud_format.cpp
  layer/src/vkt_wayland_input.cpp
  layer/src/vkt_hud_input.cpp
  layer/src/vkt_hud_render.cpp
  layer/src/vkt_hud_gpu.cpp
  layer/src/vkt_swapchain.cpp
  layer/src/vkt_device.cpp
  layer/src/vkt_device_patch.cpp
  layer/src/vkt_instance.cpp
  layer/src/vkt_queue.cpp
  layer/src/vkt_sync.cpp)

add_library(vkLayer_tuning SHARED
  ${VKT_CORE_SOURCES}
  layer/src/vkt_layer.cpp)

target_compile_definitions(vkLayer_tuning PRIVATE
  VK_USE_PLATFORM_WAYLAND_KHR
  VULKAN_HPP_NO_EXCEPTIONS
  VULKAN_HPP_NO_DEFAULT_DISPATCHER
  VULKAN_HPP_DISPATCH_LOADER_DYNAMIC=0)

target_include_directories(vkLayer_tuning SYSTEM PRIVATE
  ${Vulkan_INCLUDE_DIRS}
  ${XXHASH_INCLUDE_DIR}
  ${PANGOCAIRO_INCLUDE_DIRS}
  ${SHADERC_INCLUDE_DIRS}
  ${WAYLAND_CLIENT_INCLUDE_DIRS})

target_include_directories(vkLayer_tuning PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/layer/src)

target_link_libraries(vkLayer_tuning PRIVATE
  ${PANGOCAIRO_LIBRARIES}
  ${SHADERC_LIBRARIES}
  ${WAYLAND_CLIENT_LIBRARIES})

target_compile_definitions(vkLayer_tuning PRIVATE
  $<$<CXX_COMPILER_ID:Clang>:VKT_TSA_ENABLED=1>
  $<$<NOT:$<CXX_COMPILER_ID:Clang>>:VKT_TSA_ENABLED=0>)

target_compile_options(vkLayer_tuning PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wold-style-cast;-Wshadow;-Wdouble-promotion;-Woverloaded-virtual;-Wredundant-decls;-Wundef;-Wpedantic;-Werror=pedantic;-Werror=vla>
  $<$<CXX_COMPILER_ID:GNU>:-Wuseless-cast>
  $<$<CXX_COMPILER_ID:Clang>:-Wnull-conversion;-Wthread-safety>)

include(CheckIPOSupported)
check_ipo_supported(RESULT VKT_IPO_SUPPORTED LANGUAGES CXX)
if(VKT_IPO_SUPPORTED)
  set_target_properties(vkLayer_tuning PROPERTIES
    INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE
    INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO TRUE
    INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL TRUE)
endif()

set(VKT_LIBRARY_NAME
  "${CMAKE_SHARED_LIBRARY_PREFIX}vkLayer_tuning${CMAKE_SHARED_LIBRARY_SUFFIX}")

include(GNUInstallDirs)

set(VKT_LIBRARY_PATH "./${VKT_LIBRARY_NAME}")
configure_file(layer/vkLayer_tuning.json.in
  ${CMAKE_CURRENT_BINARY_DIR}/vkLayer_tuning.json @ONLY)

file(RELATIVE_PATH VKT_LIBRARY_PATH
  "${CMAKE_INSTALL_FULL_DATADIR}/vulkan/explicit_layer.d"
  "${CMAKE_INSTALL_FULL_LIBDIR}/${VKT_LIBRARY_NAME}")
configure_file(layer/vkLayer_tuning.json.in
  ${CMAKE_CURRENT_BINARY_DIR}/vkLayer_tuning.install.json @ONLY)

install(TARGETS vkLayer_tuning
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/vkLayer_tuning.install.json
  DESTINATION ${CMAKE_INSTALL_DATADIR}/vulkan/explicit_layer.d
  RENAME vkLayer_tuning.json)
