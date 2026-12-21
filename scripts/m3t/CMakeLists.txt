cmake_minimum_required(VERSION 3.18)
project(sort_m3t LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)
find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)
find_package(glfw3 REQUIRED)
find_package(OpenMP REQUIRED)
if(NOT EXISTS "${M3T_SOURCE}/src/region_modality.cpp")
  message(FATAL_ERROR "Set M3T_SOURCE to the upstream M3T directory")
endif()
set(parts common body renderer_geometry renderer normal_renderer silhouette_renderer
    basic_depth_renderer model region_model camera color_histograms modality region_modality)
foreach(part IN LISTS parts)
  list(APPEND sources "${M3T_SOURCE}/src/${part}.cpp")
endforeach()
add_executable(sort_m3t tracker.cpp ${sources})
target_include_directories(sort_m3t PRIVATE "${M3T_SOURCE}/include" "${M3T_SOURCE}/third_party" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(sort_m3t PRIVATE Eigen3::Eigen ${OpenCV_LIBS} OpenGL::GL GLEW::GLEW glfw OpenMP::OpenMP_CXX)

# Cocoa requires a forward-compatible core context for OpenGL 3.2 and later.
if(APPLE)
  file(READ "${M3T_SOURCE}/src/renderer_geometry.cpp" renderer)
  string(REPLACE "    glfwWindowHint(GLFW_VISIBLE, GL_FALSE);"
    "    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);\n    glfwWindowHint(GLFW_VISIBLE, GL_FALSE);"
    renderer "${renderer}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/renderer_geometry.cpp" "${renderer}")
  list(REMOVE_ITEM sources "${M3T_SOURCE}/src/renderer_geometry.cpp")
  # A depth-only draw still needs a fragment shader on macOS core OpenGL.
  file(READ "${M3T_SOURCE}/src/basic_depth_renderer.cpp" depth)
  string(REPLACE "vertex_shader_code_.c_str(), &shader_program_"
    "vertex_shader_code_.c_str(), \"#version 330 core\\nvoid main() {}\", &shader_program_"
    depth "${depth}")
  string(REPLACE "GL_RENDERBUFFER, rbo_);\n  glBindFramebuffer"
    "GL_RENDERBUFFER, rbo_);\n  glDrawBuffer(GL_NONE);\n  glReadBuffer(GL_NONE);\n  glBindFramebuffer"
    depth "${depth}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/basic_depth_renderer.cpp" "${depth}")
  list(REMOVE_ITEM sources "${M3T_SOURCE}/src/basic_depth_renderer.cpp")
  set_property(TARGET sort_m3t PROPERTY SOURCES tracker.cpp ${sources}
    "${CMAKE_CURRENT_BINARY_DIR}/renderer_geometry.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/basic_depth_renderer.cpp")
endif()
