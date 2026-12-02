cmake_minimum_required(VERSION 3.10)
project(MillSpinningGlobe LANGUAGES CXX C)

# macOS uses Apple's Vision framework for hand tracking (Objective-C++)
if(APPLE)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 17)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
endif()

# --- C++ standard ---
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
add_compile_options(-Wall)

# Set default build type to Debug if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

# Add debug symbols for Debug builds
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g")
set(CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG} -g")

# --- Dependencies ---
find_package(PkgConfig REQUIRED)

# GLFW (via pkg-config)
pkg_search_module(GLFW REQUIRED glfw3 IMPORTED_TARGET)

# Assimp
find_package(assimp REQUIRED)

# OpenGL
find_package(OpenGL REQUIRED)

# OpenCV (4.x or 5.x; no version in find_package, since OpenCV's config rejects other major versions)
# (the dnn module is only needed for the YOLO hand detector, which macOS doesn't use)
set(MY_OPENCV_COMPONENTS core imgproc imgcodecs highgui videoio)
if(NOT APPLE)
    list(APPEND MY_OPENCV_COMPONENTS dnn)
endif()
find_package(OpenCV REQUIRED COMPONENTS ${MY_OPENCV_COMPONENTS})

if(OpenCV_VERSION VERSION_LESS 4.0)
    message(FATAL_ERROR "OpenCV 4.0 or newer is required (found ${OpenCV_VERSION})")
endif()

# Marker tracking needs the ArUco detector (in objdetect since 4.7) and the pose solver
# (calib3d in 4.x, geometry in 5.x). Older versions build without marker tracking.
if(OpenCV_VERSION VERSION_LESS 4.7)
    message(WARNING "OpenCV ${OpenCV_VERSION} has no ArUco detector in objdetect: building without marker tracking")
else()
    if(OpenCV_VERSION VERSION_LESS 5.0)
        list(APPEND MY_OPENCV_COMPONENTS objdetect calib3d)
    else()
        list(APPEND MY_OPENCV_COMPONENTS objdetect geometry)
    endif()
    find_package(OpenCV REQUIRED COMPONENTS ${MY_OPENCV_COMPONENTS})
endif()

# GLM (header-only; found via its CMake package where one is installed)
find_package(glm QUIET)

# YAML-CPP
find_package(yaml-cpp REQUIRED)

# --- Executable ---
add_executable(MillSpinningGlobe)

# Add sources explicitly
target_sources(MillSpinningGlobe PRIVATE
    main.cpp
    src/glad.c
    src/stb.cpp  
    src/my_webcam.cpp
    src/my_cli.cpp
    src/my_bg_quad.cpp
    src/my_marker.cpp
    src/my_recorder.cpp
    src/my_earth_scene.cpp
    src/my_christmas_scene.cpp
    src/christmas/aurora.cpp
    src/christmas/big_tree.cpp
    src/christmas/bloom.cpp
    src/christmas/common.cpp
    src/christmas/fairy_lights.cpp
    src/christmas/models.cpp
    src/christmas/moon.cpp
    src/christmas/particles.cpp
    src/christmas/shooting_star.cpp
    src/christmas/skaters.cpp
    src/christmas/sleigh.cpp
    src/christmas/snow.cpp
    src/christmas/snow_globe.cpp
    src/christmas/track.cpp
    src/christmas/train.cpp
)

# Hand tracking backend
if(APPLE)
    target_sources(MillSpinningGlobe PRIVATE src/my_hands_vision.mm)
    set_source_files_properties(src/my_hands_vision.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    # OpenGL is deprecated (but still shipped) on macOS; silence the warnings
    target_compile_definitions(MillSpinningGlobe PRIVATE GL_SILENCE_DEPRECATION)
else()
    target_sources(MillSpinningGlobe PRIVATE src/my_hands.cpp)
endif()

# Project includes (your local include/ with glad/)
target_include_directories(MillSpinningGlobe PRIVATE
    ${GLFW_INCLUDE_DIRS}
    ${ASSIMP_INCLUDE_DIRS}
    ${OPENGL_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# --- Linking ---
# Imported target names differ between package versions/distros
if(TARGET assimp::assimp)
    set(ASSIMP_TARGET assimp::assimp)
else()
    set(ASSIMP_TARGET assimp)
endif()
if(TARGET yaml-cpp::yaml-cpp)
    set(YAML_CPP_TARGET yaml-cpp::yaml-cpp)
else()
    set(YAML_CPP_TARGET yaml-cpp)
endif()

# Homebrew's assimp bottle hardcodes the path of libz inside the macOS SDK it was
# built with. If the local Command Line Tools ship a different SDK, that path
# doesn't exist and the link fails, so link such system libraries by name instead
# (e.g. ".../MacOSX26.sdk/usr/lib/libz.tbd" -> "z").
if(APPLE AND TARGET assimp::assimp)
    get_target_property(ASSIMP_LINK_LIBS assimp::assimp INTERFACE_LINK_LIBRARIES)
    if(ASSIMP_LINK_LIBS)
        string(REGEX REPLACE "/[^;>]*\\.sdk/usr/lib/lib([^/;>]+)\\.tbd" "\\1"
            ASSIMP_LINK_LIBS "${ASSIMP_LINK_LIBS}")
        set_target_properties(assimp::assimp PROPERTIES INTERFACE_LINK_LIBRARIES "${ASSIMP_LINK_LIBS}")
    endif()
endif()

target_link_libraries(MillSpinningGlobe PRIVATE
    PkgConfig::GLFW
    ${ASSIMP_TARGET}
    OpenGL::GL
    ${OpenCV_LIBS}
    ${YAML_CPP_TARGET}
    ${CMAKE_DL_LIBS}   # required for glad on Linux
)
if(TARGET glm::glm)
    target_link_libraries(MillSpinningGlobe PRIVATE glm::glm)
endif()
if(APPLE)
    target_link_libraries(MillSpinningGlobe PRIVATE
        "-framework Vision"
        "-framework CoreVideo"
        "-framework CoreFoundation"
        "-framework Foundation"
    )
endif()

