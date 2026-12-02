# SpinningEarthAR

This is an augmented reality (AR) application that combines real-time hand tracking with 3D rendering. The project uses OpenCV for hand detection, OpenGL for rendering, and GLFW for window management. It features a spinning Earth model, four orbiting Spitfire planes, and a moon, with interactive controls and AR integration. The hand detection model was trained in Python using YOLOv11n/s. See here: [Hand Detector](https://github.com/Michael-Millard/MillHandDetector). I exported the trained YOLO models in ONNX format and read them in using OpenCV DNN.

<div align="center">
  <img src="media/demo.gif" alt="SpinningGlobeAR Demo" width="50%">
</div>

## Features

- **3D Rendering**:
  - Realistic Earth model with spinning animation.
  - Four Spitfire planes orbiting the Earth, spaced 90 degrees apart, with independently spinning propellers.
  - A moon orbiting the Earth with realistic orientation, ensuring the same side always faces the Earth.
  - Customizable textures and shaders for enhanced visuals.

- **Hand Tracking**:
  - Real-time detection of hand position using OpenCV.
  - Smoothing algorithms to reduce jitter in hand tracking.
  - Depth estimation based on the size of the detected hand region.

- **AR Integration**:
  - Webcam or video feed as the background.
  - 3D models rendered in front of the live feed.
  - Models can be translated to follow the detected hand position.

- **Customizable Settings**:
  - Adjustable screen resolution, camera speed, and mouse sensitivity.
  - Configurable model paths, scales, and animation speeds.
  - Command-line interface for setting options and loading configurations.

- **Performance Optimizations**:
  - Efficient use of OpenGL for rendering.
  - Non-maximum suppression (NMS) for filtering hand detection results.
  - Multi-threaded build support with CMake.

## Requirements

To build and run SpinningEarthAR, ensure you have the following dependencies installed:

- **C++ Compiler**: A compiler that supports C++17 or later (e.g., GCC 7.3+, Clang 6.0+, MSVC 2017+).
- **CMake**: Version 3.14 or higher.
- **OpenCV**: Version 4.X, built with the DNN module enabled. The Christmas scene's marker tracking needs 4.7 or newer; older versions build without it.
- **OpenGL**: A graphics card and driver that support OpenGL 3.3 or higher.
- **GLFW**: For window and input management.
- **GLAD**: For loading OpenGL function pointers.
- **YAML-CPP**: For parsing configuration files in YAML format.
- **ONNX Hand Detection Model**: Pre-trained YOLOv11n or YOLOv11s model in ONNX format.
- **glm**: OpenGL Mathematics library for matrix and vector operations.

### Optional Tools
- **CUDA**: For GPU acceleration of hand detection (if supported by your hardware).
- **v4l-utils**: For listing and managing video devices on Linux.

Ensure all dependencies are properly installed and configured before building the project. Refer to the build instructions below for more details.

## macOS (Apple Silicon)

On macOS the YOLO/ONNX detector is replaced by Apple's built-in [Vision hand-pose](https://developer.apple.com/documentation/vision/vndetecthumanhandposerequest) framework, so no model file, CUDA or OpenCV DNN is needed. The globe is anchored to the palm centre (the mean of the wrist and knuckle keypoints).

```bash
brew install cmake pkgconf glfw assimp opencv yaml-cpp glm
make run
```

- The camera is opened by index through AVFoundation. `device_name` values such as `/dev/video0` fall back to the default camera; pass `--device_name 1` (or set it in the config) to pick another one.
- The first run asks for camera permission for your terminal app (System Settings > Privacy & Security > Camera). Restart the terminal after granting it.
- `model_path` and `onnx_input_size` are ignored on macOS.

## Usage

### Command-Line Options
Run the application with the following options:

```bash
./MillSpinningGlobe [options]
```

The defaults in config.yaml are pretty good. You shouldn't need to modify parameters much, just paths.

#### Available Options:
- `--scene <earth|christmas>`: Scene to draw over the webcam feed (default: earth). See [CHRISTMAS.md](CHRISTMAS.md) for the Christmas village.
- `--christmas_config_path <string>`: Christmas scene layout file (default: config/christmas.yaml).
- `--no_camera`: Run without a webcam: plain background, no hand tracking.
- `--camera_image_path <string>`: Use a still image in place of the webcam (no hand tracking).
- `--snapshot_path <string>`: Save one frame to this image file, then exit.
- `--record_dir <string>`: Folder for videos recorded with the `r` key (default: recordings).
- `--record_on_start`: Start recording straight away.
- `--snapshot_after <float>`: Seconds to wait before the snapshot (default: 1.0).
- `--fixed_time <float>`: Hold the scene's clock at this many seconds, so a snapshot can be repeated exactly.
- `--webcam_name <string>`: Name of the webcam (default: Webcam).
- `--device_name <string>`: Device name (default: /dev/video0).
- `--msaa_samples <int>`: Anti-aliasing samples per pixel, for smooth edges; 0 turns it off (default: 4).
- `--screen_width <int>`: Screen width (default: 640).
- `--screen_height <int>`: Screen height (default: 480).
- `--fps <int>`: Frames per second (default: 60).
- `--onnx_model_path <string>`: Path to ONNX model (default: models/yolo11s_hand.onnx).
- `--onnx_input_size <int>`: ONNX model input size (default: 640).
- `--apply_smoothing <bool>`: Apply smoothing to hand tracking (default: true).
- `--camera_speed <float>`: Camera movement speed (default: 1.0).
- `--mouse_sensitivity <float>`: Mouse sensitivity (default: 0.1).
- `--camera_zoom <float>`: Camera zoom level (default: 45.0).
- `--init_position <float,float,float>`: Initial camera position (default: 0.0,0.0,3.0).
- `--earth_model_path <string>`: Path to Earth model (default: models/earth.obj).
- `--earth_scale <float>`: Scale of the Earth model (default: 1.0).
- `--spitfire_model_path <string>`: Path to Spitfire model (default: models/spitfire.obj).
- `--spitfire_orbit_radius <float>`: Orbit radius of Spitfire (default: 5.0).
- `--spitfire_orbit_speed_deg <float>`: Orbit speed of Spitfire in degrees per second (default: 30.0).
- `--spitfire_scale <float>`: Scale of the Spitfire model (default: 0.5).
- `--propeller_rps <float>`: Rotations per second of the propeller (default: 10.0).
- `--propeller_axis <float,float,float>`: Axis of propeller rotation (default: 0.0,1.0,0.0).
- `--config_path <string>`: Path to configuration file (default: config/config.yaml).
- `--moon_model_path <string>`: Path to Moon model (default: models/moon.obj).
- `--moon_orbit_radius <float>`: Orbit radius of the Moon (default: 10.0).
- `--moon_orbit_speed_deg <float>`: Orbit speed of the Moon in degrees per second (default: 15.0).
- `--moon_scale <float>`: Scale of the Moon model (default: 0.27).
- `-h, --help`: Show help message and exit.

## Project Structure

```
SpinningEarthAR/
├── 3d_models/          # Contains 3D models like Earth, Spitfire, and Moon
├── build/              # Build directory for compiled files
├── config/             # Config YAML files
├── include/            # Header files for the project
│   └── christmas/      # One header per part of the Christmas village (train, sleigh, snow...)
├── media/              # Media files like demo videos and images
├── onnx_models/        # YOLO hand detection models in ONNX format
├── shaders/            # Shader files for OpenGL rendering
├── src/                # Source files for the project
│   └── christmas/      # Their implementations
├── textures/           # Texture files for 3D models
├── CMakeLists.txt      # CMake configuration file
├── CREDITS.md          # Credits for third-party assets and models
├── Makefile            # Makefile for building the project
├── README.md           # Project documentation
└── LICENSE             # License file
```

## Build Instructions

1. Clone the repository:
   ```bash
   git clone https://github.com/Michael-Millard/SpinningEarthAR.git
   cd SpinningEarthAR
   ```

2. Create a build directory and configure the project:
   ```bash
   mkdir build && cd build
   cmake ..
   ```

3. Build the project:
   ```bash
   cmake --build . -j
   ```

4. Run the application:
   ```bash
   ./MillSpinningGlobe
   ```

Else if you want to use the Makefile, do steps 1 and 2 above, then:

3. Build with:    
  ```bash
   # For release build (just 'make' is the same)
   make release
   
   # For debug build
   make debug
   ```

4. Run the application:   
  ```bash
   make run
   ```

5. (Optional) Clean up with:
  ```bash
   make clean
   ```

# Acknowledgements
See [CREDITS.md](CREDITS.md) for more:
1. Thanks to Ringo3D for the Earth 3D model: https://www.turbosquid.com/3d-models/earth-max-free/1016431
2. Thanks to martinsifrar for the Spitfire 3D model: https://sketchfab.com/3d-models/spitfire-mk-ixe-4bfb316cfc65457e9bc97346b3ccf591
3. Thanks to Chenchanchong for the Moon 3D model: https://skfb.ly/pzJGt (licensed under Creative Commons Attribution: http://creativecommons.org/licenses/by/4.0/).
4. Thanks to Nouman Ahsan for the Hand Detection dataset on which my YOLO models were trained: https://www.kaggle.com/datasets/nomihsa965/hand-detection-dataset-vocyolo-format?resource=download
5. Thanks to Ultralytics for the YOLOv11 nano and small models.
6. Christmas assets by WillowBoxArt (Stylized Christmas Pack): https://willowboxart.itch.io/stylized-christmas-asset-pack

# Licence
MIT License. See [LICENSE](LICENSE) for more.
